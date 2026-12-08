"""
llm_planner.py - turns an English command into a list of robot tool calls.

Engine : llama.cpp's llama-server (runs any GGUF model: Qwen, Gemma, Llama...)
Trick  : we pass a JSON schema, so llama.cpp *forces* the model to output valid
         JSON with only our tool names (constrained decoding / grammar).
"""

import json
import os
import re
import subprocess
import time

import requests

from robot import ICON_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA_DIR = os.path.join(HERE, "llama-b13059-bin-win-cpu-x64")
SERVER_EXE = os.path.join(LLAMA_DIR, "llama-server.exe")
DEFAULT_MODEL = os.path.join(HERE, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
PORT = 8081
URL = f"http://127.0.0.1:{PORT}"

TOOLS = {
    "led_text":  "show text on the 8x13 LED matrix. args: text",
    "led_icon":  f"show an icon on the LED matrix. args: icon (one of {', '.join(ICON_NAMES)})",
    "led_clear": "turn the LED matrix off. no args",
    "get_yaw":   "read IMU yaw (heading) in degrees. no args. value usable as {yaw}",
    "get_pitch": "read IMU pitch in degrees. no args. value usable as {pitch}",
    "get_roll":  "read IMU roll in degrees. no args. value usable as {roll}",
    "turn":      "rotate the robot. args: degrees (positive = right/clockwise, negative = left)",
    "move":      "drive. args: seconds, speed (-100..100, negative = backwards)",
    "stop":      "stop the motors. no args",
    "wait":      "pause. args: seconds",
    "mqtt_send": "send an MQTT message. args: topic, message. message may contain {yaw} {pitch} {roll}",
    "refuse":    "politely refuse something this robot physically cannot do (it is a small robot "
                 "on wheels with an LED matrix and an IMU: no arms, legs, wings, camera or speaker). "
                 "args: message (say why and what you can do), optional topic",
}

SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": list(TOOLS)},
                    "args": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "icon": {"type": "string", "enum": ICON_NAMES},
                            "topic": {"type": "string"},
                            "message": {"type": "string"},
                            "degrees": {"type": "number"},
                            "seconds": {"type": "number"},
                            "speed": {"type": "number"},
                        },
                        "additionalProperties": False,
                    },
                },
                "required": ["tool", "args"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are the brain of a small robot built on an Arduino UNO Q. "
    "Convert the user's command into a JSON plan of tool calls, in order. "
    "Only use these tools:\n"
    + "\n".join(f"- {k}: {v}" for k, v in TOOLS.items())
    + "\n\nRules:\n"
    "- Only send MQTT if the user asks to be told/sent/replied something.\n"
    "- If the user names a topic, use it exactly as written. If they want a reply but name no topic, use topic \"reply\".\n"
    "- To report a sensor value, first call the get_ tool, then mqtt_send with a placeholder like {yaw}.\n"
    "- For questions that need no robot action, answer inside an mqtt_send message to topic \"reply\".\n"
    "- If the request is physically impossible for this robot, use refuse. Never fake it with another tool.\n"
    "- Output JSON only."
)

# Few-shot examples: (command, plan)
EXAMPLES = [
    ('Type "Hi" on the LED matrix and then send back on MQTT on topic fred message "I am done"',
     {"steps": [{"tool": "led_text", "args": {"text": "Hi"}},
                {"tool": "mqtt_send", "args": {"topic": "fred", "message": "I am done"}}]}),
    ("what is your yaw? tell me on topic fred/data",
     {"steps": [{"tool": "get_yaw", "args": {}},
                {"tool": "mqtt_send", "args": {"topic": "fred/data", "message": "My yaw is {yaw} degrees"}}]}),
    ("turn left 90 degrees, show a smiley, then report your heading",
     {"steps": [{"tool": "turn", "args": {"degrees": -90}},
                {"tool": "led_icon", "args": {"icon": "smile"}},
                {"tool": "get_yaw", "args": {}},
                {"tool": "mqtt_send", "args": {"topic": "reply", "message": "Done turning, heading is {yaw} degrees"}}]}),
    ("drive forward for 2 seconds then stop",
     {"steps": [{"tool": "move", "args": {"seconds": 2, "speed": 50}},
                {"tool": "stop", "args": {}}]}),
    ("how many legs does a spider have? answer on topic amy",
     {"steps": [{"tool": "mqtt_send", "args": {"topic": "amy", "message": "A spider has 8 legs."}}]}),
    ("do a backflip and then tell me when you are done",
     {"steps": [{"tool": "refuse", "args": {"message": "I can't do a backflip: I'm a small robot on wheels with no legs. I can show text or icons, turn, drive and report my yaw, pitch and roll."}}]}),
    ("draw a heart",
     {"steps": [{"tool": "led_icon", "args": {"icon": "heart"}}]}),
    ("write OK, wait 3 seconds, clear the screen and tell bob you finished",
     {"steps": [{"tool": "led_text", "args": {"text": "OK"}},
                {"tool": "wait", "args": {"seconds": 3}},
                {"tool": "led_clear", "args": {}},
                {"tool": "mqtt_send", "args": {"topic": "bob", "message": "I finished"}}]}),
]


class Planner:
    def __init__(self, model_path=DEFAULT_MODEL, threads=None, start_server=True):
        self.model_path = model_path
        self.model_name = os.path.basename(model_path)
        self.proc = None
        if start_server:
            self.start_server(threads)

    # ---------- llama-server lifecycle ----------
    def server_alive(self):
        try:
            return requests.get(URL + "/health", timeout=1).status_code == 200
        except requests.RequestException:
            return False

    def start_server(self, threads=None):
        if self.server_alive():
            print(f"[llm] llama-server already running on {URL}")
            return
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        cmd = [SERVER_EXE, "-m", self.model_path, "--port", str(PORT),
               "-c", "4096", "--host", "127.0.0.1"]
        if threads:
            cmd += ["-t", str(threads)]
        print(f"[llm] starting llama-server with {self.model_name} ...")
        log = open(os.path.join(HERE, "llama-server.log"), "w")
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=LLAMA_DIR)
        for _ in range(240):
            if self.server_alive():
                print("[llm] model loaded and ready")
                return
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited, see llama-server.log")
            time.sleep(0.5)
        raise RuntimeError("llama-server did not become ready, see llama-server.log")

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    # ---------- planning ----------
    def _messages(self, command):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for cmd, plan in EXAMPLES:
            msgs.append({"role": "user", "content": cmd})
            msgs.append({"role": "assistant", "content": json.dumps(plan)})
        msgs.append({"role": "user", "content": command})
        return msgs

    def plan(self, command):
        """Returns (plan_dict, info_dict)."""
        t0 = time.time()
        body = {
            "messages": self._messages(command),
            "temperature": 0.0,
            "max_tokens": 400,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "plan", "schema": SCHEMA}},
        }
        try:
            r = requests.post(URL + "/v1/chat/completions", json=body, timeout=120)
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            plan = json.loads(text)
            info = {"source": "llm", "model": self.model_name, "raw": text,
                    "latency_s": round(time.time() - t0, 2),
                    "tokens": data.get("usage", {}).get("completion_tokens")}
            return plan, info
        except Exception as e:  # LLM failed -> simple rule-based fallback
            print(f"[llm] LLM failed ({e!r}), using rule-based fallback")
            return fallback_plan(command), {"source": "fallback", "error": repr(e),
                                            "latency_s": round(time.time() - t0, 2)}


def fallback_plan(command):
    """Very simple regex parser so the robot still works if the LLM breaks."""
    steps = []
    c = command.lower()
    m = re.search(r'(?:type|write|show|display|put)\s+"?([^"]+?)"?\s+(?:on|to)\s+the\s+(?:led|matrix|screen)', command, re.I)
    if m:
        steps.append({"tool": "led_text", "args": {"text": m.group(1)}})
    for name in ICON_NAMES:
        if re.search(rf"\b{name}\b", c) and name != "x":
            steps.append({"tool": "led_icon", "args": {"icon": name}})
            break
    for s in ("yaw", "pitch", "roll"):
        if s in c:
            steps.append({"tool": f"get_{s}", "args": {}})
    if any(w in c for w in ("mqtt", "tell", "send", "reply", "report")):
        t = re.search(r"topic\s+\"?([\w/\-]+)", command, re.I)
        msg = re.search(r'message\s+"([^"]+)"', command, re.I)
        text = msg.group(1) if msg else "I am done"
        steps.append({"tool": "mqtt_send", "args": {"topic": t.group(1) if t else "reply",
                                                     "message": text}})
    return {"steps": steps}


if __name__ == "__main__":
    # quick test:  python llm_planner.py "write Hi on the LED and tell fred done"
    import sys
    p = Planner()
    cmd = " ".join(sys.argv[1:]) or 'Type "Hi" on the LED matrix and then send back on MQTT on topic fred message "I am done"'
    plan, info = p.plan(cmd)
    print(json.dumps(plan, indent=2))
    print(info)
    p.close()
