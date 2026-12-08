"""
agent.py - MQTT <-> LLM <-> robot.

  ME193/q/<name>/cmd     <- commands in plain English (or "/status", "/help", "/stop")
  ME193/q/<name>/status  -> what the robot is doing (retained, heartbeat every 15 s)
  ME193/q/<name>/log     -> every command, the LLM's plan and the results
  ME193/q/<name>/reply   -> default reply topic when the command names none

Run:  python agent.py                 (name = yash, model = Qwen2.5 1.5B)
      python agent.py --name yash --model models\\qwen2.5-0.5b-instruct-q4_k_m.gguf
"""

import argparse
import json
import queue
import re
import sys
import threading
import time
import uuid
from collections import deque

import paho.mqtt.client as mqtt

from llm_planner import DEFAULT_MODEL, Planner
from robot import SimRobot

BROKER, PORT = "test.mosquitto.org", 8080          # MQTT over websockets
MAX_SENDS_PER_MIN = 10   # loop protection: robots replying to each other forever
# a message that is just a stop word (or starts with one) stops instantly, skipping the LLM
STOP_RE = re.compile(r"^\W*(/?e?stop|halt|freeze|abort|emergency stop|cancel)\b", re.I)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


class Agent:
    def __init__(self, name, model_path):
        self.name = name.lower()
        base = f"ME193/q/{self.name}"
        self.t_cmd, self.t_status = base + "/cmd", base + "/status"
        self.t_log, self.t_reply = base + "/log", base + "/reply"

        self.stop_flag = threading.Event()
        self.robot = SimRobot(stop_event=self.stop_flag)
        self.sent_times = deque()
        self.planner = Planner(model_path)
        self.jobs = queue.Queue()
        self.start_time = time.time()
        self.state = "idle"
        self.current = "waiting for a command"
        self.last_command = None
        self.last_result = None
        self.n_done = 0
        self.pub_lock = threading.Lock()   # paho websockets is not thread-safe for concurrent publishes

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=f"me193-{self.name}-{uuid.uuid4().hex[:6]}",
                                  transport="websockets")
        self.client.will_set(self.t_status, json.dumps({"robot": self.name, "running": False,
                                                        "state": "offline"}), retain=True)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    def pub(self, topic, payload, retain=False):
        with self.pub_lock:
            self.client.publish(topic, payload, retain=retain)

    # ---------------- status ----------------
    def status(self):
        return {
            "robot": self.name,
            "running": True,
            "state": self.state,
            "doing": self.current,
            "last_command": self.last_command,
            "last_result": self.last_result,
            "queue": self.jobs.qsize(),
            "commands_done": self.n_done,
            "model": self.planner.model_name,
            "led": self.robot.led_content,
            "yaw": round(self.robot.yaw, 1),
            "uptime_s": int(time.time() - self.start_time),
        }

    def publish_status(self):
        self.pub(self.t_status, json.dumps(self.status()), retain=True)

    def set_state(self, state, current):
        self.state, self.current = state, current
        print(f"[status] {state}: {current}")
        self.publish_status()

    def heartbeat(self):
        while True:
            time.sleep(15)
            self.publish_status()

    # ---------------- MQTT ----------------
    def on_connect(self, client, userdata, flags, rc, props=None):
        print(f"[mqtt] connected to {BROKER}:{PORT} (rc={rc})")
        client.subscribe([(self.t_cmd, 0), (self.t_status, 0)])
        print(f"[mqtt] listening on  {self.t_cmd}")
        print(f"[mqtt] status on     {self.t_status}  (send '/status' to {self.t_cmd})")
        self.publish_status()

    def on_message(self, client, userdata, msg):
        text = msg.payload.decode("utf-8", errors="replace").strip()
        # Status topic: our own status JSON echoes back -> ignore; anything else is a status request
        if msg.topic == self.t_status:
            if not text.startswith("{"):
                self.publish_status()
            return
        # Allow JSON commands too: {"cmd": "..."} / {"text": "..."}
        if text.startswith("{"):
            try:
                d = json.loads(text)
                text = d.get("cmd") or d.get("command") or d.get("text") or d.get("message") or text
            except json.JSONDecodeError:
                pass
        if not text:
            return
        print(f"\n[mqtt] <<< {msg.topic}: {text}")
        low = text.lower().strip()
        if low in ("/status", "status", "status?", "/status?"):
            self.publish_status()
            self.pub(self.t_reply, self.status_sentence())
            return
        if low in ("/help", "help"):
            self.pub(self.t_reply, "Send me plain English, e.g. 'write Hi on the LED "
                                "matrix and tell me on topic fred when done'. Also: /status, /stop")
            return
        if STOP_RE.match(low) or (len(low.split()) <= 3 and re.search(r"\bstop\b", low)):
            # emergency stop: runs in the network thread, never waits for the LLM
            self.stop_flag.set()
            with self.jobs.mutex:
                self.jobs.queue.clear()
            self.robot.stop()
            print("[stop] STOP received: motors stopped, plan aborted, queue cleared")
            self.pub(self.t_reply, "Stopped. Current plan aborted and queue cleared.")
            self.publish_status()
            return
        self.jobs.put(text)

    def status_sentence(self):
        s = self.status()
        return (f"Running. State: {s['state']} - {s['doing']}. Queue: {s['queue']}. "
                f"Commands done: {s['commands_done']}. LED: {s['led'] or 'off'}. "
                f"Model: {s['model']}. Up {s['uptime_s']}s.")

    # ---------------- executing a plan ----------------
    def fill(self, message, values):
        """Replace {yaw} / <yaw> / [yaw] with measured values."""
        for k, v in values.items():
            message = re.sub(r"[\{\<\[]\s*" + k + r"\s*[\}\>\]]", str(v), message, flags=re.I)
        missing = [f"{k}={v}" for k, v in values.items() if str(v) not in message]
        if missing:   # model forgot to put the number in -> append it
            message = f"{message} ({', '.join(missing)})"
        return message

    def run_step(self, step, values):
        tool, a = step.get("tool"), step.get("args") or {}
        r = self.robot
        if tool == "led_text":
            return r.led_text(a.get("text", ""))
        if tool == "led_icon":
            return r.led_icon(a.get("icon", "smile"))
        if tool == "led_clear":
            return r.led_clear()
        if tool in ("get_yaw", "get_pitch", "get_roll"):
            key = tool[4:]
            values[key] = getattr(r, tool)()
            return f"{key} = {values[key]}"
        if tool == "turn":
            return r.turn(a.get("degrees", 90))
        if tool == "move":
            return r.move(a.get("seconds", 1), a.get("speed", 50))
        if tool == "stop":
            return r.stop()
        if tool == "wait":
            return r.wait(a.get("seconds", 1))
        if tool == "mqtt_send":
            topic = (a.get("topic") or "reply").strip()
            if topic.lower() in ("reply", "me", "back", "you"):
                topic = self.t_reply
            message = self.fill(a.get("message") or "Done", values)
            if topic == self.t_cmd:
                return "refused to send to my own command topic (would loop)"
            now = time.time()
            while self.sent_times and now - self.sent_times[0] > 60:
                self.sent_times.popleft()
            if len(self.sent_times) >= MAX_SENDS_PER_MIN:
                print(f"[mqtt] rate limit: dropped message to {topic}")
                return f"rate limited ({MAX_SENDS_PER_MIN}/min), message to {topic} dropped"
            self.sent_times.append(now)
            self.pub(topic, message)
            print(f"[mqtt] >>> {topic}: {message}")
            return f'sent "{message}" to {topic}'
        if tool == "refuse":
            r.led_icon("x")
            topic = (a.get("topic") or "").strip()
            topic = self.t_reply if topic.lower() in ("", "reply", "me", "back", "you") else topic
            message = a.get("message") or "Sorry, I can't do that."
            self.pub(topic, message)
            print(f"[mqtt] >>> {topic}: {message}")
            return f'refused: "{message}"'
        return f"unknown tool {tool}, skipped"

    def repair(self, command, steps):
        """Safety net for small-model mistakes: if the user asked to be told something
        but the plan never sends MQTT, read the sensors they mentioned and reply."""
        c = command.lower()
        wants_reply = re.search(r"\b(tell|send|reply|report|let \w+ know|mqtt|notify)\b", c)
        if not wants_reply or any(s.get("tool") in ("mqtt_send", "refuse") for s in steps):
            return steps
        steps = list(steps)
        have = {s.get("tool") for s in steps}
        parts = []
        for k in ("yaw", "pitch", "roll"):
            if k in c or (k == "yaw" and "heading" in c):
                if f"get_{k}" not in have:
                    steps.append({"tool": f"get_{k}", "args": {}})
                parts.append(f"{k} is {{{k}}}")
        t = re.search(r"topic\s+\"?([\w/\-]+)", command, re.I)
        msg = "Done. " + ", ".join(parts) if parts else "Done"
        steps.append({"tool": "mqtt_send", "args": {"topic": t.group(1) if t else "reply",
                                                     "message": msg, "added_by": "safety-net"}})
        return steps

    def worker(self):
        while True:
            command = self.jobs.get()
            self.stop_flag.clear()          # only a stop newer than this command counts
            self.last_command = command
            self.set_state("thinking", f'LLM planning: "{command}"')
            plan, info = self.planner.plan(command)
            steps = self.repair(command, plan.get("steps", []))
            print(f"[llm] plan ({info.get('source')}, {info.get('latency_s')}s):")
            for i, s in enumerate(steps, 1):
                print(f"      {i}. {s.get('tool')} {json.dumps(s.get('args', {}))}")
            if not steps:
                self.pub(self.t_reply, f'Sorry, I did not understand: "{command}"')

            values, results = {}, []
            for i, s in enumerate(steps, 1):
                if self.stop_flag.is_set():
                    results.append({"step": s, "result": "skipped: stopped"})
                    print(f"      -> step {i} skipped: stopped")
                    continue
                self.set_state("executing", f"step {i}/{len(steps)}: {s.get('tool')} {json.dumps(s.get('args', {}))}")
                try:
                    res = self.run_step(s, values)
                except Exception as e:
                    res = f"error: {e!r}"
                print(f"      -> {res}")
                results.append({"step": s, "result": res})

            self.n_done += 1
            self.last_result = "; ".join(r["result"] for r in results) or "nothing to do"
            self.pub(self.t_log, json.dumps({
                "command": command, "plan": steps, "results": results,
                "llm": {k: v for k, v in info.items() if k != "raw"}}))
            self.set_state("idle", "waiting for a command")

    # ---------------- main ----------------
    def run(self):
        # loop_start() runs the network in its own thread; publishes from the worker /
        # heartbeat threads are then queued and sent by that one thread (no socket races).
        self.client.connect_async(BROKER, PORT, keepalive=30)
        self.client.loop_start()
        threading.Thread(target=self.worker, daemon=True).start()
        threading.Thread(target=self.heartbeat, daemon=True).start()
        self.robot.led_icon("smile")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("bye")
        finally:
            info = self.client.publish(self.t_status, json.dumps(
                {"robot": self.name, "running": False, "state": "offline"}), retain=True)
            info.wait_for_publish(timeout=2)
            self.client.disconnect()
            self.client.loop_stop()
            self.planner.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="yash", help="your first name (topic ME193/q/<name>/cmd)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="path to a .gguf model")
    args = ap.parse_args()
    Agent(args.name, args.model).run()
