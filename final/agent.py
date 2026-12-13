"""
agent.py - MQTT <-> LLM <-> robot.

  ME193/q/<name>/cmd     <- commands in plain English (or "/status", "/help", "/stop")
  ME193/q/<name>/status  -> what the robot is doing (retained, heartbeat every 15 s)
  ME193/q/<name>/log     -> every command, the LLM's plan and the results
  ME193/q/<name>/reply   -> default reply topic when the command names none

Run:  python agent.py                 (simulated robot, name = yash, model = Qwen2.5 1.5B)
      python agent.py --robot sphero  (Arthur, the real Sphero BOLT, over Bluetooth)
      python agent.py --mute          (no speech through the speakers)
      python agent.py --voice windows (built-in Windows voice instead of the cloned one)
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

from llm_planner import DEFAULT_MODEL, Planner, tokenize
from persona import Persona
from robot import SimRobot

BROKER, PORT = "test.mosquitto.org", 8080          # MQTT over websockets (the class broker)
# backup if test.mosquitto.org is down:  --broker broker.hivemq.com --port 8000
MAX_SENDS_PER_MIN = 10   # loop protection: robots replying to each other forever
# a message that is just a stop word (or starts with one) stops instantly, skipping the LLM
STOP_RE = re.compile(r"^\W*(/?e?stop|halt|freeze|abort|emergency stop|cancel)\b", re.I)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_COUNT = {"once": 1, "twice": 2, "thrice": 3, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


REPLY_CUE = re.compile(r"\b(tell|send|reply|report|let \w+ know|mqtt|notify|answer|respond|inform|"
                       r"message|update|greet|ask)\b|\bsay\b.*\bto\b")
QUESTION = re.compile(r"^\W*(what|what's|whats|how|who|where|when|why|which|is|are|can|could|do|does|"
                      r"did|will|would|should)\b")
SENSOR_WORDS = {"get_yaw": r"\b(yaw|heading|direction|facing|orientation|angle|imu|sensors?)\b",
                "get_pitch": r"\b(pitch|tilt|orientation|angle|imu|sensors?)\b",
                "get_roll": r"\b(roll|tilt|orientation|angle|imu|sensors?)\b"}


def _words(t):
    return re.findall(r"[a-z0-9']+", t.lower())


def prune_extras(command, steps):
    """Remove steps a small model adds that nobody asked for:
    - led_text that just repeats the whole command back (5+ words, nearly all from the
      command AND covering most of it; "write the quick brown fox on the matrix" is kept)
    - mqtt_send when the command neither asks for a reply nor is a question
    - sensor reads (get_yaw...) when the command never mentions that sensor
    Returns (steps, list of removed-step descriptions)."""
    c = command.lower().strip()
    cw = set(_words(c))
    asks_reply = bool(REPLY_CUE.search(c)) or c.endswith("?") or bool(QUESTION.match(c))
    keep, dropped = [], []
    for st in steps:
        tool, a = st.get("tool"), st.get("args", {})
        why = None
        if tool == "led_text":
            tw = _words(a.get("text", ""))
            if (len(tw) >= 5 and sum(w in cw for w in tw) >= 0.8 * len(tw)
                    and len(tw) >= 0.7 * len(_words(c))):
                why = "matrix text just repeats the command"
        elif tool == "mqtt_send" and not asks_reply:
            why = "no reply was asked for"
        elif tool in SENSOR_WORDS and not re.search(SENSOR_WORDS[tool], c):
            why = "sensor not mentioned"
        if why:
            dropped.append(f"{tool} ({why})")
        else:
            keep.append(st)
    return keep, dropped


# Things a rolling ball physically can't do (code-level "can't do" list, checked before
# trusting the LLM: the 0.5B model tends to "roll forward" for these instead of refusing).
IMPOSSIBLE = re.compile(
    r"\b(fly|flies|flying|jump\w*|climb\w*|swim\w*|kick\w*|throw\w*|"
    r"backflips?|flips?|cartwheels?|pick(ing)? up|grab\w*|lift\w*|carry\w*|"
    r"make (me )?(a |some )?(sandwich|coffee|tea|food))\b")
NOT_A_NAME = {"me", "us", "you", "him", "her", "them", "everyone", "everybody", "the", "a", "an",
              "your", "my", "what", "when", "how", "that", "it", "this", "if"}


def reply_target(command):
    """Who should get the reply? 'topic X' > 'tell X' / 'let X know' / 'notify X' / 'to X'.
    None = the default reply topic."""
    m = re.search(r"\btopic\s+\"?([\w/\-]+)", command, re.I)
    if m:
        return m.group(1)
    for pat in (r"\blet\s+(\w+)\s+know\b", r"\b(?:tell|notify|inform|ping|message|update)\s+(\w+)\b",
                r"\b(?:send|report|reply|answer|say)\b[^.?!]*?\bto\s+(\w+)\b"):
        for m in re.finditer(pat, command, re.I):
            name = m.group(1).lower()
            if name not in NOT_A_NAME and not name.isdigit():
                return m.group(1)
    return None


def guard_impossible(command, steps):
    """If the command asks for something a ball can't do, make sure the plan refuses and
    never moves for it. Returns (steps, note or None)."""
    if not IMPOSSIBLE.search(command.lower()):
        return steps, None
    keep = [s for s in steps if s.get("tool") not in ("move", "turn", "chat")]
    note = None
    if len(keep) != len(steps):
        note = "removed move/turn/chat for an impossible request"
    if not any(s.get("tool") == "refuse" for s in keep):
        keep.insert(0, {"tool": "refuse", "args": {"message": "I can't do that: I'm a small rolling "
                                                   "robot with no arms, legs or wings."},
                        "added_by": "safety-net"})
        note = (note + "; " if note else "") + "added refuse"
    return keep, note


def fix_reply_topics(command, steps):
    """Send replies to the person the command names ('let fred know' -> topic fred), and
    undo topics the model copied from its examples (e.g. 'fred/data' when only fred was named)."""
    who = reply_target(command)
    if not who:
        return steps, None
    fixed = 0
    for st in steps:
        if st.get("tool") in ("mqtt_send", "chat", "refuse"):
            a = st.setdefault("args", {})
            topic = (a.get("topic") or "reply").strip()
            if topic.lower() != who.lower() and topic.lower() not in command.lower():
                a["topic"] = who
                fixed += 1
    return steps, (f"reply topic set to {who!r} on {fixed} step(s)" if fixed else None)


def fix_turns(command, steps):
    """Deterministic check on the LLM's turn amounts. If the command clearly states a
    spin count ("spin twice", "3 full spins to the left") or says "turn around", all
    turn steps are replaced by ONE turn of the right size and direction."""
    c = command.lower()
    turns = [i for i, s in enumerate(steps) if s.get("tool") == "turn"]
    if not turns:
        return steps
    sign = -1 if re.search(r"\b(left|counter|anti)", c) else 1
    deg = None
    if re.search(r"\b(spin|rotat|circle|revolution|twirl|around)", c):
        m = (re.search(r"\b(once|twice|thrice)\b", c)
             or re.search(r"\b(\d+|one|two|three|four|five)\s+(?:full\s+)?"
                          r"(?:times?|spins?|rotations?|circles?|revolutions?|turns?)\b", c))
        if m:
            n = m.group(1)
            deg = sign * 360 * (int(n) if n.isdigit() else _COUNT[n])
    if deg is None and re.search(r"\bturn(ing)?\s+(yourself\s+)?around\b", c):
        deg = sign * 180
    if deg is None:
        return steps
    deg = max(-1800, min(1800, deg))
    out = [s for i, s in enumerate(steps) if i not in turns]
    out.insert(turns[0], {"tool": "turn", "args": {"degrees": deg, "fixed_by": "rules"}})
    return out


class Agent:
    def __init__(self, name, model_path, robot_kind="sim", voice="clone", lenny=False):
        self.name = name.lower()
        base = f"ME193/q/{self.name}"
        self.t_cmd, self.t_status = base + "/cmd", base + "/status"
        self.t_log, self.t_reply = base + "/log", base + "/reply"
        self.t_llm, self.t_model = base + "/llm", base + "/model"   # for the web page (control.html)
        self.voice_kind = voice or "off"
        self.llm_totals = {"calls": 0, "planner_calls": 0, "persona_calls": 0, "prompt_tokens": 0,
                           "cached_tokens": 0, "new_prompt_tokens": 0, "completion_tokens": 0,
                           "prefill_ms": 0, "generate_ms": 0}

        self.stop_flag = threading.Event()
        self.robot_kind = robot_kind
        if robot_kind == "sphero":
            # connect Bluetooth FIRST, before anything else touches COM (see sphero_robot.py)
            from sphero_robot import SpheroRobot
            self.robot = SpheroRobot(stop_event=self.stop_flag, all_red=lenny)   # red = camera finds him
        elif robot_kind == "unoq":
            from unoq_robot import UnoQRobot      # the board's real LED matrix (Bridge router)
            self.robot = UnoQRobot(stop_event=self.stop_flag)
        else:
            self.robot = SimRobot(stop_event=self.stop_flag)
        if voice:
            from tts import Speaker
            self.robot.speaker = Speaker(clone=(voice == "clone"))
        self.sent_times = deque()
        self.planner = Planner(model_path)
        self.persona = Persona()            # Arthur's voice for free replies (persona.py)
        _line = self.persona.line
        def line_and_report(situation="chatting", said=None, extra=None, **kw):
            text = _line(situation, said, extra, **kw)
            self.llm_event("persona", self.persona.last_info, {"said": said})
            return text
        self.persona.line = line_and_report  # every persona reply is reported to /llm
        if hasattr(self.robot, "on_event"):  # Sphero: react to being petted / bumped
            self.robot.on_event = self.react
        self.lenny = None
        if lenny and robot_kind == "sphero":  # overhead camera + A* + state machine (pluto code)
            from lenny_mission import LennyMission
            self.lenny = LennyMission(self.robot)
            print("[lenny] camera window open: pick the camera (or DroidCam URL) and click Lenny")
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
            "robot": self.robot_kind,
            "honor": self.persona.honor,
            "bumps": getattr(self.robot, "bumps", 0),
            "led": self.robot.led_content,
            "yaw": round(self.robot.yaw, 1),
            "uptime_s": int(time.time() - self.start_time),
            "llm_totals": self.llm_totals,
        }

    def llm_event(self, kind, info, extra=None):
        """Count tokens and publish one LLM call (planner or persona) for the web page."""
        if not info or not info.get("completion_tokens"):
            return
        t = self.llm_totals
        t["calls"] += 1
        t[kind + "_calls"] = t.get(kind + "_calls", 0) + 1
        for k in ("prompt_tokens", "cached_tokens", "new_prompt_tokens", "completion_tokens",
                  "prefill_ms", "generate_ms"):
            t[k] += info.get(k) or 0
        self.pub(self.t_llm, json.dumps({"kind": kind, "time": time.time(), **(extra or {}), **info,
                                         "totals": t}))

    def model_info(self):
        try:
            from gguf_info import summary
            m = summary(self.planner.model_path)
        except Exception as e:
            m = {"name": self.planner.model_name, "error": repr(e)}
        m.update({"engine": "llama.cpp llama-server (CPU)", "host": sys.platform,
                  "context_window": 8192, "parallel_slots": 2,
                  "quantization": "Q4_K_M (about 4.5 bits per weight)",
                  "planner_settings": "temperature 0, max 400 tokens, JSON-schema grammar",
                  "persona_settings": f"temperature {self.persona.temperature}, max 60 tokens, "
                                      f"history {self.persona.history.maxlen if hasattr(self.persona.history, 'maxlen') else 6}",
                  "voice": self.voice_kind, "robot": self.robot_kind})
        return m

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
        self.pub(self.t_model, json.dumps(self.model_info()), retain=True)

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
        m = re.match(r"^/honor\s+(-?\d+)$", low)
        if m:                               # demo/testing: set Arthur's mood (-100..100)
            self.persona.honor = max(-100, min(100, int(m.group(1))))
            self.pub(self.t_reply, f"honor set to {self.persona.honor}")
            self.publish_status()
            return
        m = re.match(r"^/say\s+(.+)$", text.strip(), re.S | re.I)
        if m:                               # speak these exact words now (no LLM)
            words = m.group(1).strip()
            self.pub(self.t_log, json.dumps({"event": "say", "said": words}))
            threading.Thread(target=self.robot.say, args=(words,), daemon=True).start()
            self.pub(self.t_reply, f'Saying: "{words}"')
            return
        if low in ("/help", "help"):
            self.pub(self.t_reply, "Send me plain English, e.g. 'write Hi on the LED "
                                "matrix and tell me on topic fred when done'. Also: /status, /stop, /honor <-100..100>")
            return
        if STOP_RE.match(low) or (len(low.split()) <= 3 and re.search(r"\bstop\b", low)):
            # emergency stop: runs in the network thread, never waits for the LLM
            self.stop_flag.set()
            with self.jobs.mutex:
                self.jobs.queue.clear()
            self.robot.stop()
            print("[stop] STOP received: motors stopped, plan aborted, queue cleared")
            sp = getattr(self.robot, "speaker", None)
            if sp:                           # canned line: instant, no LLM
                sp.say(self.persona.canned("stopped"), wait=False)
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
        if tool == "say":
            return r.say(a.get("text") or a.get("message") or "")
        if tool == "find_lenny":
            if not self.lenny:
                values["lenny"] = "I can't look for Lenny: the overhead camera isn't running"
                return "find_lenny unavailable (start the agent with --lenny)"
            found, text = self.lenny.run(
                timeout=float(a.get("seconds") or 90), stop_event=self.stop_flag,
                on_update=lambda st, msg: self.set_state("executing", f"find_lenny {st}: {msg}"),
                on_say=lambda sit: r.say(self.persona.line(sit)))
            values["lenny"] = ("I found Lenny" if found else "I couldn't find Lenny") + f" ({text})"
            return f"find_lenny: {text}"
        if tool == "mqtt_send":
            return self.send(a.get("topic"), self.fill(a.get("message") or "Done", values))
        if tool == "chat":
            said = self.last_command or a.get("text")   # the person's own words (names -> memories)
            reply = self.persona.line("chatting", said=said)
            sent = self.send(a.get("topic"), reply)      # reply first, then speak (speech takes seconds)
            r.say(reply)
            return sent + f" [persona {self.persona.last_info.get('source')}]"
        if tool == "refuse":
            r.led_icon("x")
            reply = self.persona.line("refuse_impossible", said=self.last_command,
                                      extra=a.get("message"))
            sent = self.send(a.get("topic"), reply)
            r.say(reply)
            return "refused: " + sent
        return f"unknown tool {tool}, skipped"

    def send(self, topic, message):
        """Publish one reply (with loop protection). topic None/'reply'/'me' -> the reply topic."""
        topic = (topic or "reply").strip()
        if topic.lower() in ("reply", "me", "back", "you"):
            topic = self.t_reply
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

    # ---------- reactions to touch (Sphero) ----------
    PET_HONOR, BUMP_HONOR = -15, -5

    def react(self, kind, info):
        """Called by the robot when it is petted (light sensor) or bumped while idle.
        Physical reaction first (instant), then an in-character line from the persona."""
        r = self.robot
        if self.state != "idle" or getattr(r, "reacting", False):
            return
        r.reacting = True
        try:
            p = self.persona
            if kind == "petted":
                p.honor = max(-100, p.honor + self.PET_HONOR)
                n = info.get("pets", 1)
                self.set_state("annoyed", f"petted ({n}x), honor {p.honor}")
                r.led_icon("x" if n > 1 else "sad")
                r.shake_head()
                mood = ["a bit annoyed", "clearly annoyed", "very annoyed, losing patience",
                        "fed up, really grumpy"][min(n - 1, 3)]
                line = p.line("petted", extra=f"someone keeps putting a hand on you, time number {n}; "
                                              f"you are {mood}")
            else:
                p.honor = max(-100, p.honor + self.BUMP_HONOR)
                self.set_state("startled", f"bumped, honor {p.honor}")
                r.flinch()
                r.led_icon("sad")
                line = p.line("startled", extra="someone just bumped or tapped you while you sat still")
            self.pub(self.t_log, json.dumps({"event": kind, "said": line, "honor": p.honor, **info}))
            print(f"[react] {kind}: {line}")
            r.say(line)
        except Exception as e:
            print(f"[react] error: {e!r}")
        finally:
            r.reacting = False
            if self.state in ("annoyed", "startled"):
                self.set_state("idle", "waiting for a command")

    def repair(self, command, steps):
        """Safety nets for small-model mistakes:
        1. spin counts / "turn around": the code fixes the turn amount (models are bad at counting)
        2. extra steps nobody asked for (echoed matrix text, unasked replies, unused sensor reads)
        3. impossible requests (fly, climb, grab...): refuse, never move
        4. replies go to the person named ('let fred know' -> fred)
        5. the user asked to be told something but the plan never sends MQTT: add the reply."""
        steps = fix_turns(command, steps)
        steps, dropped = prune_extras(command, steps)
        if dropped:
            print("[safety] removed: " + "; ".join(dropped))
        steps, note = guard_impossible(command, steps)
        if note:
            print("[safety] " + note)
        if any(st.get("tool") == "find_lenny" for st in steps):
            # find_lenny does its own driving: no separate moves, and "you have N seconds"
            # is its time limit, not a drive time
            m = re.search(r"(\d+)\s*(?:s\b|sec|second)", command.lower())
            moved = [st for st in steps if st.get("tool") in ("move", "turn")]
            steps = [st for st in steps if st.get("tool") not in ("move", "turn")]
            for st in steps:
                if st.get("tool") == "find_lenny" and m:
                    st.setdefault("args", {})["seconds"] = min(300, int(m.group(1)))
            if moved:
                print(f"[safety] removed {len(moved)} move/turn step(s): find_lenny drives itself")
        c = command.lower()
        wants_reply = re.search(r"\b(tell|send|reply|report|let \w+ know|mqtt|notify)\b", c)
        if not wants_reply or any(s.get("tool") in ("mqtt_send", "refuse", "chat") for s in steps):
            steps, note = fix_reply_topics(command, steps)
            if note:
                print("[safety] " + note)
            return steps
        steps = list(steps)
        have = {s.get("tool") for s in steps}
        parts = []
        for k in ("yaw", "pitch", "roll"):
            if k in c or (k == "yaw" and "heading" in c):
                if f"get_{k}" not in have:
                    steps.append({"tool": f"get_{k}", "args": {}})
                parts.append(f"{k} is {{{k}}}")
        who = reply_target(command)
        msg = "Done. " + ", ".join(parts) if parts else "Done"
        steps.append({"tool": "mqtt_send", "args": {"topic": who or "reply",
                                                     "message": msg, "added_by": "safety-net"}})
        return steps

    def worker(self):
        while True:
            command = self.jobs.get()
            self.stop_flag.clear()          # only a stop newer than this command counts
            self.last_command = command
            self.robot.busy = True              # no touch reactions while working on a command
            self.set_state("thinking", f'LLM planning: "{command}"')
            plan, info = self.planner.plan(command)
            steps = self.repair(command, plan.get("steps", []))
            self.llm_event("planner", info, {"command": command, "input_tokens": tokenize(command),
                                             "plan": steps, "raw_plan": plan.get("steps", [])})
            print(f"[llm] plan ({info.get('source')}, {info.get('latency_s')}s):")
            for i, s in enumerate(steps, 1):
                print(f"      {i}. {s.get('tool')} {json.dumps(s.get('args', {}))}")
            if not steps:
                reply = self.persona.line("not_understood", said=command)
                self.send(None, reply)
                self.robot.say(reply)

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
                "llm": {k: v for k, v in info.items() if k not in ("raw", "token_probs")}}))
            self.set_state("idle", "waiting for a command")
            self.robot.busy = False

    # ---------------- main ----------------
    def run(self):
        # loop_start() runs the network in its own thread; publishes from the worker /
        # heartbeat threads are then queued and sent by that one thread (no socket races).
        self.client.connect_async(BROKER, PORT, keepalive=30)
        self.client.loop_start()

        def warn_if_offline():
            time.sleep(12)
            if not self.client.is_connected():
                print(f"[mqtt] still not connected to {BROKER}:{PORT} - the broker may be down. "
                      f"Backup: python agent.py --broker broker.hivemq.com --port 8000")
        threading.Thread(target=warn_if_offline, daemon=True).start()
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
            self.robot.close()
            sp = getattr(self.robot, "speaker", None)
            if sp and hasattr(sp, "close"):
                sp.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="yash", help="your first name (topic ME193/q/<name>/cmd)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="path to a .gguf model")
    ap.add_argument("--robot", choices=["sim", "sphero", "unoq"], default="sim",
                    help="sim = terminal robot, sphero = Arthur the Sphero BOLT, "
                         "unoq = the UNO Q's own LED matrix (run on the board)")
    ap.add_argument("--mute", action="store_true", help="don't speak through the speakers")
    ap.add_argument("--voice", choices=["clone", "windows"], default="clone",
                    help="clone = voice cloned from voice_ref/my_voice.wav, windows = built-in voice")
    ap.add_argument("--lenny", action="store_true",
                    help="with --robot sphero: open the overhead camera so the LLM can 'find Lenny'")
    ap.add_argument("--broker", default=BROKER, help="MQTT broker host (websockets)")
    ap.add_argument("--port", type=int, default=PORT, help="MQTT websockets port")
    args = ap.parse_args()
    BROKER, PORT = args.broker, args.port
    Agent(args.name, args.model, robot_kind=args.robot, voice=None if args.mute else args.voice, lenny=args.lenny).run()
