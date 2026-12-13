"""
sphero_robot.py - the real body: Arthur, a Sphero BOLT, with the same skills as SimRobot.

The LLM agent calls these methods exactly like it calls robot.SimRobot, so nothing else
changes:  python agent.py --robot sphero

Skills
  led_text / led_icon / led_clear   the BOLT's 8x8 LED matrix (icons uploaded once, then 1 command each)
  get_yaw / get_pitch / get_roll    the BOLT's IMU (attitude stream)
  turn(deg)                         closed loop: command a heading, then watch the IMU yaw until
                                    it's within TURN_TOL_DEG (big turns go in 90-degree steps)
  move(seconds, speed)              drive straight; stops early on STOP or a collision
  stop / wait                       both return early when the stop flag is set
  say(text)                         speak through the laptop speakers (tts.py)

Bluetooth and speed-up helpers come from the Pluto project's arthur_fast.py, imported read-only
from PLUTO_SRC (that folder is reference only and is never modified from here).
"""

import math
import os
import sys
import threading
import time

PLUTO_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pluto_src")
if PLUTO_SRC not in sys.path:
    sys.path.insert(0, PLUTO_SRC)

import arthur_fast as af                  # must come before any spherov2 import (Python 3.14 shim)
from spherov2.sphero_edu import SpheroEduAPI
from spherov2.types import Color

ROWS = COLS = 8
MAX_SPEED = 160            # BOLT speed (0-255) used for "speed 100"
TURN_TOL_DEG = 10          # a turn counts as done when the IMU is within this of the target
TURN_STEP_TIMEOUT = 2.0    # seconds per 90-degree step before giving up on the IMU check
BUMP_GRACE_SEC = 0.6       # ignore "collisions" right after starting to move (the start jolt)
YAW_SIGN = -1              # Sphero IMU yaw is counter-clockwise positive; headings are clockwise
BODY_COLOR = Color(255, 90, 0)
TEXT_COLOR = Color(255, 140, 0)

ICONS = {   # 8x8, X = lit
    "heart": (["........", ".XX..XX.", "XXXXXXXX", "XXXXXXXX",
               ".XXXXXX.", "..XXXX..", "...XX...", "........"], Color(255, 0, 40)),
    "smile": (["..XXXX..", ".X....X.", "X.X..X.X", "X......X",
               "X.X..X.X", "X..XX..X", ".X....X.", "..XXXX.."], Color(0, 220, 60)),
    "sad":   (["..XXXX..", ".X....X.", "X.X..X.X", "X......X",
               "X..XX..X", "X.X..X.X", ".X....X.", "..XXXX.."], Color(0, 90, 255)),
    "check": (["........", ".......X", "......XX", "X....XX.",
               "XX..XX..", ".XXXX...", "..XX....", "........"], Color(0, 220, 60)),
    "x":     (["X......X", ".X....X.", "..X..X..", "...XX...",
               "...XX...", "..X..X..", ".X....X.", "X......X"], Color(255, 0, 0)),
}
ICON_NAMES = list(ICONS)
RED = Color(255, 0, 0)
RED_REFRESH_SEC = 3.0      # re-send the red lights this often (the BOLT can drop them)


def angdiff(a, b):
    """Smallest signed difference a - b in degrees (-180..180)."""
    return (a - b + 180) % 360 - 180


def connect_bolt():
    """Scan on a fresh thread: Bluetooth (WinRT) needs a thread whose COM state nothing
    else has touched (same trick as the Pluto scripts)."""
    out = {}

    def scan():
        try:
            out["toy"] = af.find_named_bolt()
        except Exception as e:
            out["err"] = e

    t = threading.Thread(target=scan, name="ble-scan")
    t.start()
    t.join()
    if "err" in out:
        raise out["err"]
    return out["toy"]


# Petting = a hand over Arthur changes what his light sensor sees (same idea and
# thresholds as pluto/src/arthur_lenny_states.py)
PET_CHANGE = 0.35          # light differs from normal by more than 35% ...
PET_HOLD_SEC = 0.3         # ... for at least this long
STILL_FOR_SEC = 1.0        # only trust the light once he has been still this long
BASELINE_FOLLOW = 0.05     # how fast "normal light" follows slow changes (room lights)
REACT_COOLDOWN_SEC = 4.0   # one reaction at a time, then a short break
SHAKE_DEG, SHAKES = 35, 2


class SpheroRobot:
    def __init__(self, stop_event=None, speaker=None, toy=None, api=None, all_red=False):
        """all_red=True: every light (body, front/back LEDs, matrix icons and text) stays
        pure red, so the overhead camera can always find Arthur by his red glow."""
        self.all_red = all_red
        self.body_color = RED if all_red else BODY_COLOR
        self.text_color = RED if all_red else TEXT_COLOR
        self.stop_event = stop_event or threading.Event()
        self.speaker = speaker
        self.lock = threading.RLock()          # one BLE command at a time
        self.heading = 0
        self.moving = False
        self.led_content = ""
        self.bumps = 0
        self._last_bump = 0.0
        self._move_started = 0.0
        self.bumped = threading.Event()
        self.on_event = None                   # agent sets this: on_event("petted"|"bumped", info)
        self.busy = False                      # agent sets True while running a plan
        self.reacting = False
        self.light = self.light_normal = None
        self._light_odd_since = None
        self._still_since = time.time()
        self._last_react = 0.0
        self.pets = 0

        if api is None:
            # Windows Bluetooth sometimes connects half-way ("characteristic not found",
            # timeouts): scan again and retry instead of giving up
            for attempt in range(1, 5):
                print(f"[sphero] connecting to {af.BOLT_NAME}... (shake it awake) try {attempt}/4")
                try:
                    toy = connect_bolt()
                    api = SpheroEduAPI(toy)
                    api.__enter__()
                    break
                except Exception as e:
                    print(f"[sphero] connect failed: {type(e).__name__}: {e}")
                    try:
                        if api is not None:
                            api.__exit__(None, None, None)
                    except Exception:
                        pass
                    api = None
                    if attempt == 4:
                        raise
                    time.sleep(2)
            print(f"[sphero] connected to {toy.name}")
        self.toy, self.api = toy, api

        with self.lock:
            af.speed_up(toy, collisions=True, sensors=("attitude", "ambient_light"))
            af.on_collision(self._on_bump)
            try:
                api.reset_aim()                # heading 0 = the way Arthur faces right now
            except Exception:
                pass
            self.faces = af.Faces(api)
            for name, (glyph, color) in ICONS.items():
                self.faces.add(name, glyph, RED if all_red else color)
            self._lights()
        time.sleep(0.5)                        # let the first attitude samples arrive
        self._yaw0 = self._raw_yaw() or 0.0
        threading.Thread(target=self._watch_touch, daemon=True, name="touch").start()
        if all_red:
            threading.Thread(target=self._keep_red, daemon=True, name="keep-red").start()

    # ---------- lights ----------
    def _lights(self):
        """Body light (+ front/back LEDs when all_red) in Arthur's color."""
        with self.lock:
            self.api.set_main_led(self.body_color)
            if self.all_red:
                for led in ("set_front_led", "set_back_led"):
                    try:
                        getattr(self.api, led)(RED)
                    except Exception:
                        pass

    def _keep_red(self):
        while True:
            time.sleep(RED_REFRESH_SEC)
            if not (self.moving or self.reacting):   # never in the middle of a move
                try:
                    self._lights()
                except Exception:
                    pass

    # ---------- touch sensing (runs all the time, reacts only when idle) ----------
    def _idle(self):
        return not (self.busy or self.moving or self.reacting)

    def _read_light(self):
        try:
            v = self.api.get_luminosity()
            if isinstance(v, dict):
                v = next(iter(v.values()))
            return float(v) if v is not None else None
        except Exception:
            return None

    def _watch_touch(self):
        while True:
            time.sleep(0.1)
            now = time.time()
            if not self._idle():
                self._still_since = now
                self._light_odd_since = None
                continue
            light = self._read_light()
            if light is None:
                continue
            self.light = light
            if now - self._still_since < STILL_FOR_SEC:
                continue
            if self.light_normal is None:
                self.light_normal = light
            change = abs(light - self.light_normal) / max(self.light_normal, 1.0)
            if change > PET_CHANGE:
                self._light_odd_since = self._light_odd_since or now
                if (now - self._light_odd_since >= PET_HOLD_SEC
                        and now - self._last_react > REACT_COOLDOWN_SEC):
                    self._last_react = now
                    self.pets += 1
                    self._fire("petted", {"light": round(light), "normal": round(self.light_normal),
                                          "pets": self.pets})
            else:
                self._light_odd_since = None
                self.light_normal += BASELINE_FOLLOW * (light - self.light_normal)

    def _fire(self, kind, info):
        print(f"[sphero] {kind} {info}")
        if self.on_event:
            threading.Thread(target=self.on_event, args=(kind, info), daemon=True).start()

    # ---------- reactions (called by the agent) ----------
    def shake_head(self):
        """Annoyed 'no-no': turn in place left/right and back."""
        h = self.heading
        self._move_started = time.time() + SHAKES * 0.5   # turning in place is not a bump
        for _ in range(SHAKES):
            for d in (SHAKE_DEG, -SHAKE_DEG):
                self._drive((h + d) % 360, 0)
                time.sleep(0.25)
        self._drive(h, 0)
        self._still_since = time.time()

    def flinch(self):
        """Startled: back away a little from whatever hit him, still facing it."""
        self._move_started = time.time()             # his own motion is not a new bump
        with self.lock:
            af.drive(self.toy, self.heading, -60)
        time.sleep(0.4)
        self._halt()
        self._still_since = time.time()

    # ---------- helpers ----------
    def _on_bump(self):
        now = time.time()
        if now - self._move_started < BUMP_GRACE_SEC or now - self._last_bump < 0.5:
            return
        self._last_bump = now
        self.bumps += 1
        self.bumped.set()
        print("[sphero] collision!")
        if not (self.busy or self.moving or self.reacting) and now - self._last_react > REACT_COOLDOWN_SEC:
            self._last_react = now                   # bumped/tapped while just sitting there
            self._fire("bumped", {"bumps": self.bumps})

    def _raw_yaw(self):
        o = self.api.get_orientation()
        return o.get("yaw") if o else None

    def _drive(self, heading, speed):
        with self.lock:
            af.drive(self.toy, heading, speed)

    def _halt(self):
        with self.lock:
            af.stop(self.toy, self.heading)
        self.moving = False

    # ---------- LED matrix ----------
    def led_text(self, text):
        text = str(text)[:40]
        with self.lock:
            if len(text) == 1:
                self.api.set_matrix_character(text, self.text_color)
            else:
                self.api.scroll_matrix_text(text, self.text_color, 10, False)
        self.led_content = f'text "{text}"'
        return f'showing "{text}" on the BOLT matrix'

    def led_icon(self, icon):
        icon = str(icon).lower()
        if icon not in ICONS:
            icon = "smile"
        with self.lock:
            self.faces.show(icon)
        self.led_content = f"icon {icon}"
        return f"showing {icon} icon on the BOLT matrix"

    def led_clear(self):
        with self.lock:
            self.api.clear_matrix()
        if self.all_red:              # "clear" = plain red glow, so the camera still sees him
            self._lights()
        self.led_content = "cleared"
        return "LED matrix cleared"

    # ---------- IMU ----------
    def get_yaw(self):
        """Heading-style yaw, 0-360 clockwise, 0 = the way Arthur faced at startup."""
        raw = self._raw_yaw()
        if raw is None:
            return float(self.heading)
        return round((YAW_SIGN * (raw - self._yaw0)) % 360, 1)

    @property
    def yaw(self):
        return self.get_yaw()

    def get_pitch(self):
        o = self.api.get_orientation()
        return round(o["pitch"], 1) if o else 0.0

    def get_roll(self):
        o = self.api.get_orientation()
        return round(o["roll"], 1) if o else 0.0

    # ---------- motion ----------
    def turn(self, degrees):
        """Closed loop: set the heading, then check the IMU until Arthur is really there."""
        degrees = max(-1800.0, min(1800.0, float(degrees)))
        remaining, worst = degrees, 0.0
        self.moving = True
        self._move_started = time.time()
        while abs(remaining) > 0.5 and not self.stop_event.is_set():
            step = max(-90.0, min(90.0, remaining)) if abs(degrees) > 180 else remaining
            self.heading = int(round(self.heading + step)) % 360
            self._drive(self.heading, 0)                      # rotate in place to this heading
            t0 = time.time()
            err = angdiff(self.get_yaw(), self.heading)
            while abs(err) > TURN_TOL_DEG and time.time() - t0 < TURN_STEP_TIMEOUT:
                if self.stop_event.wait(0.05):
                    break
                err = angdiff(self.get_yaw(), self.heading)
            worst = max(worst, abs(err))
            remaining -= step
        self.moving = False
        yaw = self.get_yaw()
        if self.stop_event.is_set():
            return f"turn interrupted by STOP, yaw now {yaw}"
        note = "" if worst <= TURN_TOL_DEG else f" (IMU check off by {worst:.0f} deg)"
        return f"turned {degrees:+.0f} deg, heading {self.heading}, IMU yaw {yaw}{note}"

    def move(self, seconds=1.0, speed=50):
        seconds = max(0.0, min(10.0, float(seconds)))
        speed = max(-100.0, min(100.0, float(speed)))
        bolt_speed = int(abs(speed) / 100 * MAX_SPEED) * (1 if speed >= 0 else -1)
        self.bumped.clear()
        self.moving = True
        self._move_started = time.time()
        self._drive(self.heading, bolt_speed)
        end, why = time.time() + seconds, "done"
        while time.time() < end:
            if self.stop_event.wait(0.05):
                why = "STOP"
                break
            if self.bumped.is_set():
                why = "collision"
                break
        self._halt()
        if why == "STOP":
            return "move interrupted by STOP"
        if why == "collision":
            return f"bumped into something after {time.time() - self._move_started:.1f}s, stopped"
        return f"moved at speed {speed:.0f} for {seconds:.1f}s (heading {self.heading})"

    def stop(self):
        self._halt()
        if self.speaker:
            self.speaker.stop()
        return "motors stopped"

    def wait(self, seconds=1.0):
        seconds = max(0.0, min(10.0, float(seconds)))
        if self.stop_event.wait(seconds):
            return "wait interrupted by STOP"
        return f"waited {seconds:.1f}s"

    # ---------- voice ----------
    def say(self, text):
        if self.speaker:
            self.speaker.say(text)
        else:
            print(f'[say] "{text}"')
        return f'said "{text}"'

    def close(self):
        try:
            self._halt()
            self.api.__exit__(None, None, None)
        except Exception:
            pass


if __name__ == "__main__":
    # Hardware smoke test:  python sphero_robot.py
    from tts import Speaker
    r = SpheroRobot(speaker=Speaker())
    try:
        print(r.led_icon("smile"))
        print("yaw", r.get_yaw(), "pitch", r.get_pitch(), "roll", r.get_roll())
        print(r.turn(90))
        print(r.turn(-90))
        print(r.led_text("Hi"))
        print(r.say("Well. I'm awake."))
    finally:
        r.close()
