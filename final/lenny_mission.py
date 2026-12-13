"""
lenny_mission.py - the LLM's "find_lenny" skill: Arthur drives to Lenny (the yellow ball)
with the overhead camera, A* path planning and the Lenny state machine.

All the real work is the Pluto project's code, copied into pluto_src/
(arthur_lenny_states.py -> arthur_finds_lenny.py -> lenny_finder.py):
  camera + color detection (Lenny = yellow, Arthur = red glow, obstacles), A* on an
  obstacle grid, camera<->heading calibration (two test moves), and the states
  IDLE / SEARCH / APPROACH / BLOCKED / STARTLED / GREET / ANNOYED / DONE.

This file only changes how it is driven:
  * it borrows the agent's Bluetooth connection (a BOLT accepts only one)
  * a run is started by the LLM tool and ends at DONE, on STOP, or on a time limit
  * every state change is reported to the agent (MQTT status) via on_update
  * greet / annoyed use Arthur's persona voice (on_say) instead of game clips
  * the window (camera picker incl. DroidCam URL, click-to-teach colors, A* path)
    runs in its own thread so the agent keeps working

    m = LennyMission(sphero_robot)          # opens the camera window
    result = m.run(timeout=90, stop_event=..., on_update=print, on_say=print)
"""

import os
import sys
import threading
import time

PLUTO_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pluto_src")
if PLUTO_SRC not in sys.path:
    sys.path.insert(0, PLUTO_SRC)

import arthur_fast as af                       # noqa: E402  (before spherov2: Py3.14 shim)
import arthur_lenny_states as als              # noqa: E402

IDLE, SEARCH, APPROACH, DONE = als.IDLE, als.SEARCH, als.APPROACH, als.DONE
GREET, ANNOYED = als.GREET, als.ANNOYED


class _LLMLennyStates(als.ArthurLennyStates):
    """Pluto's state machine, with the robot connection and voice handed in from outside."""

    def __init__(self, root, robot):
        self._robot = robot
        self.on_say = None
        super().__init__(root)
        root.title("Arthur finds Lenny (LLM skill)")
        self.connect_btn.config(text="(connected by the agent)", state="disabled")

    # use the agent's connection instead of opening a second one
    def connect(self):
        self.toy, self.b = self._robot.toy, self._robot.api
        self.robot_status = "Connected through the agent. Pick the camera, check both balls are circled."

    # voice: persona lines instead of the game clips
    def greet(self, toy, mem):
        if mem.entered:
            self._stop(toy, mem)
            mem.clip = "persona"
            if self.on_say:
                threading.Thread(target=self.on_say, args=("greet_lenny",), daemon=True).start()
        self.robot_status = "GREET — found Lenny!"

    def annoyed(self, toy, mem):
        if mem.entered:
            self._stop(toy, mem)
            self.annoyed_count += 1
            if self.on_say:
                threading.Thread(target=self.on_say, args=("petted",), daemon=True).start()
            h = mem.last_sent[0] if mem.last_sent else 0
            for _ in range(als.ANNOYED_SHAKES):          # shake his "head"
                for d in (als.ANNOYED_SHAKE_DEG, -als.ANNOYED_SHAKE_DEG):
                    af.drive(toy, (h + d) % 360, 0)
                    time.sleep(0.25)
            af.drive(toy, h, 0)
        self.robot_status = "ANNOYED — petted in the middle of a job"

    # run_behavior() looks behaviors up in this table, so the overrides must be in it too
    BEHAVIORS = {**als.ArthurLennyStates.BEHAVIORS, GREET: greet, ANNOYED: annoyed}


class LennyMission:
    def __init__(self, robot):
        self.robot = robot
        self.app = None
        self.error = None
        ready = threading.Event()
        threading.Thread(target=self._ui, args=(ready,), daemon=True, name="lenny-window").start()
        ready.wait(20)
        if self.app is None:
            raise RuntimeError(f"camera window failed: {self.error}")

    def _ui(self, ready):
        import tkinter as tk
        try:
            root = tk.Tk()
            self.app = _LLMLennyStates(root, self.robot)
        except Exception as e:
            self.error = repr(e)
            ready.set()
            return
        ready.set()
        root.mainloop()
        self.app = None                                  # window closed

    @property
    def available(self):
        return self.app is not None and not self.app.quit.is_set()

    def run(self, timeout=90, stop_event=None, on_update=None, on_say=None):
        """Run one 'find Lenny' attempt. Returns (found: bool, text)."""
        app = self.app
        if not self.available:
            return False, "the camera window is closed, so I can't see Lenny"
        r = self.robot
        app.on_say = on_say
        toy = r.toy
        app.lights_on()                                  # red glow: how the camera finds Arthur
        app.state, mem = SEARCH, als.Memory()
        app.go_flag = app.stop_flag = app.bump_flag = False
        app.running = True
        t0, last_status = time.time(), None
        result = (False, "time limit reached before I found Lenny")
        try:
            while not app.quit.is_set():
                if stop_event is not None and stop_event.is_set():
                    result = (False, "stopped by the user")
                    break
                if time.time() - t0 > timeout:
                    break
                app.run_behavior(app.state, toy, mem)
                mem.entered = False
                time.sleep(als.TICK_SEC)
                mem.sensors = app.read_sensors(mem)
                nxt, why = app.lookup_next_state(app.state, mem.sensors)
                if why:
                    print(f"[lenny] {app.state} --{why}--> {nxt}")
                    app.state, mem.entered, mem.entered_at = nxt, True, time.time()
                if app.robot_status != last_status and on_update:
                    last_status = app.robot_status
                    on_update(app.state, last_status.split("|")[0].strip())
                if app.state == DONE:
                    result = (True, f"found Lenny in {time.time() - t0:.0f} s")
                    break
                if app.state == IDLE:                    # the window's Stop button
                    result = (False, "stopped from the camera window")
                    break
        finally:
            app._stop(toy, mem)
            app.running = False
            app.state = IDLE
            if mem.last_sent:                            # keep the agent's heading in sync
                r.heading = mem.last_sent[0]
            r.moving = False
            try:                                         # back to his normal colors (red in camera mode)
                r._lights()
            except Exception:
                pass
        return result
