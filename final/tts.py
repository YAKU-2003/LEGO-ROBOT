"""
tts.py - Arthur speaks out loud through the laptop speakers (the BOLT has none).

Two voices:
  1. "clone" (default): Arthur speaks in a voice cloned from the builder's OWN recording
     (voice_ref/my_voice.wav) by Chatterbox on the GPU. It runs as a small local server
     (voice_clone.py serve, in the Python 3.11 env .venv-voice) that this module starts
     by itself and that plays the audio. About 3 s per sentence.
  2. "windows": Windows' built-in speech engine (SAPI). Instant, offline, robotic.
     Used automatically while the clone server is still loading, or if it fails.

All SAPI speech runs on one dedicated thread that owns its own COM apartment, so it never
touches the COM state that the Sphero's Bluetooth (bleak/WinRT) needs. The cloned voice
runs in a separate process, so it can't touch it either.

    from tts import Speaker
    sp = Speaker()
    sp.say("Well. Didn't hear you come in.")          # blocks until spoken
    sp.say("Stopping.", wait=False)
    sp.stop()                                         # drop queued lines
"""

import atexit
import os
import queue
import subprocess
import threading
import time

import requests
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
VOICE_PY = os.path.join(HERE, ".venv-voice", "Scripts", "python.exe")
VOICE_URL = "http://127.0.0.1:5002"

PITCH = 0          # SAPI absmiddle pitch, -10..10 (0 = normal). Higher = smaller robot
RATE = -2          # -10..10 (0 = normal). Negative = slower drawl
VOLUME = 100
PREFERRED_VOICES = ("David", "Mark", "George", "Guy")   # male system voices, first found wins

SVSF_XML = 8


class Speaker:
    def __init__(self, pitch=PITCH, rate=RATE, enabled=True, clone=True):
        self.pitch, self.rate, self.enabled = pitch, rate, enabled
        self.voice_name = None
        self._jobs = queue.Queue()
        self._ready = threading.Event()
        self._voice = None
        self.error = None
        self.clone_ready = False
        self._server = None
        if clone:
            self._start_clone_server()
        threading.Thread(target=self._loop, daemon=True, name="tts").start()
        self._ready.wait(5)

    # ---------- cloned voice (separate process) ----------
    def _start_clone_server(self):
        try:
            requests.get(VOICE_URL, timeout=0.5)
            self.clone_ready = True              # already running (e.g. started by hand)
            print("[tts] cloned voice server already running")
            return
        except Exception:
            pass
        if not (os.path.exists(VOICE_PY) and os.path.exists(os.path.join(HERE, "voice_ref", "my_voice.wav"))):
            print("[tts] cloned voice not set up (.venv-voice or voice_ref/my_voice.wav missing): Windows voice")
            return
        log = open(os.path.join(HERE, "voice_server.log"), "w", encoding="utf-8")
        self._server = subprocess.Popen([VOICE_PY, "-u", os.path.join(HERE, "voice_clone.py"), "serve"],
                                        cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        atexit.register(self.close)
        print("[tts] loading cloned voice in the background (Windows voice until it's ready)")

        def wait_ready():
            t0 = time.time()
            while self._server and self._server.poll() is None and time.time() - t0 < 600:
                try:
                    requests.get(VOICE_URL, timeout=0.5)
                    self.clone_ready = True
                    print(f"[tts] cloned voice ready ({time.time() - t0:.0f}s)")
                    return
                except Exception:
                    time.sleep(1)
            print("[tts] cloned voice server did not start: see voice_server.log. Using Windows voice")
        threading.Thread(target=wait_ready, daemon=True, name="tts-clone-wait").start()

    def _say_clone(self, text):
        try:
            requests.post(VOICE_URL + "/say", json={"text": text}, timeout=60).raise_for_status()
            return True
        except Exception as e:
            print(f"[tts] cloned voice failed ({type(e).__name__}): Windows voice")
            return False

    def close(self):
        if self._server and self._server.poll() is None:
            self._server.terminate()
        self._server = None

    def _loop(self):
        try:
            import pythoncom
            import win32com.client
            pythoncom.CoInitialize()
            self._voice = win32com.client.Dispatch("SAPI.SpVoice")
            for v in self._voice.GetVoices():
                desc = v.GetDescription()
                if any(p in desc for p in PREFERRED_VOICES):
                    self._voice.Voice = v
                    break
            self.voice_name = self._voice.Voice.GetDescription()
            self._voice.Volume = VOLUME
        except Exception as e:           # no speech engine: print only
            self.error = repr(e)
            self._voice = None
        self._ready.set()
        while True:
            text, done = self._jobs.get()
            try:
                if not self.enabled:
                    pass
                elif self.clone_ready and self._say_clone(text):
                    pass
                elif self._voice is not None:
                    xml = (f'<rate absspeed="{self.rate}"><pitch absmiddle="{self.pitch}">'
                           f'{escape(text)}</pitch></rate>')
                    self._voice.Speak(xml, SVSF_XML)
            except Exception as e:
                print(f"[tts] error: {e!r}")
            finally:
                if done:
                    done.set()

    def say(self, text, wait=True, timeout=60):
        text = str(text).strip()
        if not text:
            return
        print(f'[say] "{text}"')
        done = threading.Event() if wait else None
        self._jobs.put((text, done))
        if done:
            done.wait(timeout)

    def stop(self):
        """Drop anything queued. (The line playing now finishes: lines are short, and the
        COM voice object may only be touched from its own thread.)"""
        with self._jobs.mutex:
            self._jobs.queue.clear()


if __name__ == "__main__":
    sp = Speaker()
    print("voice:", sp.voice_name, "| error:", sp.error)
    sp.say("Well. Didn't hear you come in.")
    sp.say("I'm a ball, mister. Ain't got legs for that.")
