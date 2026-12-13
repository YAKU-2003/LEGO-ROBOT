"""
unoq_robot.py - the UNO Q's own body: its real 8 x 13 LED matrix.

Runs on the board's Linux side next to agent.py:

    python agent.py --robot unoq ...

The microcontroller runs the App Lab app in unoq-matrix-app/ (sketch draws whatever
frame it is given). This file talks to it directly through the board's Bridge router
(/var/run/arduino-router.sock, MessagePack-RPC), so the agent does not have to live
inside App Lab's container.

Text and icons are rendered here with the same 3x5 font/icons as the simulated robot;
words wider than 13 columns scroll (a background thread sends one frame per step).
IMU and motors are still simulated (inherited from SimRobot): the board has no IMU.
"""

import socket
import threading
import time

import msgpack

from robot import COLS, ROWS, SimRobot

SOCK = "/var/run/arduino-router.sock"
SCROLL_STEP_S = 0.12


class Bridge:
    """Minimal MessagePack-RPC client for the Arduino router (same protocol App Lab uses)."""

    def __init__(self, path=SOCK, timeout=3.0):
        self.path, self.timeout = path, timeout
        self.lock = threading.Lock()
        self.msgid = 0
        self.sock = None

    def _connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.path)
        self.sock = s
        self.unpacker = msgpack.Unpacker(raw=False)

    def call(self, method, *params):
        with self.lock:
            for attempt in range(2):                 # reconnect once if the router restarted
                try:
                    if self.sock is None:
                        self._connect()
                    self.msgid = (self.msgid + 1) % 2**31
                    mid = self.msgid
                    self.sock.sendall(msgpack.packb([0, mid, method, list(params)]))
                    while True:
                        for msg in self.unpacker:
                            if msg[0] == 1 and msg[1] == mid:          # [1, id, error, result]
                                if msg[2]:
                                    raise RuntimeError(f"bridge {method}: {msg[2]}")
                                return msg[3]
                        data = self.sock.recv(4096)
                        if not data:
                            raise ConnectionError("router closed the connection")
                        self.unpacker.feed(data)
                except (OSError, ConnectionError):
                    self.close()
                    if attempt:
                        raise

    def close(self):
        try:
            if self.sock:
                self.sock.close()
        finally:
            self.sock = None


def frame_string(rows, offset=0):
    """8 rows of '#'/'.' (any width) -> the 104-char '0'/'7' string for 13 columns at offset."""
    out = []
    for r in rows[:ROWS]:
        window = (r + "." * COLS)[offset:offset + COLS].ljust(COLS, ".")
        out.append("".join("7" if c == "#" else "0" for c in window))
    return "".join(out)


class UnoQRobot(SimRobot):
    def __init__(self, stop_event=None, speaker=None):
        super().__init__(stop_event=stop_event, speaker=speaker)
        self.bridge = Bridge()
        self._scroll_gen = 0                  # bumping it stops the current scroll
        self.bridge.call("frame", frame_string(["." * COLS] * ROWS))
        print("[unoq] LED matrix connected through the Bridge router")

    def _print_matrix(self, rows, label):     # keep the terminal drawing for the log
        super()._print_matrix(rows, label)

    def _show(self, rows, label):
        super()._show(rows, label)
        self._scroll_gen += 1
        gen = self._scroll_gen
        width = len(rows[0]) if rows else COLS
        try:
            self.bridge.call("frame", frame_string(rows))
        except Exception as e:
            print(f"[unoq] matrix error: {e!r}")
            return
        if width > COLS:                      # marquee until something else is shown
            threading.Thread(target=self._scroll, args=(rows, width, gen), daemon=True).start()

    def _scroll(self, rows, width, gen):
        padded = [r + "." * COLS for r in rows]
        total = width + COLS
        pos = 0
        time.sleep(0.8)                       # let people read the start first
        while gen == self._scroll_gen:
            pos = (pos + 1) % total
            try:
                self.bridge.call("frame", frame_string(padded, pos))
            except Exception:
                return
            time.sleep(SCROLL_STEP_S)

    def close(self):
        self._scroll_gen += 1
        try:
            self.bridge.call("clear")
        except Exception:
            pass
        self.bridge.close()


if __name__ == "__main__":
    r = UnoQRobot()
    print(r.led_text("Hi"))
    time.sleep(2)
    print(r.led_icon("heart"))
    time.sleep(2)
    print(r.led_text("HELLO FRED"))
    time.sleep(5)
    r.close()
