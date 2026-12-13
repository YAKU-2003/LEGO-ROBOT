"""
robot.py - the robot's "skills" (the things the LLM is allowed to make it do).

Right now this is a SIMULATED robot that runs on the laptop:
  * an 8x13 LED matrix (same size as the UNO Q's) drawn in the terminal
  * an IMU (yaw / pitch / roll) whose yaw changes when the robot turns
  * motors (move / turn / stop)

Later, each method can be swapped for a real UNO Q Bridge call
(e.g. Bridge.call("led_text", text)) without touching the LLM code.
"""

import random
import time

ROWS, COLS = 8, 13

# --- tiny 3x5 font for the LED matrix -------------------------------------
FONT = {
    "A": [".#.", "#.#", "###", "#.#", "#.#"], "B": ["##.", "#.#", "##.", "#.#", "##."],
    "C": [".##", "#..", "#..", "#..", ".##"], "D": ["##.", "#.#", "#.#", "#.#", "##."],
    "E": ["###", "#..", "##.", "#..", "###"], "F": ["###", "#..", "##.", "#..", "#.."],
    "G": [".##", "#..", "#.#", "#.#", ".##"], "H": ["#.#", "#.#", "###", "#.#", "#.#"],
    "I": ["###", ".#.", ".#.", ".#.", "###"], "J": ["..#", "..#", "..#", "#.#", ".#."],
    "K": ["#.#", "#.#", "##.", "#.#", "#.#"], "L": ["#..", "#..", "#..", "#..", "###"],
    "M": ["#.#", "###", "###", "#.#", "#.#"], "N": ["##.", "#.#", "#.#", "#.#", "#.#"],
    "O": [".#.", "#.#", "#.#", "#.#", ".#."], "P": ["##.", "#.#", "##.", "#..", "#.."],
    "Q": [".#.", "#.#", "#.#", "##.", ".##"], "R": ["##.", "#.#", "##.", "#.#", "#.#"],
    "S": [".##", "#..", ".#.", "..#", "##."], "T": ["###", ".#.", ".#.", ".#.", ".#."],
    "U": ["#.#", "#.#", "#.#", "#.#", "###"], "V": ["#.#", "#.#", "#.#", "#.#", ".#."],
    "W": ["#.#", "#.#", "###", "###", "#.#"], "X": ["#.#", "#.#", ".#.", "#.#", "#.#"],
    "Y": ["#.#", "#.#", ".#.", ".#.", ".#."], "Z": ["###", "..#", ".#.", "#..", "###"],
    "0": ["###", "#.#", "#.#", "#.#", "###"], "1": [".#.", "##.", ".#.", ".#.", "###"],
    "2": ["##.", "..#", ".#.", "#..", "###"], "3": ["##.", "..#", ".#.", "..#", "##."],
    "4": ["#.#", "#.#", "###", "..#", "..#"], "5": ["###", "#..", "##.", "..#", "##."],
    "6": [".##", "#..", "###", "#.#", "###"], "7": ["###", "..#", ".#.", ".#.", ".#."],
    "8": ["###", "#.#", "###", "#.#", "###"], "9": ["###", "#.#", "###", "..#", "##."],
    " ": ["...", "...", "...", "...", "..."], "!": [".#.", ".#.", ".#.", "...", ".#."],
    "?": ["##.", "..#", ".#.", "...", ".#."], ".": ["...", "...", "...", "...", ".#."],
    "-": ["...", "...", "###", "...", "..."], ":": ["...", ".#.", "...", ".#.", "..."],
}

ICONS = {
    "heart": [".............", "...##...##...", "..####.####..", "..#########..",
              "...#######...", "....#####....", ".....###.....", "......#......"],
    "smile": ["....#####....", "...#.....#...", "..#.#...#.#..", "..#.......#..",
              "..#.#...#.#..", "..#..###..#..", "...#.....#...", "....#####...."],
    "sad":   ["....#####....", "...#.....#...", "..#.#...#.#..", "..#.......#..",
              "..#..###..#..", "..#.#...#.#..", "...#.....#...", "....#####...."],
    "check": [".............", "..........#..", ".........##..", "..#.....##...",
              "..##...##....", "...##.##.....", "....###......", ".....#......."],
    "x":     [".............", "...##...##...", "....##.##....", ".....###.....",
              ".....###.....", "....##.##....", "...##...##...", "............."],
}
ICON_NAMES = list(ICONS)


def text_to_rows(text):
    """Render text with the 3x5 font into 8 rows (may be wider than 13 -> scrolls)."""
    rows = ["" for _ in range(ROWS)]
    for ch in text.upper():
        glyph = FONT.get(ch, FONT["?"])
        for r in range(ROWS):
            g = glyph[r - 1] if 1 <= r <= 5 else "..."
            rows[r] += g + "."
    return rows


class SimRobot:
    """Simulated UNO Q robot. Every public method = one skill the LLM can call."""

    def __init__(self, on_display=None, stop_event=None, speaker=None):
        import threading
        self.stop_event = stop_event or threading.Event()
        self.speaker = speaker
        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.led_content = ""          # what is on the matrix right now
        self.matrix = ["." * COLS] * ROWS
        self.moving = False
        self.on_display = on_display   # callback so the GUI/status can see the LED

    # ---------- LED matrix ----------
    def _show(self, rows, label):
        self.matrix = rows
        self.led_content = label
        self._print_matrix(rows, label)
        if self.on_display:
            self.on_display(label, rows)

    def _print_matrix(self, rows, label):
        width = max(COLS, len(rows[0]))
        bar = "+" + "-" * (width * 2) + "+"
        print(f"\n  LED MATRIX ({label})")
        print("  " + bar)
        for r in rows:
            print("  |" + "".join("##" if c == "#" else "  " for c in r.ljust(width, ".")) + "|")
        print("  " + bar + "\n", flush=True)

    def led_text(self, text):
        text = str(text)[:40]
        self._show(text_to_rows(text), f'text "{text}"')
        return f'showing "{text}" on LED matrix'

    def led_icon(self, icon):
        icon = str(icon).lower()
        if icon not in ICONS:
            icon = "smile"
        self._show(ICONS[icon], f"icon {icon}")
        return f"showing {icon} icon on LED matrix"

    def led_clear(self):
        self._show(["." * COLS] * ROWS, "cleared")
        return "LED matrix cleared"

    # ---------- IMU ----------
    def _noise(self):
        return random.uniform(-0.4, 0.4)

    def get_yaw(self):
        return round((self.yaw + self._noise()) % 360, 1)

    def get_pitch(self):
        return round(self.pitch + self._noise(), 1)

    def get_roll(self):
        return round(self.roll + self._noise(), 1)

    # ---------- motors ----------
    def turn(self, degrees):
        degrees = max(-1800.0, min(1800.0, float(degrees)))
        self.moving = True
        dur = min(abs(degrees) / 180.0, 2.0)          # pretend it takes time
        t0 = time.time()
        self.stop_event.wait(dur)                       # returns early on STOP
        done = degrees * min(1.0, (time.time() - t0) / dur) if dur else degrees
        self.yaw = (self.yaw + done) % 360
        if self.stop_event.is_set():
            self.moving = False
            return f"turn interrupted by STOP after {done:+.0f} deg"
        self.moving = False
        return f"turned {degrees:+.0f} deg, yaw now {self.yaw:.1f}"

    def move(self, seconds=1.0, speed=50):
        seconds = max(0.0, min(10.0, float(seconds)))
        speed = max(-100.0, min(100.0, float(speed)))
        self.moving = True
        if self.stop_event.wait(min(seconds, 3.0)):
            self.moving = False
            return "move interrupted by STOP"
        self.moving = False
        return f"moved at speed {speed:.0f} for {seconds:.1f}s"

    def stop(self):
        self.moving = False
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
        pass
