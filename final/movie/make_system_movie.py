"""
make_system_movie.py - the 1-minute "how the whole system works" movie: paper cut-outs, no voice.

  python movie/make_system_movie.py            -> system_movie.mp4 (1920x1080)
  python movie/make_system_movie.py --stills   -> stills/system_check.png, to check the layout
  python movie/make_system_movie.py --lenny a_star.mp4 12 --annoyed touched.mp4 3
        cuts in real clips after the matching paper scene (the number = second to start from)
"""
import argparse, functools, heapq, math, subprocess
import cv2, imageio_ffmpeg
from PIL import Image, ImageDraw
import make_movie as M
from make_movie import (W, H, HERE, POSES, FPS, INK, CREAM, RED, TEAL, GOLD, GREY, WHITE, Stage, card, come, font, matrix, paper, pop, prog, title)

BROWN, YELLOW = (150, 108, 72), (250, 214, 70)
CLIP_S = 6                                              # seconds of each real clip


# ------------------------------------------------------------------ extra paper pieces
@functools.lru_cache(None)
def robot(mood="ok", size=300):
    im = Image.new("RGBA", (300, 300), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((6, 6, 294, 294), fill=RED + (255,)); d.ellipse((30, 24, 270, 264), fill=(222, 86, 66, 255))
    for x in (105, 195):
        d.ellipse((x - 24, 110, x + 24, 170), fill=WHITE + (255,)); d.ellipse((x - 10, 130, x + 12, 158), fill=INK + (255,))
    if mood == "angry":
        d.line((70, 92, 132, 118), fill=INK, width=13); d.line((230, 92, 168, 118), fill=INK, width=13)
        d.arc((105, 200, 195, 260), 200, 340, fill=INK, width=9)
    else: d.arc((105, 165, 195, 225), 20, 160, fill=INK, width=9)
    return im.resize((size, size), Image.LANCZOS)


@functools.lru_cache(None)
def lenny(size=90):
    im = Image.new("RGBA", (200, 200), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((4, 4, 196, 196), fill=YELLOW + (255,)); d.ellipse((60, 70, 82, 98), fill=INK); d.ellipse((118, 70, 140, 98), fill=INK)
    d.arc((60, 90, 140, 150), 10, 170, fill=INK, width=8)
    return im.resize((size, size), Image.LANCZOS)


@functools.lru_cache(None)
def hand():
    im = Image.new("RGBA", (340, 420), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = (226, 172, 134, 255)
    for i, (x, l) in enumerate(((60, 190), (120, 240), (180, 230), (240, 180))): d.rounded_rectangle((x, 400 - l, x + 50, 400), 25, fill=c)
    d.rounded_rectangle((55, 20, 295, 270), 60, fill=c); d.rounded_rectangle((10, 120, 70, 290), 28, fill=c)
    return im


@functools.lru_cache(None)
def laptop():
    im = Image.new("RGBA", (620, 430), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((50, 10, 570, 350), 18, fill=(70, 76, 88, 255)); d.rectangle((72, 32, 548, 328), fill=WHITE + (255,))
    d.polygon([(0, 420), (40, 352), (580, 352), (620, 420)], fill=(150, 156, 166, 255))
    return im


# ------------------------------------------------------------------ a real A* run on the paper map
COLS, ROWS, CELL, X0, Y0 = 13, 7, 88, 110, 220
WALLS = {(4, 1), (4, 2), (4, 3), (4, 4), (5, 4), (8, 2), (8, 3), (8, 4), (8, 5), (8, 6)}
START, GOAL = (1, 3), (11, 4)


def astar():
    h = lambda c: math.hypot(c[0] - GOAL[0], c[1] - GOAL[1])
    q, g, frm, order = [(h(START), START)], {START: 0}, {}, []
    while q:
        _, c = heapq.heappop(q)
        if c in order: continue
        order.append(c)
        if c == GOAL: break
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                n = (c[0] + dx, c[1] + dy)
                if n == c or not (0 <= n[0] < COLS and 0 <= n[1] < ROWS) or n in WALLS: continue
                if dx and dy and ((c[0] + dx, c[1]) in WALLS or (c[0], c[1] + dy) in WALLS): continue     # no corner cutting
                ng = g[c] + math.hypot(dx, dy)
                if ng < g.get(n, 1e9) - 1e-9: g[n] = ng; frm[n] = c; heapq.heappush(q, (ng + h(n), n))
    path = [GOAL]
    while path[-1] != START: path.append(frm[path[-1]])
    return order, path[::-1]


ORDER, PATH = astar()
at = lambda c: (X0 + (c[0] + .5) * CELL, Y0 + (c[1] + .5) * CELL)


def along(p):
    """Point a fraction p of the way along the path (by cells)."""
    f = p * (len(PATH) - 1); i = min(int(f), len(PATH) - 2); a, b = at(PATH[i]), at(PATH[i + 1]); k = f - i
    return a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k


# ------------------------------------------------------------------ scenes
CMD = "go find Lenny and tell\nfred when you've got him"


def s_title(S, t, T):
    come(S, card("How my robot listens", 100, CREAM, pad=60), (W / 2, 360), t, .1, dur=.6)
    come(S, card("the whole system in one minute", 44, GOLD), (W / 2, 570), t, .9, (0, 600), .6)
    if t > 1: p = prog(t, 1, 2.6); S.put(robot(), (-200 + 1160 * p, 840), rot=-720 * p, key="r", wob=.5)


def s_send(S, t, T):
    title(S, 1, "1. You type a sentence", t)
    come(S, laptop(), (420, 560), t, .3, (-900, 0), .6, key="lap")
    come(S, card("MQTT\nmailbox", 54, TEAL, WHITE, w=330, h=260), (1080, 540), t, .9, (0, -800), .6)
    come(S, card("ME193/q/yash/cmd", 34, GOLD, INK, "mono"), (1080, 725), t, 1.5, (0, 600), .6)
    come(S, robot(), (1640, 540), t, 1.2, (700, 0), .6, key="r")
    p = prog(t, 3, 2.6)
    if t > 1.4: S.put(card(CMD, 34, CREAM), (420 + 1220 * p, 515 + 250 * p ** 3 - 210 * abs(math.sin(math.pi * 2 * p))), rot=5 * math.sin(p * 9), key="cmd")
    come(S, card("/status is answered right away: what am I doing?", 38, CREAM), (W / 2, 920), t, 5.2, (0, 300), .6)


def s_plan(S, t, T):
    title(S, 2, "2. A language model writes a plan", t)
    come(S, card(CMD, 40, CREAM), (370, 520), t, .3, (-900, 0), .6)
    come(S, card("transformer", 62, RED, WHITE, w=470, h=280), (960, 520), t, .8, (0, 900), .6)
    if t > 1.7: S.arrow((645, 520), (715, 520))
    if t > 2.6: S.arrow((1205, 520), (1275, 520))
    for i, (a, b) in enumerate((("move", "60 seconds"), ("find_lenny", ""), ("mqtt_send", "to fred"))):
        come(S, card(f"{a}  {b}".strip(), 40, WHITE, INK, "mono", w=520), (1560, 380 + 140 * i), t, 2.8 + .45 * i, (800, 0), .6)
    come(S, card("It picks from 15 skills. It only writes, it never moves.", 40, GOLD), (W / 2, 880), t, 4.8, (0, 300), .6)


def s_check(S, t, T):
    title(S, 3, "3. Plain code checks the plan", t)
    p = prog(t, 2.4, .8)
    for i, (a, b) in enumerate((("move", "60 seconds"), ("find_lenny", ""), ("mqtt_send", "to fred"))):
        x, y = W / 2 - 120, 330 + 150 * i
        if i == 0:
            if p < 1: S.put(card(f"{a}  {b}", 46, WHITE, INK, "mono", w=620), (x - 1500 * p, y + 200 * p), rot=-40 * p, key="c0")
            if 1 < t and p < .05: S.yarn((x - 330, y + 30), (x + 330, y - 30), RED, 14, 0, prog(t, 1, .5), "x")
        else:
            S.put(card(f"{a}  {b}".strip(), 46, WHITE, INK, "mono", w=620), (x, y), key=f"c{i}")
            pop(S, card("OK", 44, TEAL, WHITE, w=130), (x + 430, y), t, 3 + .4 * i, f"ok{i}", rot=-6)
    if 1.2 < t < 3: pop(S, card("nobody asked for that", 40, RED, WHITE), (W / 2 + 500, 330), t, 1.2, "no", rot=3)
    come(S, card("Small models add odd steps, so the code removes them", 40, GOLD), (W / 2, 880), t, 3.6, (0, 300), .6)


def s_lenny(S, t, T):
    title(S, 4, "4. Arthur finds Lenny", t)
    S.put(paper(COLS * CELL + 30, ROWS * CELL + 30, (222, 214, 196), "floor"), (X0 + COLS * CELL / 2, Y0 + ROWS * CELL / 2), key="floor", wob=.3)
    d = ImageDraw.Draw(S.im)
    n = int(max(0, (t - 2.2) / 2.6) * len(ORDER))
    for c in ORDER[:n]:
        if c in (START, GOAL): continue
        x, y = at(c); d.rectangle((x - 40, y - 40, x + 40, y + 40), fill=(170, 208, 200))
    for x in range(COLS + 1): d.line((X0 + x * CELL, Y0, X0 + x * CELL, Y0 + ROWS * CELL), fill=(196, 186, 166), width=2)
    for y in range(ROWS + 1): d.line((X0, Y0 + y * CELL, X0 + COLS * CELL, Y0 + y * CELL), fill=(196, 186, 166), width=2)
    for c in sorted(WALLS): S.put(paper(CELL - 12, CELL - 12, BROWN, c), at(c), key=str(c), wob=.5)
    if t > 5:
        pts = [at(c) for c in PATH]; k = prog(t, 5, 1) * (len(pts) - 1)
        for i in range(int(k)): d.line((pts[i], pts[i + 1]), fill=RED, width=12)
    g = prog(t, 6.3, 4) * .93
    S.put(lenny(92), at(GOAL), key="len", rot=8 * math.sin(t * 5) if t > 10.3 else 0)
    x, y = along(g); S.put(robot("ok", 84), (x, y), key="art", rot=0)
    notes = ((.4, "overhead camera:\nred = Arthur, yellow = Lenny", CREAM, INK), (2.4, "A* searches the\nfree squares", TEAL, WHITE),
             (5, "shortest clear path", RED, WHITE), (10.3, "found him!", GOLD, INK))
    for i, (a, s, b, f) in enumerate(notes): come(S, card(s, 36, b, f), (1600, 280 + 165 * i), t, a, (700, 0), .5)
    come(S, card("no neural network here, just geometry", 36, CREAM), (X0 + COLS * CELL / 2, 925), t, 7, (0, 300), .6)


def s_reply(S, t, T):
    title(S, 5, "5. He reports back", t)
    come(S, robot(), (400, 560), t, .1, (-700, 0), .5, key="r")
    come(S, card("MQTT\nmailbox", 54, TEAL, WHITE, w=330, h=260), (960, 560), t, .3, (0, -800), .5)
    come(S, card("fred", 64, GOLD, w=300, h=240), (1530, 560), t, .5, (700, 0), .5)
    p = prog(t, 1.4, 2)
    if t > 1.1: S.put(card('"I found Lenny"', 44, CREAM), (430 + 1100 * p, 440 - 170 * abs(math.sin(math.pi * 2 * p))), key="m", rot=5 * math.sin(p * 8))


def s_annoyed(S, t, T):
    title(S, 6, "He also has feelings", t)
    touch = t > 1.6; shake = 60 * math.sin(t * 16) * (2.2 < t < 4.4)
    S.put(robot("angry" if touch else "ok", 380), (760 + shake, 620), key="r", rot=shake / 6)
    y = 60 + 340 * prog(t, .5, 1) - 900 * prog(t, 2.2, .8)
    if y > -300: S.put(hand(), (760, y), key="h", lift=2)
    if touch: come(S, card("light sensor goes dark\n= someone's hand", 40, CREAM), (1440, 400), t, 1.6, (800, 0), .5)
    come(S, card("shake head, grumble,\nget grumpier each time", 40, RED, WHITE), (1440, 640), t, 2.8, (800, 0), .5)


def s_unoq(S, t, T):
    title(S, 7, "The same idea fits on an Arduino UNO Q", t)
    come(S, matrix(t > 2), (560, 520), t, .1, (-900, 0), .5, key="mx")
    come(S, card("smaller model, right on the board", 42, GOLD), (1350, 400), t, .6, (900, 0), .5)
    come(S, card("real LED matrix", 42, CREAM), (1350, 530), t, 1.1, (900, 0), .5)
    come(S, card("about 9 seconds per command", 42, CREAM), (1350, 660), t, 1.6, (900, 0), .5)


def s_end(S, t, T):
    come(S, card("Listen. Plan. Check. Act. Reply.", 84, CREAM, pad=50), (W / 2, 400), t, 0, dur=.5)
    come(S, card("Yash Kulkarni     ME193 Final Project", 42, GOLD), (W / 2, 620), t, .7, (0, 500), .5)
    S.put(robot(), (760, 850), key="r"); S.put(lenny(150), (1150, 900), key="l")


SCENES = [("title", 4, s_title), ("send", 7, s_send), ("plan", 7, s_plan), ("check", 5.5, s_check), ("lenny", 11, s_lenny),
          ("reply", 4.5, s_reply), ("annoyed", 6, s_annoyed), ("unoq", 5, s_unoq), ("end", 4, s_end)]


# ------------------------------------------------------------------ real clips, as a photo print on the desk
def clip_frames(path, start, seconds=CLIP_S):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(5) or 30
    if not cap.isOpened(): raise SystemExit(f"can't open {path}")
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000); out, want = [], 0
    for i in range(int((seconds + 1) * fps)):
        ok, f = cap.read()
        if not ok: break
        if i / fps >= want / POSES: out.append(f); want += 1
        if len(out) == seconds * POSES: break
    lit, best, run = out[0][:, :, 2].mean(1) > 25, (0, 0), 0            # keep the tallest lit block: no black bars
    for y, on in enumerate([*lit, False]):
        if on: run += 1; continue
        best = max(best, (run, y)); run = 0
    return [f[best[1] - best[0] + 5:best[1] - 5] for f in out]


def clip_scene(frames, label):
    def fn(S, t, T):
        f = frames[min(len(frames) - 1, int(t * POSES))]; h, w = f.shape[:2]; k = min(1500 / w, 780 / h)
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((int(w * k), int(h * k)), Image.LANCZOS).convert("RGBA")
        S.put(paper(im.width + 50, im.height + 50, WHITE, "print"), (W / 2, 570), key="p", wob=.4); S.put(im, (W / 2, 570), key="p", wob=.4, lift=.1)
        title(S, 0, label, t + 1)
    return fn


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stills", action="store_true")
    for c in ("lenny", "annoyed"): ap.add_argument("--" + c, nargs=2, metavar=("CLIP", "START"))
    a = ap.parse_args(); scenes = []
    for s in SCENES:
        scenes.append(s); c = getattr(a, s[0], None)
        if c:
            fr = clip_frames(c[0], float(c[1])); scenes.append((s[0] + "_clip", len(fr) / POSES, clip_scene(fr, "The real Arthur")))
    if a.stills:
        sheet = Image.new("RGB", (1920, 360 * math.ceil(len(scenes) * 2 / 3))); k = 0
        for name, T, fn in scenes:
            for t in (T * .5, T - .3):
                S = Stage(k); fn(S, t, T); sheet.paste(S.im.convert("RGB").resize((640, 360)), (640 * (k % 3), 360 * (k // 3))); k += 1
        sheet.save(HERE / "stills" / "system_check.png"); return
    out = HERE / "system_movie.mp4"; tick = 0
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(POSES), "-i", "-", "-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for name, T, fn in scenes:
        for i in range(int(T * POSES)):
            S = Stage(tick); fn(S, i / POSES, T); ff.stdin.write(S.im.convert("RGB").tobytes()); tick += 1
    ff.stdin.close(); ff.wait(); print(out.name, tick / POSES, "s")


if __name__ == "__main__":
    main()
