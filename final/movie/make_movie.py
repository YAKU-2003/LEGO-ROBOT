"""
make_movie.py - paper cut-out, stop-motion style explainer: how the transformer turns one
sentence into a robot plan. Silent on purpose: the voice-over goes on top (see voiceover.md).

  python movie/real_transformer.py      first: saves the model's real numbers to real_data.json
  python movie/make_movie.py            -> transformer_explainer.mp4 (1920x1080, new pose 8x a second)
  python movie/make_movie.py --stills   -> only one still per scene, in stills/
"""
import argparse, functools, json, math, random, subprocess
from pathlib import Path
import imageio_ffmpeg, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent
D = json.load(open(HERE / "real_data.json", encoding="utf-8"))
W, H, POSES, FPS = 1920, 1080, 8, 24            # 8 poses a second = the stop-motion look
INK, CREAM, RED, TEAL, GOLD, BLUE, GREY = ((43, 38, 34), (250, 244, 228), (206, 64, 48), (62, 150, 140),
                                           (240, 186, 74), (84, 124, 186), (190, 184, 172))
WHITE, PINK = (255, 253, 247), (238, 168, 150)
MOM = {m["writes"].strip(): m for m in D["moments"]}
TOK = [p for _, p in D["cmd_tokens"]]
show = lambda s: s.replace(" ", "·")


@functools.lru_cache(None)
def font(size, kind="hand"):
    return ImageFont.truetype({"hand": "segoeprb.ttf", "thin": "segoepr.ttf", "mono": "consolab.ttf"}[kind], size)


# ------------------------------------------------------------------ paper
_rng = np.random.default_rng(3)
_tex = np.asarray(Image.fromarray((_rng.normal(0, 1, (600, 900)) * 18 + 128).clip(0, 255).astype(np.uint8))
                  .filter(ImageFilter.GaussianBlur(1.1)).resize((W, H), Image.BICUBIC), np.float32) - 128


def make_desk():
    a = np.full((H, W, 3), (36, 72, 72), np.float32)
    im = Image.fromarray(a.astype(np.uint8)); d = ImageDraw.Draw(im)
    for x in range(0, W, 60): d.line((x, 0, x, H), fill=(52, 94, 92) if x % 300 else (74, 120, 116), width=2)
    for y in range(0, H, 60): d.line((0, y, W, y), fill=(52, 94, 92) if y % 300 else (74, 120, 116), width=2)
    yy, xx = np.mgrid[0:H, 0:W]
    v = 1.08 - 0.38 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 2
    return Image.fromarray(((np.asarray(im, np.float32) + _tex[..., None] * .5) * v[..., None]).clip(0, 255).astype(np.uint8)).convert("RGBA")


DESK = make_desk()


def paper(w, h, col, seed=0):
    """A hand-cut piece of paper: slightly uneven edge + paper grain."""
    r = random.Random(f"{w}{h}{col}{seed}"); m = Image.new("L", (w + 8, h + 8), 0); j = lambda: r.uniform(-2.5, 2.5)
    pts = [(4 + w * i / 5, 4 + j()) for i in range(5)] + [(4 + w + j(), 4 + h * i / 3) for i in range(3)]
    pts += [(4 + w - w * i / 5, 4 + h + j()) for i in range(5)] + [(4 + j(), 4 + h - h * i / 3) for i in range(3)]
    ImageDraw.Draw(m).polygon(pts, fill=255); m = m.filter(ImageFilter.GaussianBlur(.7))
    ox, oy = r.randrange(0, max(1, W - w - 8)), r.randrange(0, max(1, H - h - 8))
    t = _tex[oy:oy + h + 8, ox:ox + w + 8]
    im = Image.fromarray((np.array(col, np.float32) + t[..., None] * .55).clip(0, 255).astype(np.uint8)).convert("RGBA")
    im.putalpha(m); return im


@functools.lru_cache(None)
def card(s, size=40, bg=CREAM, fg=INK, kind="hand", w=None, h=None, pad=24, align="center"):
    f = font(size, kind); tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    b = tmp.multiline_textbbox((0, 0), s, font=f, spacing=10, align=align)
    w = w or int(b[2] - b[0] + 2 * pad)
    h = h or int(sum(f.getmetrics()) * (s.count("\n") + 1) * .92 + 10 * s.count("\n") + pad * .7)
    im = paper(w, h, bg, s)
    ImageDraw.Draw(im).multiline_text((w // 2 + 4, h // 2 + 4), s, font=f, fill=fg, anchor="mm", spacing=10, align=align)
    return im


@functools.lru_cache(None)
def strip(tok, n=24, cw=20, ch=40, vertical=True):
    """Embedding numbers as coloured squares (red = positive, blue = negative). Real values."""
    v = np.array(D["emb"][tok][:n]); v = v / (np.abs(v).max() + 1e-9)
    im = paper(ch + 16 if vertical else n * cw + 16, n * cw + 16 if vertical else ch + 16, WHITE, tok); d = ImageDraw.Draw(im)
    for i, x in enumerate(v):
        c = tuple(int(255 + (t - 255) * min(1, abs(x) ** .7)) for t in (RED if x > 0 else BLUE))
        a = 12 + i * cw
        d.rectangle((12, a, 12 + ch - 2, a + cw - 3) if vertical else (a, 12, a + cw - 3, 12 + ch - 2), fill=c)
    return im


_shadow = {}


class Stage:
    def __init__(self, tick): self.im, self.k = DESK.copy(), tick

    def put(self, im, xy, rot=0., scale=1., key=None, wob=1., lift=1.):
        """Place a piece of paper. Every pose it sits a hair differently, as if a hand nudged it."""
        r = random.Random(f"{key or id(im)}{self.k // 2}")
        rot = round(rot + wob * r.uniform(-.55, .55), 1)
        x, y = xy[0] + wob * r.uniform(-1.6, 1.6), xy[1] + wob * r.uniform(-1.6, 1.6)
        if scale != 1: im = im.resize((max(2, int(im.width * scale)), max(2, int(im.height * scale))), Image.BICUBIC)
        if rot: im = im.rotate(rot, Image.BICUBIC, expand=True)
        a = Image.new("L", (im.width + 40, im.height + 40), 0); a.paste(im.getchannel("A"), (20, 20))
        a = a.filter(ImageFilter.GaussianBlur(5 + 3 * lift)).point(lambda v: int(v * .5))
        sh = Image.new("RGBA", a.size, (8, 16, 16, 255)); sh.putalpha(a)
        x0, y0 = int(x - im.width / 2), int(y - im.height / 2)
        self._paste(sh, x0 - 20 + int(5 * lift), y0 - 20 + int(8 * lift)); self._paste(im, x0, y0)

    def _paste(self, im, x, y):
        l, t = max(0, -x), max(0, -y); r, b = min(im.width, W - x), min(im.height, H - y)
        if r > l and b > t:
            self.im.alpha_composite(im.crop((l, t, r, b)), (x + l, y + t))

    def yarn(self, p, q, col=RED, w=8, sag=60, upto=1., key=""):
        r = random.Random(f"{key}{self.k // 2}"); sag += r.uniform(-4, 4)
        n = 30; pts = [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n + math.sin(math.pi * i / n) * sag) for i in range(int(n * upto) + 1)]
        if len(pts) < 2: return
        d = ImageDraw.Draw(self.im)
        d.line([(x + 4, y + 7) for x, y in pts], fill=(22, 46, 46), width=int(w) + 2, joint="curve")
        d.line(pts, fill=col, width=max(2, int(w)), joint="curve")

    def arrow(self, p, q, col=CREAM, w=12):
        a = math.atan2(q[1] - p[1], q[0] - p[0]); d = ImageDraw.Draw(self.im)
        for off, c in ((6, (22, 46, 46)), (0, col)):
            P, Q = (p[0] + off / 2, p[1] + off), (q[0] + off / 2, q[1] + off)
            d.line((P, (Q[0] - 20 * math.cos(a), Q[1] - 20 * math.sin(a))), fill=c, width=w)
            d.polygon([Q] + [(Q[0] - 38 * math.cos(a + s), Q[1] - 38 * math.sin(a + s)) for s in (.5, -.5)], fill=c)


ease = lambda x: (lambda x: x * x * (3 - 2 * x))(min(1., max(0., x)))
prog = lambda t, a, dur=.8: ease((t - a) / dur)


def come(S, im, xy, t, t0, frm=(0, -900), dur=.8, key=None, **k):
    """Slide a piece in from off-screen at time t0."""
    if t < t0: return False
    p = prog(t, t0, dur)
    S.put(im, (xy[0] + frm[0] * (1 - p), xy[1] + frm[1] * (1 - p)), key=key, lift=1 + 2 * (1 - p), **k); return True


def pop(S, im, xy, t, t0, key=None, **k):
    """Dropped on the desk: starts a bit big, lands."""
    if t < t0: return False
    p = min(1, (t - t0) / .375); S.put(im, xy, scale=1.22 - .22 * p, key=key, lift=1 + 2 * (1 - p), **k); return True


def title(S, n, s, t):
    come(S, card(s, 50, GOLD), (W / 2, 88), t, 0, (0, -220), .6, key="title")


def tokrow(y, size=38, pad=12, gap=8):
    ims = [card(show(p), size, CREAM, INK, "mono", pad=pad, h=size + 34) for p in TOK]
    x = (W - sum(i.width for i in ims) - gap * (len(ims) - 1)) / 2; out = []
    for i in ims: out.append((i, (x + i.width / 2, y))); x += i.width + gap
    return out


def bars(S, items, xy, t, t0, full, key, size=38, step=.35, hot=0, width=620):
    """items: (label, probability). Bar length is proportional to probability / full."""
    for i, (lab, p) in enumerate(items):
        y = xy[1] + i * (size + 48)
        if pop(S, card(show(lab), size, WHITE if i != hot else GOLD, INK, "mono", w=270), (xy[0], y), t, t0 + i * step, f"{key}{i}"):
            g = prog(t, t0 + i * step + .3, .7); L = int(width * p / full * g)
            if L > 6: S.put(paper(L, size + 12, RED if i == hot else TEAL, i), (xy[0] + 165 + L / 2, y), key=f"{key}b{i}", wob=.4)
            if g > .95:
                s = f"{math.floor(p * 1000) / 10}%" if p > .99 else f"{p * 100:.0f}%" if p >= .01 else ("0%" if p == 0 else f"{p * 100:.2f}%")
                S.put(card(s, size - 4, CREAM, INK, "mono", pad=12), (xy[0] + 165 + L + 75, y), key=f"{key}p{i}", wob=.5)


# ------------------------------------------------------------------ robot pieces
@functools.lru_cache(None)
def matrix(lit):
    """The UNO Q's 8 x 13 LED matrix."""
    glyph = ["1.1.....", "1.1..1..", "1.1.....", "111..1..", "1.1..1..", "1.1..1..", "1.1..1.."]
    im = paper(13 * 34 + 60, 8 * 34 + 60, (34, 46, 66), "m"); d = ImageDraw.Draw(im)
    for r in range(8):
        for c in range(13):
            on = lit and r < 7 and 3 <= c < 11 and glyph[r][c - 3] == "1"
            x, y = 34 + c * 34, 34 + r * 34
            d.ellipse((x, y, x + 24, y + 24), fill=(255, 96, 70) if on else (62, 74, 96))
    return im


@functools.lru_cache(None)
def ball(look=0):
    im = Image.new("RGBA", (300, 300), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((6, 6, 294, 294), fill=RED + (255,)); d.ellipse((30, 24, 270, 264), fill=(222, 86, 66, 255))
    for x in (105, 195):
        d.ellipse((x - 24, 110, x + 24, 170), fill=WHITE + (255,)); d.ellipse((x - 11 + look, 128, x + 11 + look, 156), fill=INK + (255,))
    d.arc((105, 165, 195, 225), 20, 160, fill=INK, width=8)
    return im


# ------------------------------------------------------------------ scenes
def s_title(S, t, T):
    come(S, card("How a transformer\nruns my robot", 96, CREAM, pad=60), (W / 2, 400), t, .2)
    come(S, card("Qwen2.5-1.5B, the model inside my ME193 final project", 40, GOLD), (W / 2, 660), t, 1.3, (0, 600))
    p = prog(t, 2, 3); S.put(ball(6), (-200 + 620 * p, 860), rot=-620 * p, key="b", wob=.5) if t > 2 else None
    come(S, card("Yash Kulkarni", 36, CREAM), (1430, 860), t, 2.6, (800, 0))


def s_idea(S, t, T):
    title(S, 2, "One sentence in, a plan out", t)
    come(S, card(D["command"].replace(" LED", "\nLED").replace(" and ", "\nand ").replace(' "I am', '\n"I am'), 44, CREAM, pad=34), (330, 540), t, .8, (-1100, 0), key="c")
    if t > 4.5: S.arrow((560, 540), (685, 540))
    come(S, card("transformer", 64, RED, WHITE, w=520, h=300), (W / 2 + 10, 540), t, 2.6, (0, 900), key="box")
    if t > 6.5: S.arrow((W / 2 + 290, 540), (1330, 540))
    come(S, card("1. led_text  \"Hi\"", 40, WHITE, INK, "mono"), (1590, 450), t, 7, (700, 0))
    come(S, card("2. mqtt_send  fred\n   \"I am done\"", 40, WHITE, INK, "mono"), (1590, 630), t, 7.8, (700, 0))
    come(S, card("Its only skill: guess the next piece of text", 46, GOLD), (W / 2, 910), t, 9.4, (0, 400))


def s_guess(S, t, T):
    title(S, 3, "Guess the next word", t)
    for i, w in enumerate("The robot rolled across the".split()):
        pop(S, card(w, 56, CREAM), (290 + [0, 215, 470, 745, 985][i], 270), t, .8 + i * .3, f"w{i}")
    if t > 2.6: S.put(card("?", 60, RED, WHITE, w=230), (1490, 270), key="q", rot=4 * math.sin(t * 3)) if t < 9.5 else S.put(card("field", 56, GOLD, w=230), (1490, 270), key="q2")
    bars(S, D["demo_next"][:5], (560, 440), t, 3.6, .12, "n", 42, .6)
    come(S, card("real odds from my model", 34, CREAM), (1560, 900), t, 8, (500, 0), rot=-3)


def s_tokens(S, t, T):
    title(S, 4, "Step 1: cut the sentence into tokens", t)
    cut = 3.2; row = tokrow(430)
    if t < cut: come(S, card(D["command"], 46, CREAM, INK, "mono", pad=40), (W / 2, 430), t, .7, (-1900, 0), key="full")
    else:
        g = prog(t, cut, .9); cx = W / 2
        for i, (im, (x, y)) in enumerate(row):
            S.put(im, (cx + (x - cx) * (.9 + .1 * g), y + (i % 2) * 8 * (1 - g)), key=f"t{i}", rot=(i % 3 - 1) * 1.2 * g)
        for i, (im, (x, y)) in enumerate(row):
            pop(S, card(str(D["cmd_tokens"][i][0]), 25, WHITE if i % 2 else GOLD, INK, "mono", pad=9), (x, 570 + 74 * (i % 2)), t, 5.5 + i * .16, f"id{i}")
    come(S, card(f"{len(TOK)} tokens     ·  = a space", 40, CREAM), (W / 2, 800), t, 9, (0, 400))
    come(S, card(f"with my instructions and examples: {D['prompt_tokens']:,} tokens", 40, GOLD), (W / 2, 920), t, 11, (0, 300))


def s_embed(S, t, T):
    title(S, 5, "Step 2: every token becomes a list of numbers", t)
    pick = [0, 2, 6, 7, 9, 10, 14]
    for n, i in enumerate(pick):
        x = 300 + n * 220; twist = 0 if t < 10 else (n - 3) * 5 * prog(t, 10, 1.5)
        pop(S, card(show(TOK[i]), 40, CREAM, INK, "mono"), (x, 230), t, .7 + n * .2, f"e{n}")
        come(S, strip(TOK[i], 24, 20, 56), (x, 560), t, 2.6 + n * .35, (0, 900), key=f"s{n}", rot=twist)
    come(S, card(f"{D['dim']:,} numbers each (first 24 shown)", 40, GOLD), (W / 2 - 400, 930), t, 6.5, (0, 300))
    come(S, card("position = a small rotation", 40, RED, WHITE), (W / 2 + 480, 930), t, 10.2, (0, 300))


def s_qkv(S, t, T):
    title(S, 6, "Step 3: attention, or who should I listen to?", t)
    come(S, card("I'm writing the\ntopic name.", 44, RED, WHITE), (330, 420), t, .8, (-700, 0))
    come(S, card("QUERY\nwho is the\nmessage for?", 42, GOLD), (330, 720), t, 3, (-700, 0))
    for i, (w, k) in enumerate(((" matrix", "I'm a thing"), (" tell", "I'm an action"), (" fred", "I'm a name"))):
        y = 340 + i * 220; hot = i == 2 and t > 11
        pop(S, card(show(w), 46, CREAM, INK, "mono", w=230), (960, y), t, 5 + i * .5, f"k{i}")
        come(S, card(k, 38, TEAL, WHITE, w=330), (1270, y), t, 6.5 + i * .5, (900, 0), key=f"kk{i}")
        if t > 10: S.yarn((500, 720), (840, y), RED if i == 2 else GREY, 16 if i == 2 else 3, 20, prog(t, 10, .9), f"y{i}")
        if hot: come(S, card("VALUE", 42, GOLD), (1600, y), t, 12, (500, 0), key="v")
    come(S, card("KEYS", 36, TEAL, WHITE), (1270, 215), t, 6.5, (0, -300))
    come(S, card("good match = copy more of that value", 40, CREAM), (1130, 960), t, 14, (0, 300))


def attn_view(S, t, m, t0, y=420):
    w, l, h, look = m["best_heads"][0]; a = m["att"][l - 1][h - 1]; row = tokrow(y)
    out = (W / 2, 800)
    for i, (im, (x, yy)) in enumerate(row):
        if t > t0 and a[i] > .01: S.yarn(out, (x, yy + 34), RED if a[i] > .3 else PINK, 2 + 22 * a[i], 30, prog(t, t0, 1), f"a{i}")
    for i, (im, (x, yy)) in enumerate(row): S.put(im, (x, yy), key=f"t{i}")
    k = max(range(len(a)), key=lambda i: a[i])
    if t > t0 + 1: pop(S, card(f"{a[k] * 100:.0f}%", 48, GOLD), (row[k][1][0], y - 95), t, t0 + 1, "pc")
    return l, h


def s_attn(S, t, T):
    title(S, 7, "Real attention from my model", t)
    first = t < 10.5; m = MOM["fred"] if first else MOM["Hi"]
    l, h = attn_view(S, t, m, 2 if first else 12)
    S.put(card('"topic": "___' if first else '"text": "___', 46, WHITE, INK, "mono", w=560), (W / 2, 830), key="o") if t < (6 if first else 15) else \
        pop(S, card('"topic": "fred' if first else '"text": "Hi', 46, WHITE, INK, "mono", w=560), (W / 2, 830), t, 6 if first else 15, "o")
    S.put(card(f"layer {l}, head {h}", 38, TEAL, WHITE), (W / 2 - 560, 830), key="lh" + str(first))
    come(S, card("12 heads look\nin every layer", 38, CREAM), (W / 2 + 570, 830), t, 16.5, (700, 0))


def s_ffn(S, t, T):
    title(S, 8, "Step 4: think it over", t)
    come(S, strip(" fred", 24, 20, 56), (260, 540), t, .7, (-500, 0))
    g = prog(t, 3, 1)
    if t > 2: S.arrow((330, 540), (470, 540))
    if t > 2.6:
        r = random.Random(5 + int(t * 4) // 3)
        for i in range(8):
            for j in range(13):
                on = r.random() < .3
                S.put(card("", 20, GOLD if on else (120, 138, 132), w=38, h=38), (560 + j * 50 * g, 365 + i * 50), key=f"n{i}{j}", wob=.5, lift=.4)
    if t > 5.5: S.arrow((1225, 540), (1365, 540))
    come(S, strip(" done", 24, 20, 56), (1440, 540), t, 6, (0, 900))
    come(S, card("1,536", 38, CREAM, INK, "mono"), (260, 860), t, 1.4, (0, 300)); come(S, card("8,960 wide", 38, CREAM, INK, "mono"), (860, 860), t, 3.6, (0, 300))
    come(S, card("1,536", 38, CREAM, INK, "mono"), (1440, 860), t, 6.4, (0, 300))
    if t > 8:
        S.yarn((260, 270), (1440, 270), TEAL, 12, -70, prog(t, 8, 1.2), "res")
    come(S, card("+ add it to what we had", 38, TEAL, WHITE), (850, 215), t, 9.4, (0, -300))


LENS = MOM["Hi"]["lens"]


def s_layers(S, t, T):
    title(S, 9, "Step 5: repeat 28 times", t)
    n = D["layers"]; cur = int(min(n, max(0, (t - 4) / 11 * n)))
    for i in range(1, n + 1):
        if t < .8 + i * .1: continue
        c = GOLD if i == cur else (TEAL if i < cur else CREAM)
        S.put(card(str(i), 18, c, WHITE if c == TEAL else INK, w=430 if i != cur else 490, h=28), (430, 985 - i * 29), key=f"L{i}", wob=.6, lift=.5)
    if t > 4:
        g = LENS[cur][0].strip(); readable = g.isascii() and g.isalpha() and len(g) < 12
        S.put(card(f"best guess after layer {cur}", 40, CREAM), (1300, 290), key="bg")
        hit = g == "Hi"
        S.put(card(g if readable else "~ nonsense ~", 110 if readable else 64, RED if hit else (WHITE if readable else GREY), WHITE if hit else INK, "mono", w=720, h=230), (1300, 480), key=f"g{g}")
    come(S, card('layers 17 to 22 want "hello"', 42, GOLD), (1300, 720), t, 10.9, (800, 0))
    come(S, card('layer 23: switches to my word, "Hi"', 42, RED, WHITE), (1300, 840), t, 13.3, (800, 0))


def s_pick(S, t, T):
    title(S, 10, "Step 6: score every possible token", t)
    top = MOM["Hi"]["top"][:4]
    bars(S, top, (430, 300), t, 1, 1.0, "p", 44, .5, width=900)
    come(S, card(f"{D['vocab']:,} scores, squeezed to add up to 100%", 42, CREAM), (W / 2, 730), t, 5, (0, 500))
    come(S, card("a grammar blocks anything that isn't a valid robot plan", 42, TEAL, WHITE), (W / 2, 880), t, 8.5, (0, 400))


RAW = [a for a in D["answer"] if a]


def s_loop(S, t, T):
    title(S, 11, "Step 7: add it, and go around again", t)
    n = int(max(0, min(len(RAW), (t - 1) / 9.5 * len(RAW))))
    lines, cur = [], ""
    for a in RAW[:n]:
        if len(cur + a) > 46: lines.append(cur); cur = ""
        cur += a
    lines.append(cur)
    S.put(paper(1330, 320, WHITE, "page"), (760, 420), key="page", wob=.5)
    d = ImageDraw.Draw(S.im)
    for i, l in enumerate(lines): d.text((130, 300 + i * 74), l, font=font(46, "mono"), fill=INK)
    S.put(card(str(n), 120, RED, WHITE, "mono", w=290, h=230), (1650, 400), key="cnt"); S.put(card("tokens written", 34, CREAM), (1650, 560), key="tw")
    a = t * 2.2
    if t < 11: S.put(card("guess", 34, GOLD), (1650 + 90 * math.cos(a), 730 + 50 * math.sin(a)), key="g")
    come(S, card("KV cache: old tokens are remembered, not re-read", 42, TEAL, WHITE), (W / 2, 880), t, 11, (0, 400))


def s_robot(S, t, T):
    title(S, 12, "The plan runs", t)
    come(S, card('led_text "Hi"', 44, WHITE, INK, "mono"), (520, 260), t, .7, (-900, 0))
    come(S, matrix(t > 4), (520, 560), t, 1.6, (0, 900), key="mx")
    come(S, card("UNO Q LED matrix", 34, CREAM), (520, 790), t, 2, (0, 400))
    come(S, card('mqtt_send fred', 44, WHITE, INK, "mono"), (1400, 260), t, 5, (900, 0))
    come(S, card("fred", 46, GOLD, w=260, h=150), (1620, 590), t, 5.6, (600, 0))
    if t > 6.6:
        p = prog(t, 6.6, 1.6); S.put(card('"I am done"', 42, CREAM), (1060 + 330 * p, 590 - 120 * math.sin(math.pi * p)), key="msg", rot=8 * math.sin(math.pi * p))
    come(S, card("plain code does the moving. The transformer only writes.", 42, RED, WHITE), (W / 2, 930), t, 9.5, (0, 300))


def s_end(S, t, T):
    come(S, card("Read, look back, think, guess.\nRepeat.", 76, CREAM, pad=50), (W / 2, 330), t, .2)
    come(S, card("1.5B model on my laptop", 42, GOLD), (610, 620), t, 2, (-900, 0)); come(S, card("0.5B model on the UNO Q", 42, TEAL, WHITE), (1310, 620), t, 2.8, (900, 0))
    come(S, card("The tokens, attention weights and odds shown here are real,\nread out of the model running my robot.", 36, CREAM), (W / 2, 850), t, 4.4, (0, 400))


SCENES = [("Title", 7, s_title), ("The idea", 14, s_idea), ("Guess the next word", 14, s_guess), ("Tokens", 16, s_tokens),
          ("Embeddings", 17, s_embed), ("Attention: query, key, value", 19, s_qkv), ("Real attention", 21, s_attn),
          ("Feed-forward", 14, s_ffn), ("28 layers", 19, s_layers), ("Score and pick", 14, s_pick), ("Loop", 16, s_loop),
          ("The plan runs", 14, s_robot), ("End", 10, s_end)]


def frame(fn, i, T, tick):
    S = Stage(tick); fn(S, i / POSES, T); return S.im.convert("RGB")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stills", action="store_true"); a = ap.parse_args()
    (HERE / "stills").mkdir(exist_ok=True); start, line, tick = 0, [], 0
    if not a.stills:
        ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{W}x{H}", "-r", str(POSES), "-i", "-", "-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               "-crf", "23", "-movflags", "+faststart", str(HERE / "transformer_explainer.mp4")], stdin=subprocess.PIPE)
    for n, (name, T, fn) in enumerate(SCENES, 1):
        line.append({"scene": n, "name": name, "start_s": start, "length_s": T}); start += T
        still = T * POSES - 4
        for i in ([still] if a.stills else range(T * POSES)):
            im = frame(fn, i, T, tick); tick += 1
            if i == still: im.resize((1280, 720)).save(HERE / "stills" / f"{n:02d}.png")
            if not a.stills: ff.stdin.write(im.tobytes())
        print(n, name, flush=True)
    if not a.stills: ff.stdin.close(); ff.wait()
    json.dump(line, open(HERE / "scenes.json", "w"), indent=1); print("total", start, "s")


if __name__ == "__main__":
    main()
