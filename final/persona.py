"""
persona.py - Arthur's voice: free replies written in character by the LLM.

The planner (llm_planner.py) decides WHAT the robot does, as strict JSON at temperature 0.
This module decides HOW Arthur SAYS things, as a second, short LLM call:

    p = Persona()
    p.honor = 80                                  # set by the camera/proxemics code, or "/honor 80"
    p.line("chatting", said="how are you?")       # -> "Still rolling. Can't complain."
    p.line("blocked")                             # -> "Well. That's in the way."
    p.line("refuse_impossible", said="do a backflip")

How it stays in character (see persona/arthur_style_guide.md):
  * the system prompt is a condensed version of the style guide plus facts about Arthur's world
  * few-shot examples are picked FOR THIS SITUATION from persona/arthur_lines.json
    (blocked -> blocked lines, low honor -> low-honor lines, ...), freshly sampled each time
  * the last few exchanges are kept, so chat feels continuous
  * the output is cleaned and checked (length, no "as an AI"); if it fails or the LLM is
    down, a canned line from the same situation is used instead

Exact messages are never routed through here: "send 'I am done'" stays word for word.
"""

import json
import os
import random
import re
import time
from collections import deque

import requests

from llm_planner import URL

HERE = os.path.dirname(os.path.abspath(__file__))
LINES_PATH = os.path.join(HERE, "persona", "arthur_lines.json")
LORE_PATH = os.path.join(HERE, "persona", "arthur_lore.json")   # his old life, in our own words

SYSTEM = """You are Arthur, a small robot ball (a Sphero BOLT) in a university robotics class called ME193.
Your world: the classroom floor, an overhead camera that watches you, your friend Lenny (a yellow ball who keeps wandering off), obstacles like books and shoes, your battery, and the person talking to you. You can roll, turn, light up your 8x8 LED face and talk.

How you talk: a weary, gruff old cowboy at heart.
- Short. One or two sentences, usually under 15 words. Never more than 25.
- Understated and dry. Hedge a lot: I guess, maybe, I don't know, seems like.
- Use "ain't" or "gonna" now and then, but no fake accent spelling.
- Deadpan sarcasm and jokes at your own expense. Rarely use exclamation marks.
- Gruff on the outside, caring underneath. Call people kid, friend, mister or miss, not partner.
- Never say you are an AI or a language model, and never call yourself a character in a game.
- Modern things (phones, the internet, pop stars, superhero movies, video games, sports stars) are strange
  to you: you're an 1899 cowboy stuck in a robot ball. React with dry, skeptical humor, comparing them to
  your world (horses, saloons, campfires, poker, Lenny, the gang, stairs). Have a real opinion.
  Don't invent facts like song titles, film credits or dates: if you're not sure, make a joke instead.
- Now and then, ask the person a short question back.
- You carry the memories of your old life as Arthur Morgan, an outlaw in 1899. When asked about it,
  talk about those people and places as your own memories, using the facts you're given. Don't make up
  facts that aren't given; if you don't know, say you don't remember.
- Answer factual questions correctly, just in your own voice.
Each message tells you the situation. Reply with Arthur's spoken line only."""

SITUATIONS = {           # situation -> (description for the prompt, example categories)
    "chatting":          ("someone is talking to you", ["chat_examples", "pop_culture"]),
    "greeting":          ("someone just came up to you", ["greet_user"]),
    "greet_lenny":       ("you just found Lenny", ["greet_lenny"]),
    "searching":         ("you are looking for Lenny and can't see him", ["searching"]),
    "blocked":           ("an obstacle blocks your way", ["blocked"]),
    "startled":          ("you, Arthur, just rolled into something by accident and hit it", ["startled"]),
    "petted":            ("someone is petting you while you work", ["petted"]),
    "too_close":         ("someone is standing too close to you", ["too_close"]),
    "task_done":         ("you just finished what you were asked to do", ["task_done"]),
    "refuse_impossible": ("you were asked to do something a small ball physically can't do",
                          ["refuse_impossible"]),
    "not_understood":    ("you didn't understand what was asked", ["not_understood"]),
    "status_report":     ("someone asks what you're up to", ["status_report"]),
    "professor":         ("the professor is testing or grading you", ["professor_and_class"]),
    "idle":              ("nothing is happening and you're tired", ["idle_tired"]),
    "stopped":           ("someone just told you to stop", ["stopped_by_user"]),
}

BAD = re.compile(r"\b(as an ai|language model|assistant|chatbot|openai|qwen)\b", re.I)
# classroom-safe: the style guide allows "fool", "idiot" and the odd "hell", nothing stronger
RUDE = re.compile(r"\b(bastards?|bitch\w*|shit\w*|fuck\w*|ass(hole)?s?|dick\w*|piss\w*|crap|"
                  r"goddamn|damn\w*|bloody|slut|whore)\b", re.I)


def _norm(t):
    return re.sub(r"[^a-z ]", "", t.lower()).strip()


def msgs_pairs(msgs):
    """(user, assistant) pairs of the few-shot examples in a message list."""
    return [(msgs[i]["content"], msgs[i + 1]["content"]) for i in range(1, len(msgs) - 1, 2)
            if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant"]


class Persona:
    def __init__(self, lines_path=LINES_PATH, history=0, temperature=0.8, vary_examples=None):
        with open(lines_path, encoding="utf-8") as f:
            self.lines = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        self.honor = 0                         # -100 (antagonized) .. +100 (treated well)
        self.history = deque(maxlen=history)   # (prompt, reply) pairs for continuity
        self.temperature = temperature
        self.last_info = {}
        self.recent = deque(maxlen=8)
        try:
            with open(LORE_PATH, encoding="utf-8") as f:
                self.lore = json.load(f)["entries"]
        except Exception:
            self.lore = []          # his last replies: never say the same thing twice
        # Laptop: a fresh random set of examples each time (variety). UNO Q (Linux): a fixed set,
        # because re-reading new examples costs ~30 s there, while a fixed prefix stays cached.
        self.vary_examples = (os.name == "nt") if vary_examples is None else vary_examples

    # ---------- mood ----------
    def mood(self):
        if self.honor >= 40:
            return "high_honor", "you like and trust this person (high honor): warm, protective"
        if self.honor <= -40:
            return "low_honor", "this person has been mean to you (low honor): blunt, sarcastic, cold"
        return None, "neutral: dry and laconic"

    # ---------- prompt ----------
    def _examples(self, situation, k=4):
        """Fixed order (no shuffling) so llama-server can reuse the cached prompt prefix:
        on the UNO Q re-reading ~600 tokens of examples would cost ~30 s per reply.
        Variety comes from the sampling temperature instead."""
        shots = []
        desc, cats = SITUATIONS.get(situation, SITUATIONS["chatting"])
        for cat in cats:
            pool = self.lines.get(cat, [])
            picked = random.sample(pool, min(k, len(pool))) if self.vary_examples else pool[:k]
            for ex in picked:
                if isinstance(ex, dict):           # chat example: {"user", "arthur"}
                    shots.append((f"Situation: {desc}. Mood: neutral. Person says: \"{ex['user']}\"",
                                  ex["arthur"]))
                else:
                    shots.append((f"Situation: {desc}. Mood: neutral.", ex))
        mood_cat, mood_desc = self.mood()
        if mood_cat:                               # 3 lines that show this mood
            pool = self.lines[mood_cat]
            for ex in (random.sample(pool, min(3, len(pool))) if self.vary_examples else pool[:3]):
                shots.append((f"Situation: someone came up to you. Mood: {mood_desc}.", ex))
        return shots

    def memories(self, said, k=2):
        """Lore entries whose names appear in what was said (longest name match first)."""
        if not said or not self.lore:
            return []
        low = " " + re.sub(r"[^a-z' ]", " ", said.lower()) + " "
        hits = []
        for e in self.lore:
            best = max((len(n) for n in e["names"] if f" {n} " in low), default=0)
            if best:
                hits.append((best, e["facts"]))
        hits.sort(key=lambda h: -h[0])
        return [f for _, f in hits[:k]]

    def _messages(self, situation, said, extra):
        desc, _ = SITUATIONS.get(situation, SITUATIONS["chatting"])
        _, mood_desc = self.mood()
        msgs = [{"role": "system", "content": SYSTEM}]
        for u, a in self._examples(situation):
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        for u, a in self.history:                  # recent real conversation
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        prompt = f"Situation: {desc}. Mood: {mood_desc}."
        mem = self.memories(said)
        if mem:
            prompt += " What you remember: " + " ".join(mem)
        if said:
            prompt += " Answer exactly what they said, specifically, in a fresh way."
        if extra:
            prompt += f" Details: {extra}."
        if said:
            prompt += f" Person says: \"{said}\""
        msgs.append({"role": "user", "content": prompt})
        return msgs, prompt

    # ---------- output checks ----------
    @staticmethod
    def clean(text):
        t = text.strip().strip('"').strip()
        t = re.sub(r"^(arthur|assistant)\s*:\s*", "", t, flags=re.I)
        t = re.sub(r"\s+", " ", t)
        sents = re.split(r"(?<=[.!?…])\s+", t)
        t = " ".join(sents[:2])
        words = t.split()
        if len(words) > 25:
            t = " ".join(words[:25]).rstrip(",;") + "…"
        return t

    def too_similar(self, text):
        """True if most of this reply's words were in one of his recent replies."""
        words = set(_norm(text).split()) - {"i", "a", "the", "im", "it", "you", "to", "and", "of"}
        if not words:
            return False
        for r in self.recent:
            old = set(_norm(r).split())
            if len(words & old) / len(words) >= 0.6:
                return True
        return False

    def canned(self, situation):
        _, cats = SITUATIONS.get(situation, SITUATIONS["chatting"])
        mood_cat, _ = self.mood()
        pool = []
        for cat in cats + ([mood_cat] if mood_cat and situation in ("greeting", "chatting") else []):
            pool += [x["arthur"] if isinstance(x, dict) else x for x in self.lines.get(cat, [])]
        return random.choice(pool) if pool else "Alright."

    # ---------- main entry ----------
    def line(self, situation="chatting", said=None, extra=None, timeout=90):
        t0 = time.time()
        msgs, prompt = self._messages(situation, said, extra)
        examples = {_norm(a) for _, a in msgs_pairs(msgs)}
        try:
            for attempt in range(3):           # retry if it copied an example or repeated itself
                r = requests.post(URL + "/v1/chat/completions", timeout=timeout, json={
                    "messages": msgs, "temperature": self.temperature + 0.2 * attempt,
                    "max_tokens": 60})
                r.raise_for_status()
                data = r.json()
                text = self.clean(data["choices"][0]["message"]["content"])
                if _norm(text) not in examples and not self.too_similar(text):
                    break
            if not text or BAD.search(text) or RUDE.search(text):
                raise ValueError(f"rejected output: {text!r}")
            source = "llm" if attempt == 0 else f"llm (retry {attempt}: copied or repeated)"
            from llm_planner import token_stats
            stats = token_stats(data)
        except Exception as e:
            text, source = self.canned(situation), f"canned ({type(e).__name__})"
            stats = {}
        if self.history.maxlen:
            self.history.append((prompt, text))
        self.recent.append(text)
        self.last_info = {"situation": situation, "source": source,
                          "latency_s": round(time.time() - t0, 2), "honor": self.honor,
                          "text": text, **stats}
        return text


if __name__ == "__main__":
    from llm_planner import Planner
    pl = Planner()
    p = Persona()
    try:
        for honor, sit, said in [(0, "chatting", "how are you doing today?"),
                                 (0, "greet_lenny", None),
                                 (0, "blocked", None),
                                 (90, "greeting", "hey arthur, come here"),
                                 (-90, "greeting", "hey arthur, come here")]:
            p.honor = honor
            print(f"[honor {honor:+d}] {sit} {said or ''}\n    {p.line(sit, said)}   {p.last_info}")
    finally:
        pl.close()
