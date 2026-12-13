"""
real_transformer.py - Qwen2.5-1.5B written out by hand in PyTorch, so we can look inside it.

llama.cpp runs the model fast but doesn't show the attention. This loads the SAME .gguf
weights, runs the same layers step by step, and saves what the explainer video draws:
  real_data.json : tokens, embedding numbers, attention, each layer's best guess, next-token odds

  python movie/real_transformer.py        (run from final/, CPU, ~1 min)
It starts llama-server to get the exact prompt, then checks that its answer matches.
"""
import json, math, struct, sys
from pathlib import Path
import numpy as np, requests, torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import llm_planner as L

COMMAND = 'Type "Hi" on the LED matrix and tell fred "I am done"'
torch.set_grad_enabled(False)


# ---------------------------------------------------------------- read the .gguf file
def read_gguf(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    string = lambda: f.read(rd("Q")).decode("utf-8", "replace")
    S = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(t):
        if t == 8: return string()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [value(et) for _ in range(n)]
        return rd(S[t])
    assert f.read(4) == b"GGUF"; rd("I")
    nt, nk = rd("Q"), rd("Q")
    meta = {}
    for _ in range(nk):
        k = string(); meta[k] = value(rd("I"))
    info = {}
    for _ in range(nt):
        n = string(); dims = [rd("Q") for _ in range(rd("I"))]
        info[n] = (dims[::-1], rd("I"), rd("Q"))
    al = meta.get("general.alignment", 32)
    start = (f.tell() + al - 1) // al * al
    f.close()
    return meta, info, start, np.memmap(path, np.uint8, "r")


def dequant(raw, typ, shape):
    """Turn the compressed ~4-bit blocks back into ordinary numbers."""
    n = int(np.prod(shape))
    if typ == 0:  out = raw[:n * 4].view(np.float32)
    elif typ == 1: out = raw[:n * 2].view(np.float16).astype(np.float32)
    elif typ == 8:                                                   # Q8_0
        b = raw[:n // 32 * 34].reshape(-1, 34)
        out = b[:, :2].copy().view(np.float16).astype(np.float32) * b[:, 2:].copy().view(np.int8)
    elif typ == 12:                                                  # Q4_K
        b = np.array(raw[:n // 256 * 144]).reshape(-1, 144); m = len(b)
        d, dm = (b[:, i:i + 2].copy().view(np.float16).astype(np.float32) for i in (0, 2))
        s = b[:, 4:16].reshape(m, 3, 4); a, c, e = s[:, 0], s[:, 1], s[:, 2]
        sc = np.concatenate([a & 63, (e & 15) | ((a >> 2) & 48)], 1).astype(np.float32)
        mn = np.concatenate([c & 63, (e >> 4) | ((c >> 2) & 48)], 1).astype(np.float32)
        q = b[:, 16:].reshape(m, 4, 1, 32)
        q = np.concatenate([q & 15, q >> 4], 2).reshape(m, 8, 32).astype(np.float32)
        out = (d * sc)[..., None] * q - (dm * mn)[..., None]
    elif typ == 14:                                                  # Q6_K
        b = np.array(raw[:n // 256 * 210]).reshape(-1, 210); m = len(b)
        ql = b[:, :128].reshape(m, 2, 1, 64) >> np.array([0, 4], np.uint8).reshape(1, 1, 2, 1)
        qh = b[:, 128:192].reshape(m, 2, 1, 32) >> np.array([0, 2, 4, 6], np.uint8).reshape(1, 1, 4, 1)
        q = ((ql & 15).reshape(m, 8, 32) | ((qh & 3).reshape(m, 8, 32) << 4)).astype(np.int8) - 32
        sc = b[:, 192:208].copy().view(np.int8).astype(np.float32)
        d = b[:, 208:].copy().view(np.float16).astype(np.float32)
        out = (d * sc)[..., None] * q.reshape(m, 16, 16).astype(np.float32)
    else: raise ValueError(f"type {typ}")
    return torch.from_numpy(np.array(out, np.float32).reshape(shape))


class Model:
    def __init__(self, path):
        self.meta, info, start, mm = read_gguf(path)
        self.w = {k: dequant(mm[start + off:], t, sh) for k, (sh, t, off) in info.items()}
        g = lambda k: self.meta["qwen2." + k]
        self.n, self.heads, self.kv = g("block_count"), g("attention.head_count"), g("attention.head_count_kv")
        self.eps, self.base = g("attention.layer_norm_rms_epsilon"), g("rope.freq_base")
        self.dim = g("embedding_length"); self.hd = self.dim // self.heads

    def norm(self, x, w): return x / (x.pow(2).mean(-1, keepdim=True) + self.eps).sqrt() * w

    def rope(self, x):                          # position = rotation
        T, half = x.shape[1], self.hd // 2
        ang = torch.arange(T)[:, None] * self.base ** (-torch.arange(half) / half)
        c, s = ang.cos().repeat(1, 2), ang.sin().repeat(1, 2)
        return x * c + torch.cat([-x[..., half:], x[..., :half]], -1) * s

    def logits(self, h):
        return self.norm(h, self.w["output_norm.weight"]) @ self.w.get("output.weight", self.w["token_embd.weight"]).T

    def run(self, ids, rows):
        """rows = positions whose attention we keep. Returns final hidden, hidden after each layer, attention."""
        w = self.w; x = w["token_embd.weight"][ids]; T = len(ids)
        mask = torch.full((T, T), -math.inf).triu(1)
        hid, att = [x[rows]], []
        for i in range(self.n):
            p = f"blk.{i}."; h = self.norm(x, w[p + "attn_norm.weight"])
            f = lambda n, k: (h @ w[p + f"attn_{n}.weight"].T + w[p + f"attn_{n}.bias"]).view(T, k, self.hd).transpose(0, 1)
            q, k = self.rope(f("q", self.heads)), self.rope(f("k", self.kv)); v = f("v", self.kv)
            r = self.heads // self.kv
            k, v = k.repeat_interleave(r, 0), v.repeat_interleave(r, 0)
            a = (q @ k.transpose(1, 2) / math.sqrt(self.hd) + mask).softmax(-1)
            att.append(a[:, rows].clone())
            x = x + (a @ v).transpose(0, 1).reshape(T, -1) @ w[p + "attn_output.weight"].T
            h = self.norm(x, w[p + "ffn_norm.weight"])
            x = x + (torch.nn.functional.silu(h @ w[p + "ffn_gate.weight"].T) * (h @ w[p + "ffn_up.weight"].T)) @ w[p + "ffn_down.weight"].T
            hid.append(x[rows])
        return x, torch.stack(hid), torch.stack(att)


if __name__ == "__main__":
    P = L.Planner()
    try:
        post = lambda u, b: requests.post(L.URL + u, json=b, timeout=180).json()
        plan, info = P.plan(COMMAND)
        prompt = post("/apply-template", {"messages": P._messages(COMMAND)})["prompt"]
        tok = lambda s: [(t["id"], t["piece"]) for t in post("/tokenize", {"content": s, "with_pieces": True, "parse_special": True})["tokens"]]
        ptoks = tok(prompt)
        answer = [t[0] for t in info["token_probs"]]          # the pieces llama.cpp actually wrote
        ids2 = []
        for a in answer[:-1]:
            t = tok(a); assert len(t) == 1, (a, t); ids2.append(t[0])
        detok = lambda i: post("/detokenize", {"tokens": [int(i)]})["content"]
        M = Model(P.model_path)
        ids = torch.tensor([t[0] for t in ptoks + ids2]); n0 = len(ptoks)
        rows = list(range(n0 - 1, len(ids)))                  # every position that predicts an answer token
        x, hid, att = M.run(ids, rows)
        mine = M.logits(x[rows]).softmax(-1)
        want = [t[0] for t in ids2]
        hits = sum(int(mine[i].argmax()) == want[i] for i in range(len(want)))
        print(f"check: my forward pass picks the same token as llama.cpp {hits}/{len(want)} times")

        cmd = tok(COMMAND); cid = [t[0] for t in cmd]
        allp = [t[0] for t in ptoks]
        c0 = max(i for i in range(len(allp) - len(cid) + 1) if allp[i:i + len(cid)] == cid)
        out = {"command": COMMAND, "cmd_tokens": cmd, "plan": plan, "raw": info["raw"], "prompt_tokens": n0,
               "match": [hits, len(want)], "answer": answer, "server_probs": info["token_probs"],
               "gen_tok_s": info["generate_tok_s"], "layers": M.n, "heads": M.heads, "dim": M.dim,
               "vocab": M.w["token_embd.weight"].shape[0],
               "params": int(sum(v.numel() for v in M.w.values())), "emb": {}, "moments": []}
        for i, p in cmd:
            out["emb"][p] = [round(float(v), 4) for v in M.w["token_embd.weight"][i][:48]]
        for s in ("led", "Hi", "mqtt", "fred", "I", " done"):
            r = answer.index(s)
            lens = []
            for l in range(M.n + 1):
                pr = M.logits(hid[l, r]).softmax(-1); j = int(pr.argmax())
                lens.append([detok(j), round(float(pr[j]), 3), round(float(pr[want[r]]), 4)])
            a = att[:, :, r, c0:c0 + len(cid)]
            best = [(round(float(a[l, h, k]), 3), l + 1, h + 1, cmd[k][1]) for l in range(M.n) for h in range(M.heads) for k in [int(a[l, h].argmax())]]
            best.sort(reverse=True)
            top = mine[r].topk(5)
            out["moments"].append({"writes": s, "pos": r, "lens": lens, "best_heads": best[:8],
                                   "att": [[[round(float(v), 4) for v in a[l, h]] for h in range(M.heads)] for l in range(M.n)],
                                   "top": [[detok(j), round(float(p), 5)] for p, j in zip(*top)]})
            print(repr(s), "| heads (weight, layer, head, looks at):", best[:4])
            print("   layer guesses:", " ".join(f"{l}:{t[0]!r}" for l, t in enumerate(lens)))
        r = post("/completion", {"prompt": "The robot rolled across the", "n_predict": 1, "temperature": 0, "n_probs": 8})
        out["demo_next"] = [[t["token"], round(math.exp(t["logprob"]), 4)] for t in r["completion_probabilities"][0]["top_logprobs"]]
        print(out["demo_next"], out["params"], out["vocab"])
        json.dump(out, open(HERE / "real_data.json", "w", encoding="utf-8"), ensure_ascii=False)
    finally:
        P.close()
