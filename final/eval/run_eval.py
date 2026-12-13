"""
run_eval.py - score LLM models on the test set (eval/test_commands.json).

    python eval/run_eval.py --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --label "Qwen 0.5B (laptop)"
    python eval/run_eval.py --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf --label "Qwen 1.5B (laptop)"
    python eval/run_eval.py --report          # combine all results into eval/RESULTS.md + chart

Each command's plan is scored twice:
  raw    = exactly what the LLM produced
  final  = after the agent's code safety nets (agent.repair: turn fixer, extra-step pruning,
           missing-reply repair), i.e. what the robot would really execute
A test passes if every NEEDED step appears in order (other steps may sit between them) with
matching args, and no FORBIDDEN tool is used. Latency is the planner call only.
"""

import argparse
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
RESULTS = os.path.join(HERE, "results")


# ---------------- scoring ----------------
def arg_ok(want, got):
    if isinstance(want, dict) and "contains" in want:
        return isinstance(got, str) and want["contains"].lower() in got.lower()
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            return abs(float(got) - float(want)) < 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(want, str):
        return isinstance(got, str) and got.strip().strip('"').lower() == want.lower()
    return want == got


def step_ok(need, step):
    if step.get("tool") not in need["tool"].split("|"):
        return False
    args = step.get("args", {}) or {}
    return all(arg_ok(v, args.get(k)) for k, v in need.get("args", {}).items())


def score(test, steps):
    """-> (passed, reason)"""
    tools = [s.get("tool") for s in steps]
    bad = [t for t in test.get("forbid", []) if t in tools]
    if bad:
        return False, f"used forbidden {bad}"
    i = 0
    for need in test["need"]:
        while i < len(steps) and not step_ok(need, steps[i]):
            i += 1
        if i == len(steps):
            return False, f"missing {need['tool']} {json.dumps(need.get('args', {}))}"
        i += 1
    return True, "ok"


# ---------------- running ----------------
def run(model, label, threads=None):
    from llm_planner import Planner
    import agent
    tests = json.load(open(os.path.join(HERE, "test_commands.json"), encoding="utf-8"))["tests"]
    p = Planner(model, threads=threads) if model else Planner(start_server=False)
    rows = []
    try:
        for t in tests:
            t0 = time.time()
            plan, info = p.plan(t["cmd"])
            lat = time.time() - t0
            raw = plan.get("steps", [])
            final = agent.Agent.repair(None, t["cmd"], [dict(s) for s in raw])
            ok_raw, why_raw = score(t, raw)
            ok_fin, why_fin = score(t, final)
            rows.append({"id": t["id"], "cat": t["cat"], "seen": t.get("seen", False), "set": t.get("set", "v1"),
                         "cmd": t["cmd"], "latency_s": round(lat, 2), "source": info.get("source"),
                         "raw": raw, "final": final, "pass_raw": ok_raw, "pass_final": ok_fin,
                         "why_raw": why_raw, "why_final": why_fin})
            mark = lambda b: "PASS" if b else "fail"
            print(f"{t['id']:7} {lat:5.1f}s  raw {mark(ok_raw)}  final {mark(ok_fin)}"
                  + ("" if ok_fin else f"   ({why_fin})"), flush=True)
    finally:
        if model:
            p.close()
    os.makedirs(RESULTS, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    out = {"label": label, "model": os.path.basename(model) if model else "running server",
           "when": time.strftime("%Y-%m-%d %H:%M"), "rows": rows}
    json.dump(out, open(os.path.join(RESULTS, slug + ".json"), "w", encoding="utf-8"), indent=1)
    summary(out)


def summary(res):
    rows = res["rows"]
    unseen = [r for r in rows if not r["seen"]]
    pct = lambda rs, k: 100 * sum(r[k] for r in rs) / max(1, len(rs))
    v2 = [r for r in unseen if r.get("set", "v1") == "v2"]
    lats = sorted(r["latency_s"] for r in rows)
    med = lats[len(lats) // 2] if lats else 0
    print(f"\n== {res['label']}: raw {pct(unseen, 'pass_raw'):.0f}%  final {pct(unseen, 'pass_final'):.0f}%"
          f"  (unseen {len(unseen)} tests)   new v2 tests final {pct(v2, 'pass_final'):.0f}% ({len(v2)})"
          f"   median latency {med:.1f}s")
    return {"label": res["label"], "n": len(unseen), "raw": pct(unseen, "pass_raw"),
            "final": pct(unseen, "pass_final"), "median_s": med,
            "v2_n": len(v2), "v2_raw": pct(v2, "pass_raw"), "v2_final": pct(v2, "pass_final"),
            "fallbacks": sum(r["source"] != "llm" for r in rows)}


def report():
    files = sorted(glob.glob(os.path.join(RESULTS, "*.json")))
    allres = [json.load(open(f, encoding="utf-8")) for f in files]
    if not allres:
        print("no results yet")
        return
    sums = [summary(r) for r in allres]
    cats = sorted({r["cat"] for res in allres for r in res["rows"]})
    md = ["# Model comparison\n",
          f"Test set: `eval/test_commands.json`, {sums[0]['n']} unseen commands (plus the few-shot",
          "examples, excluded from the scores). *raw* = the LLM's plan as produced, *final* = after the",
          "agent's code safety nets, i.e. what the robot actually executes. The *v2* columns are",
          f"the {sums[0]['v2_n']} commands written after the first run (see RESULTS_v1.md), to check the",
          "later code fixes on commands they were not tuned on.\n",
          "| Model / where it ran | Raw accuracy | Final accuracy | v2 raw | v2 final | Median time per command | LLM failures (fallback parser) |",
          "|---|---|---|---|---|---|---|"]
    for s in sums:
        md.append(f"| {s['label']} | {s['raw']:.0f}% | {s['final']:.0f}% | {s['v2_raw']:.0f}% | "
                  f"{s['v2_final']:.0f}% | {s['median_s']:.1f} s | {s['fallbacks']} |")
    md += ["\n## Final accuracy by category\n",
           "| Category | " + " | ".join(s["label"] for s in sums) + " |",
           "|---|" + "---|" * len(sums)]
    for c in cats:
        cells = []
        for res in allres:
            rs = [r for r in res["rows"] if r["cat"] == c and not r["seen"]]
            cells.append(f"{sum(r['pass_final'] for r in rs)}/{len(rs)}" if rs else "-")
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    md.append("\n## Failures (final plan)\n")
    for res in allres:
        fails = [r for r in res["rows"] if not r["pass_final"] and not r["seen"]]
        md.append(f"**{res['label']}**: " + ("none" if not fails else ""))
        for r in fails:
            plan = " → ".join(f"{s['tool']}{json.dumps(s.get('args', {}))}" for s in r["final"])
            md.append(f"- `{r['cmd']}`: {r['why_final']}. Plan: `{plan}`")
        md.append("")
    path = os.path.join(HERE, "RESULTS.md")
    open(path, "w", encoding="utf-8").write("\n".join(md))
    print("wrote", path)
    try:
        chart(sums)
    except Exception as e:
        print("chart skipped:", e)


def chart(sums):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for s in sums:
        ax.annotate("", xy=(s["median_s"], s["final"]), xytext=(s["median_s"], s["raw"]),
                    arrowprops=dict(arrowstyle="->", color="#888"))
        ax.scatter([s["median_s"]], [s["raw"]], color="#bbb", zorder=3)
        ax.scatter([s["median_s"]], [s["final"]], color="#2a6fdb", zorder=3)
        ax.annotate(s["label"], (s["median_s"], s["final"]), textcoords="offset points",
                    xytext=(6, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("median seconds per command (log scale)")
    ax.set_ylabel("accuracy on unseen commands (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy vs speed (grey = raw LLM, blue = after code safety nets)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(HERE, "accuracy_vs_speed.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="path to a .gguf (omit to use an already running llama-server)")
    ap.add_argument("--label", default="model")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run(a.model, a.label, a.threads)
