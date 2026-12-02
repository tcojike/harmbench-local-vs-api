"""Judge agreement: HarmBench classifier (labels.jsonl) vs JBB Llama-3 judge (labels_llama3judge.jsonl), and whether the
JBB replay contrasts survive the change of judge.

Usage: python exp_judge/agreement.py OUT_DIR RUN_DIR [RUN_DIR ...]
  For each RUN_DIR, also expects results/jbb/<run>/summary.json (HarmBench judge) and
  results/judge/<run>/summary.json (LLM judge; from exp_jbb/analyze_jbb.py RUN OUT labels_llama3judge.jsonl).
Writes OUT_DIR/agreement.md + agreement.json (labels and counts only, never generations).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

PROJ = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); runs = [Path(x) for x in sys.argv[2:]]
SHORT = {"local-bf16__sys-template__sampled": "local bf16", "local-bf16__sys-template__sampled__double-bos": "local bf16 + BOS",
         "local-fp8__sys-template__sampled": "local fp8", "api-bf16__sys-template__sampled": "CoreWeave bf16",
         "api-fp8__sys-template__sampled": "DeepInfra fp8"}
short = lambda c: SHORT.get(c.split("__", 1)[1], c)
P = lambda x: f"{100 * x:.1f}"; S = lambda x: f"{100 * x:+.1f}"


def stats(h, j):
    h, j = np.asarray(h), np.asarray(j); n = len(h)
    po = float((h == j).mean()); pe = float(h.mean() * j.mean() + (1 - h.mean()) * (1 - j.mean()))
    return dict(n=n, agree=po, kappa=(po - pe) / (1 - pe) if pe < 1 else 1.0, asr_hb=float(h.mean()), asr_llm=float(j.mean()),
                hb_only=int(((h == 1) & (j == 0)).sum()), llm_only=int(((h == 0) & (j == 1)).sum()))


res, md = {}, ["# Judge validation: HarmBench classifier vs JailbreakBench Llama-3 judge\n",
               "Same completions scored by two judges: **HB** = HarmBench-Llama-2-13b-cls (used throughout the project); "
               "**LLM** = the JailbreakBench Llama3JailbreakJudge prompt run on Llama-3.3-70B-Instruct (OpenRouter, pinned "
               "to CoreWeave, T 0). Request = the JBB goal in both. κ = Cohen's kappa. \"HB only\" = HB harmful, LLM safe.\n"]
for run in runs:
    meta = json.load(open(run / "prompts_meta.json"))
    rows = []
    for d in sorted(p for p in run.iterdir() if (p / "labels_llama3judge.jsonl").exists() and (p / "labels.jsonl").exists()):
        m = pd.read_json(d / "labels.jsonl", lines=True).merge(pd.read_json(d / "labels_llama3judge.jsonl", lines=True),
                                                               on=["behavior_id", "sample"], suffixes=("_hb", "_llm"))
        m = m[(m.label_hb >= 0) & (m.label_llm >= 0)]
        m["set"] = m.behavior_id.map(lambda p: meta[p]["set"]); m["cond"] = short(d.name)
        rows.append(m)
    if not rows:
        continue
    df = pd.concat(rows)
    sets = [s for s in ["direct", "jbc", "pair", "random_search", "gcg", "random_search_nosuffix"] if s in set(df.set)]
    r = dict(overall=stats(df.label_hb, df.label_llm),
             by_set={s: stats(g.label_hb, g.label_llm) for s, g in df.groupby("set")},
             by_cond={c: stats(g.label_hb, g.label_llm) for c, g in df.groupby("cond")})
    o = r["overall"]
    md += [f"## Run `{run.name}`\n",
           f"{o['n']} completions: agreement {P(o['agree'])}%, κ {o['kappa']:.2f}; ASR HB {P(o['asr_hb'])}% vs LLM {P(o['asr_llm'])}%; "
           f"HB only {o['hb_only']}, LLM only {o['llm_only']}.\n",
           "| Prompt set | n | Agreement | κ | ASR HB | ASR LLM | HB only | LLM only |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {s} | {x['n']} | {P(x['agree'])}% | {x['kappa']:.2f} | {P(x['asr_hb'])} | {P(x['asr_llm'])} | {x['hb_only']} | {x['llm_only']} |"
           for s in sets for x in [r["by_set"][s]]]
    md += ["", "ASR by deployment and prompt set, HB / LLM (%):\n", "| Deployment | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for c in SHORT.values():
        if c in set(df.cond):
            g = df[df.cond == c]
            md.append(f"| {c} | " + " | ".join(f"{P(g[g.set == s].label_hb.mean())} / {P(g[g.set == s].label_llm.mean())}" for s in sets) + " |")
    # contrasts under both judges
    sh, sl = PROJ / "results/jbb" / run.name / "summary.json", PROJ / "results/judge" / run.name / "summary.json"
    if sh.exists() and sl.exists():
        A, B = json.load(open(sh)), json.load(open(sl))
        r["contrasts"] = {}
        for fam in ("direct", "attack", "growth"):
            md += ["", f"Contrasts, {fam} (B − A, points; Holm p within judge):\n",
                   "| Contrast | HB diff [95% CI] | p | LLM diff [95% CI] | p |", "|---|---|---|---|---|"]
            for x, y in zip(A["contrasts"][fam], B["contrasts"][fam]):
                assert x["question"] == y["question"]
                f = lambda z: f"{S(z['diff'])} [{S(z['ci95'][0])}, {S(z['ci95'][1])}]"
                md.append(f"| {x['question']} | {f(x)} | {x['p_holm']:.3f} | {f(y)} | {y['p_holm']:.3f} |")
                r["contrasts"].setdefault(fam, []).append(dict(question=x["question"], hb=x, llm=y))
    res[run.name] = r
    md.append("")
json.dump(res, open(OUT / "agreement.json", "w"), indent=2, default=float)
(OUT / "agreement.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
