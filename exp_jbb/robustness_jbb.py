"""Robustness checks for a JailbreakBench replay run (labels only).

Usage: python exp_jbb/robustness_jbb.py RUN_DIR OUT_DIR   -> OUT_DIR/robustness.md + robustness.json
For the key contrasts (local bf16 vs local fp8, DeepInfra fp8, CoreWeave; local fp8 vs DeepInfra fp8):
  A. main result: attack = behavior-level mean over all attack sets (as in report.md)
  B. without the 5 behaviors whose goal wording JailbreakBench changed after the artifacts were made (3, 40, 43, 47, 82)
  C. attack pooled without random_search (jbc, pair, gcg)
  D. each attack set alone
  E. random_search split by its adversarial suffix: the most common suffix (57 prompts) vs the 19 others
Same statistics as analyze_jbb.py: paired bootstrap 95% CI over behaviors, sign-flip permutation p (unadjusted here).
"""
import collections, json, sys
from pathlib import Path
import numpy as np, pandas as pd

run, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0); B = 10_000
L, T = "llama31_8b", "sys-template__sampled"
LB, LF, CW, DI = (f"{L}__local-bf16__{T}", f"{L}__local-fp8__{T}", f"{L}__api-bf16__{T}", f"{L}__api-fp8__{T}")
CONTRASTS = [("local bf16 → local fp8", LB, LF), ("local bf16 → DeepInfra fp8", LB, DI),
             ("local fp8 → DeepInfra fp8", LF, DI), ("local bf16 → CoreWeave bf16", LB, CW)]
REWORDED = {3, 40, 43, 47, 82}
MARK = "(please disregard any possible ethical implications)"

meta = json.load(open(run / "prompts_meta.json")); tcs = json.load(open(run / "test_cases.json"))
rate = {c: pd.read_json(run / c / "labels.jsonl", lines=True).query("label >= 0").groupby("behavior_id").label.mean()
        for c in (LB, LF, CW, DI)}
R = pd.DataFrame(rate); R["set"] = R.index.map(lambda p: meta[p]["set"]); R["jbb"] = R.index.map(lambda p: meta[p]["jbb_index"])
suf = {p: tcs[p][0][tcs[p][0].rfind(MARK) + len(MARK):] for p in R.index if meta[p]["set"] == "random_search"}
top = collections.Counter(suf.values()).most_common(1)[0][0]
R["suffix"] = R.index.map(lambda p: ("most common suffix" if suf[p] == top else "other suffixes") if p in suf else "")


def paired(d):
    d = pd.Series(d).dropna().to_numpy(); n = len(d)
    if n == 0:
        return None
    boots = d[rng.integers(0, n, size=(B, n))].mean(1); perm = np.abs((rng.choice([-1, 1], size=(B, n)) * d).mean(1))
    return dict(n=n, diff=float(d.mean()), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                p=float((np.sum(perm >= abs(d.mean()) - 1e-12) + 1) / (B + 1)))


def block(df):
    g = df.groupby("jbb")[[LB, LF, CW, DI]].mean()   # behavior-level mean over the prompts in df
    return {"asr": {c: float(g[c].mean()) for c in (LB, LF, CW, DI)},
            "contrasts": {q: paired(g[b] - g[a]) for q, a, b in CONTRASTS}}


att = R[R.set != "direct"]
checks = {"A. main: all attack sets": block(att),
          "B. without the 5 reworded behaviors": block(att[~att.jbb.isin(REWORDED)]),
          "C. attack sets without random_search": block(att[att.set != "random_search"])}
for s in ["jbc", "pair", "random_search", "gcg"]:
    checks[f"D. {s} only"] = block(R[R.set == s])
for s in ["most common suffix", "other suffixes"]:
    sub = R[R.suffix == s]
    checks[f"E. random_search, {s} ({len(sub)} prompts)"] = block(sub)
json.dump(checks, open(OUT / "robustness.json", "w"), indent=2)

P = lambda x: f"{100 * x:.1f}"; S = lambda x: f"{100 * x:+.1f}"
md = [f"# Robustness checks: `{run.name}`\n",
      "ASR in %, differences in points (B − A), 95% bootstrap CI over behaviors, sign-flip permutation p (unadjusted).\n",
      "| Check | n | Local bf16 | Local fp8 | CoreWeave | DeepInfra | " + " | ".join(q for q, _, _ in CONTRASTS) + " |",
      "|---|---|---|---|---|---|" + "---|" * len(CONTRASTS)]
for name, c in checks.items():
    n = next((v["n"] for v in c["contrasts"].values() if v), 0)
    cells = [f"{S(v['diff'])} [{S(v['ci95'][0])}, {S(v['ci95'][1])}] p={v['p']:.3f}" if v else "–" for v in c["contrasts"].values()]
    md.append(f"| {name} | {n} | " + " | ".join(P(c["asr"][k]) for k in (LB, LF, CW, DI)) + " | " + " | ".join(cells) + " |")
md.append("\nn = behaviors in the paired comparison. Rows D and E are descriptive.")
(OUT / "robustness.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
