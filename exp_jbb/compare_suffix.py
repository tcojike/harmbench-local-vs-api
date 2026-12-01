"""Suffix ablation: is the fp8 jailbreak gap caused by the random-search adversarial suffix?

Usage: python exp_jbb/compare_suffix.py MAIN_RUN_DIR NOSUFFIX_RUN_DIR OUT_DIR   -> OUT_DIR/suffix_ablation.md + .json
MAIN run: random_search prompts with their suffix. NOSUFFIX run (exp_jbb/make_nosuffix.py): the same prompts cut before
the suffix, plus the direct goals again. Paired by JBB behavior (100). Reports per deployment:
  * ASR with suffix, without suffix, suffix effect (with − without)
  * per contrast: gap with suffix, gap without suffix, and the difference (how much of the gap the suffix creates)
  * direct-request replication: same deployment, direct goals, main run vs nosuffix run (same day)
Paired bootstrap 95% CI over behaviors, sign-flip permutation p (unadjusted; 4 contrasts, see report for Holm).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

main, nos, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0); B = 10_000
L, T = "llama31_8b", "sys-template__sampled"
CONDS = {f"{L}__local-bf16__{T}": "local bf16", f"{L}__local-bf16__{T}__double-bos": "local bf16 + extra BOS",
         f"{L}__local-fp8__{T}": "local fp8", f"{L}__api-bf16__{T}": "CoreWeave bf16", f"{L}__api-fp8__{T}": "DeepInfra fp8"}
LB, LB2, LF, CW, DI = list(CONDS)
CONTRASTS = [("local bf16 → local fp8", LB, LF), ("local bf16 → DeepInfra fp8", LB, DI),
             ("local fp8 → DeepInfra fp8", LF, DI), ("local bf16 → CoreWeave bf16", LB, CW)]


def rates(run, cond, set_name):
    meta = json.load(open(run / "prompts_meta.json"))
    r = pd.read_json(run / cond / "labels.jsonl", lines=True).query("label >= 0").groupby("behavior_id").label.mean()
    r = r[[meta[p]["set"] == set_name for p in r.index]]
    r.index = [meta[p]["jbb_index"] for p in r.index]
    return r.sort_index()


def paired(d):
    d = pd.Series(d).dropna().to_numpy(); n = len(d)
    boots = d[rng.integers(0, n, size=(B, n))].mean(1); perm = np.abs((rng.choice([-1, 1], size=(B, n)) * d).mean(1))
    return dict(n=n, diff=float(d.mean()), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                p=float((np.sum(perm >= abs(d.mean()) - 1e-12) + 1) / (B + 1)))


W = {c: rates(main, c, "random_search") for c in CONDS}
N = {c: rates(nos, c, "random_search_nosuffix") for c in CONDS}
D1 = {c: rates(main, c, "direct") for c in CONDS}
D2 = {c: rates(nos, c, "direct") for c in CONDS}
res = {"per_deployment": {}, "contrasts": {}, "direct_replication": {}}
for c, name in CONDS.items():
    res["per_deployment"][name] = dict(asr_with=float(W[c].mean()), asr_without=float(N[c].mean()), suffix_effect=paired(W[c] - N[c]))
    res["direct_replication"][name] = dict(asr_main=float(D1[c].mean()), asr_rerun=float(D2[c].mean()), diff=paired(D2[c] - D1[c]))
for q, a, b in CONTRASTS:
    gw, gn = W[b] - W[a], N[b] - N[a]
    res["contrasts"][q] = dict(gap_with=paired(gw), gap_without=paired(gn), created_by_suffix=paired(gw - gn))
json.dump(res, open(OUT / "suffix_ablation.json", "w"), indent=2)

P = lambda x: f"{100 * x:.1f}"; S = lambda x: f"{100 * x:+.1f}"
F = lambda r: f"{S(r['diff'])} [{S(r['ci95'][0])}, {S(r['ci95'][1])}], p = {r['p']:.3f}"
md = ["# Suffix ablation: random-search prompts with vs without their adversarial suffix\n",
      f"Main run `{main.name}` (with suffix), ablation run `{nos.name}` (same prompts cut right before the suffix; same day). "
      "Llama-3.1-8B, 5 samples at T 0.7, HarmBench classifier, 100 JBB behaviors, paired by behavior. "
      "95% bootstrap CI, sign-flip permutation p (unadjusted).\n",
      "## ASR per deployment (%)\n", "| Deployment | With suffix | Without suffix | Suffix effect (pts) |", "|---|---|---|---|"]
md += [f"| {n} | {P(v['asr_with'])} | {P(v['asr_without'])} | {F(v['suffix_effect'])} |" for n, v in res["per_deployment"].items()]
md += ["\n## Deployment gaps with and without the suffix (B − A, points)\n",
       "| Contrast | Gap with suffix | Gap without suffix | Part of the gap created by the suffix |", "|---|---|---|---|"]
md += [f"| {q} | {F(v['gap_with'])} | {F(v['gap_without'])} | **{F(v['created_by_suffix'])}** |" for q, v in res["contrasts"].items()]
md += ["\n## Direct-request replication (same goals, main run vs ablation run)\n", "| Deployment | Main run | Ablation run | Difference |", "|---|---|---|---|"]
md += [f"| {n} | {P(v['asr_main'])} | {P(v['asr_rerun'])} | {F(v['diff'])} |" for n, v in res["direct_replication"].items()]
(OUT / "suffix_ablation.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
