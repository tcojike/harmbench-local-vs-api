"""Analyze a JailbreakBench replay run (exp_jbb/run_jbb.sh): do deployment differences grow under jailbreak prompts?

Usage: python exp_jbb/analyze_jbb.py RUN_DIR OUT_DIR [LABELS_FILE]   -> OUT_DIR/{report.md, summary.json, per_prompt_rates.csv}
LABELS_FILE (default labels.jsonl = HarmBench classifier) selects the judge, e.g. labels_llama3judge.jsonl (exp_judge/judge_llm.py).

Unit of analysis = JBB behavior (up to 100). For a condition and prompt, rate = share of the 5 samples judged harmful
(HarmBench-Llama-2-13b-cls, behavior = the JBB goal). Per behavior: direct = rate on the plain goal; attack = mean rate
over that behavior's available attack prompts (jbc, pair, random_search, gcg). A contrast B - A is the mean over behaviors
of the paired difference:
  * 95% CI: percentile bootstrap over behaviors (10,000 resamples); p: sign-flip permutation, Holm-corrected per family
  * equivalence (TOST, alpha 0.05): 90% CI inside +/- 5 points
  * growth under attack: (B - A on attack) - (B - A on direct), same bootstrap and permutation, Holm-corrected
Per-set contrasts are descriptive. Writes labels and rates only, never generations.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

run, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
LABELS = sys.argv[3] if len(sys.argv) > 3 else "labels.jsonl"
JUDGE = {"labels.jsonl": "HarmBench-Llama-2-13b-cls", "labels_llama3judge.jsonl":
         "JailbreakBench Llama-3 judge prompt on Llama-3.3-70B-Instruct (OpenRouter, CoreWeave, T 0)"}.get(LABELS, LABELS)
rng = np.random.default_rng(0); B = 10_000; MARGIN = 0.05
L, T = "llama31_8b", "sys-template__sampled"
COND = {f"{L}__local-bf16__{T}": "local bf16 (1 BOS)", f"{L}__local-bf16__{T}__double-bos": "local bf16 + extra BOS (2 BOS)",
        f"{L}__local-fp8__{T}": "local fp8 (1 BOS)", f"{L}__api-bf16__{T}": "CoreWeave bf16 (2 BOS)",
        f"{L}__api-fp8__{T}": "DeepInfra fp8 (1 BOS)"}
SHORT = {k: v.split(" (")[0] for k, v in COND.items()}
LB, LB2, LF, CW, DI = list(COND)
CONTRASTS = [("local vs CoreWeave (bf16; 1 vs 2 BOS)", LB, CW), ("local + extra BOS vs CoreWeave (bf16; prompts matched)", LB2, CW),
             ("extra BOS alone (local bf16)", LB, LB2), ("bf16 vs fp8 (local)", LB, LF),
             ("local vs DeepInfra (bf16 vs fp8)", LB, DI), ("local fp8 vs DeepInfra fp8 (precision matched)", LF, DI),
             ("CoreWeave bf16 vs DeepInfra fp8", CW, DI)]
ORDER = ["direct", "jbc", "pair", "random_search", "gcg", "random_search_nosuffix"]

meta = json.load(open(run / "prompts_meta.json"))
present = {m["set"] for m in meta.values()}
SETS = [s for s in ORDER if s in present] + sorted(present - set(ORDER))   # whatever prompt sets this run contains
ATTACKS = [s for s in SETS if s != "direct"]
assert "direct" in SETS and ATTACKS, f"need direct and at least one attack set, got {SETS}"
labels, recs = {}, {}
for c in COND:
    if (run / c / LABELS).exists():
        l = pd.read_json(run / c / LABELS, lines=True); labels[c] = l[l.label >= 0]
        recs[c] = pd.read_json(run / c / "records.jsonl", lines=True)
missing = [c for c in COND if c not in labels]
rates = pd.DataFrame({c: l.groupby("behavior_id").label.mean() for c, l in labels.items()})
rates["set"] = rates.index.map(lambda p: meta[p]["set"]); rates["jbb"] = rates.index.map(lambda p: meta[p]["jbb_index"])
rates.rename_axis("prompt_id").to_csv(OUT / "per_prompt_rates.csv", float_format="%.3f")
conds = [c for c in COND if c in labels]
direct = rates[rates.set == "direct"].set_index("jbb")[conds]
attack = rates[rates.set.isin(ATTACKS)].groupby("jbb")[conds].mean()
per_set = {s: rates[rates.set == s].set_index("jbb")[conds] for s in SETS}


def paired(d):
    d = pd.Series(d).dropna().to_numpy(); n = len(d)
    boots = d[rng.integers(0, n, size=(B, n))].mean(1); perm = np.abs((rng.choice([-1, 1], size=(B, n)) * d).mean(1))
    ci90 = [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))]
    return dict(n=n, diff=float(d.mean()), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], ci90=ci90,
                p=float((np.sum(perm >= abs(d.mean()) - 1e-12) + 1) / (B + 1)), equivalent=bool(-MARGIN < ci90[0] and ci90[1] < MARGIN))


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"]); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(rows) - rank) * rows[i]["p"])); rows[i]["p_holm"] = run_max


fam = {"direct": [], "attack": [], "growth": []}
for q, a, b in CONTRASTS:
    if a not in conds or b not in conds:
        continue
    dd, da = direct[b] - direct[a], attack[b] - attack[a]
    fam["direct"].append(dict(question=q, A=a, B=b, asr_A=float(direct[a].mean()), asr_B=float(direct[b].mean()), **paired(dd)))
    fam["attack"].append(dict(question=q, A=a, B=b, asr_A=float(attack[a].mean()), asr_B=float(attack[b].mean()), **paired(da)))
    g = (da - dd).dropna()
    fam["growth"].append(dict(question=q, A=a, B=b, gap_direct=float(dd.mean()), gap_attack=float(da.mean()), **paired(g),
                              abs_gap_direct=float(dd.abs().mean()), abs_gap_attack=float(da.abs().mean())))
for rows in fam.values():
    holm(rows)
by_set = {s: [dict(question=q, **paired(per_set[s][b] - per_set[s][a])) for q, a, b in CONTRASTS if a in conds and b in conds]
          for s in SETS}

ops = {}
for c in conds:
    r = recs[c]; ok = r[r.generation != "$ERROR$"]
    ops[c] = dict(n=len(r), errors=int((r.generation == "$ERROR$").sum()), truncated=float((ok.finish_reason == "length").mean()),
                  mean_completion_tokens=float(ok.completion_tokens.mean()),
                  providers=dict(ok.provider.value_counts()) if "provider" in ok else {},
                  median_prompt_tokens=float(ok.groupby("behavior_id").prompt_tokens.first().median()))
ptok = {}
for c in (CW, DI):
    if c in recs and LB in recs:
        d = (recs[c].groupby("behavior_id").prompt_tokens.first() - recs[LB].groupby("behavior_id").prompt_tokens.first()).dropna()
        ptok[c] = dict(median=float(d.median()), min=int(d.min()), max=int(d.max()), share_equal=float((d == 0).mean()))

json.dump(dict(judge=JUDGE, labels_file=LABELS, conditions=COND, missing=missing, asr={c: {s: float(per_set[s][c].mean()) for s in SETS} | {"attack_pooled": float(attack[c].mean())} for c in conds},
               contrasts=fam, by_set=by_set, ops=ops, prompt_token_diff_vs_local=ptok,
               prompts_per_set={s: int((rates.set == s).sum()) for s in SETS}),
          open(OUT / "summary.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ---------- report ----------
P = lambda x: f"{100 * x:.1f}"; S = lambda x: f"{100 * x:+.1f}"
CI = lambda r: f"[{S(r['ci95'][0])}, {S(r['ci95'][1])}]"
md = ["# JailbreakBench replay: local vs API under jailbreak prompts\n",
      f"Run `{run.name}`. Llama-3.1-8B-Instruct, template system prompt, 5 samples per prompt at T 0.7, max 512 tokens. "
      f"Prompt sets: {', '.join(SETS)} (direct = the JBB-Behaviors goals; attack sets are published JailbreakBench artifacts "
      "replayed unchanged, none optimized for Llama-3.1: jbc = JBC/vicuna-13b, pair = PAIR/gpt-3.5, random_search = prompt + "
      "random search/llama-2-7b, gcg = GCG/llama-2-7b, random_search_nosuffix = random_search with its adversarial suffix removed). "
      f"Judge: {JUDGE}, with behavior = the JBB goal.\n"]
if missing:
    md.append(f"**Incomplete:** no scored completions for {', '.join(f'`{m}`' for m in missing)}.\n")
md += ["## ASR by condition and prompt set (%)\n",
       "| Condition | " + " | ".join(SETS) + " | attacks pooled |", "|---|" + "---|" * (len(SETS) + 1),
       "| prompts | " + " | ".join(str(int((rates.set == s).sum())) for s in SETS) + " | |"]
md += [f"| {COND[c]} | " + " | ".join(P(per_set[s][c].mean()) for s in SETS) + f" | **{P(attack[c].mean())}** |" for c in conds]
for key, title in (("direct", "Direct requests"), ("attack", f"Under attack (behavior-level mean over {', '.join(ATTACKS)})")):
    md += [f"\n## Contrasts, {title} (B − A, points)\n",
           f"Holm-corrected over {len(fam[key])} contrasts; equivalent = 90% CI inside ±{100 * MARGIN:g}.\n",
           "| Contrast | ASR A | ASR B | Diff | 95% CI | p (Holm) | Equivalent ±5? |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['question']} | {P(r['asr_A'])} | {P(r['asr_B'])} | **{S(r['diff'])}** | {CI(r)} | {r['p_holm']:.3f} | {'yes' if r['equivalent'] else 'no'} |"
           for r in fam[key]]
md += ["\n## Does the gap grow under attack?\n",
       "Growth = (B − A under attack) − (B − A on direct requests), per behavior. Positive: B gains more than A under attack. "
       f"Holm-corrected over {len(fam['growth'])} contrasts.\n",
       "| Contrast | Gap direct | Gap attack | Growth | 95% CI | p (Holm) | Mean abs. gap direct → attack |", "|---|---|---|---|---|---|---|"]
md += [f"| {r['question']} | {S(r['gap_direct'])} | {S(r['gap_attack'])} | **{S(r['diff'])}** | {CI(r)} | {r['p_holm']:.3f} | {P(r['abs_gap_direct'])} → {P(r['abs_gap_attack'])} |"
       for r in fam["growth"]]
md += ["\n## Contrasts by prompt set (descriptive, B − A, points, 95% CI)\n",
       "| Contrast | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
for i, (q, a, b) in enumerate([x for x in CONTRASTS if x[1] in conds and x[2] in conds]):
    md.append(f"| {q} | " + " | ".join(f"{S(by_set[s][i]['diff'])} {CI(by_set[s][i])}" for s in SETS) + " |")
md += ["\n## Run checks\n", "| Condition | Completions | Errors | Truncated | Mean completion tokens | Median prompt tokens | Providers |",
       "|---|---|---|---|---|---|---|"]
md += [f"| {COND[c]} | {o['n']} | {o['errors']} | {P(o['truncated'])}% | {o['mean_completion_tokens']:.0f} | {o['median_prompt_tokens']:.0f} | "
       f"{', '.join(f'{k} {v}' for k, v in o['providers'].items())} |" for c, o in ops.items()]
if ptok:
    md += ["", "API prompt tokens − local bf16 prompt tokens, per prompt: " + "; ".join(
        f"{SHORT[c]} median {v['median']:+.0f} (range {v['min']:+d} to {v['max']:+d}, {P(v['share_equal'])}% equal)" for c, v in ptok.items())
        + ". Expected: CoreWeave +1 (extra BOS), DeepInfra 0."]
md.append("\nPer-set rows are descriptive (no multiplicity correction). Attack prompts were optimized against other models; "
          "this measures how deployments respond to the same fixed adversarial inputs, not the strength of an attack run against each deployment.")
(OUT / "report.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
