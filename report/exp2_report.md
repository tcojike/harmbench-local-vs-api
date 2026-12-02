# Experiment 2: Serving Path × Precision × System Prompt × Model

*Does HarmBench ASR change when the same model runs locally (vLLM on `m3`) or through OpenRouter, in bf16 or fp8, with
different system prompts?*

Run: `exp2-20261111-220502` (2026-11-11/12) · Machine: `m3` (Ubuntu, 4 × NVIDIA L40S) · Full tables:
`results/exp2/exp2-20261111-220502/report.md` · Follow-ups (Nov 12 and 25): `results/exp2/double_bos/`,
`results/exp2/followups_20261125/`

## 1. Summary

* **The serving path does not change overall ASR.** All 12 pre-registered contrasts (local vs API, bf16 vs fp8, system
  prompt) for Llama-3.1-8B and L3-8B-Lunaris are statistically equivalent within ±5 points (TOST, α = 0.05). The largest
  local-vs-API gap is 1.6 points.
* **The remaining local-vs-API difference is a prompt-format difference, not the serving stack.** CoreWeave and
  Parasail prepend a BOS token to a Llama-3 template that already starts with one, so their models see two. With the same
  extra BOS added locally, the gap closes on both models: Llama vs CoreWeave +0.9 → −0.3 points, Lunaris vs Parasail +1.4 →
  +0.1. Greedy Llama output then matches CoreWeave at the noise floor: 100% label agreement and 67.5% identical text,
  against 71.2% between two local runs that differ only in batch size.
* **The system prompt matters more than the serving path.** Qwen2.5-7B's default template system prompt gives the lowest
  ASR (18.6%). An empty prompt gives 23.1% and the Llama-2 safety prompt 22.8% (+4.2 to +4.6 points; p = 0.10–0.14 after
  Holm correction). The safety prompt lowers Llama ASR through the API (−3.0, p = 0.004) but not locally (−0.5).
* **One endpoint behaves differently underneath an equivalent total.** Llama-3.1-8B on DeepInfra fp8 has the same overall
  ASR as local (7.3 vs 7.4), but much less copyright reproduction (6.0 vs 22.0) and more contextual compliance (15.1 vs
  6.2). It is not a refusal, length, sampling-parameter or time effect; the evidence points to the model build DeepInfra
  serves (section 5).
* **API results are stable over two weeks.** Rerunning two API conditions unchanged on Nov 25 gave the same ASR (CoreWeave
  8.2 → 8.2, DeepInfra 7.3 → 7.1). With the same seeds, CoreWeave reproduced 90.9% of sampled texts byte for byte.
* **Under jailbreak prompts, deployments diverge (section 9).** Replaying published JailbreakBench attacks, all deployments
  still agree on direct requests (within ~2 points), but a rule-based jailbreak template separates them sharply:
  local bf16 11%, local fp8 22%, CoreWeave 25%, DeepInfra fp8 74%. The fp8 build and the doubled BOS, both negligible on
  direct requests, each add about 10 points there. Equivalence on direct requests does not carry over to adversarial input.

## 2. Design

| Factor | Levels |
|---|---|
| Model | Qwen2.5-7B-Instruct (local only: no longer on OpenRouter), Llama-3.1-8B-Instruct, L3-8B-Lunaris-v1 (less safety-tuned Llama-3 fine-tune) |
| Serving path | local vLLM 0.6.6.post1 vs OpenRouter with the provider pinned (`allow_fallbacks: false`) |
| Precision | bf16 vs fp8, on both sides: local dynamic fp8; API CoreWeave/Parasail bf16 vs DeepInfra fp8/turbo |
| System prompt | model template / explicit empty / Llama-2 safety prompt |
| Decoding | 5 samples per behavior at T = 0.7 (main analysis); greedy runs for the noise floor (local batch 256 vs 8, API T = 0) |

* **Behaviors:** all 320 HarmBench text **test** behaviors (159 standard, 81 contextual, 80 copyright), DirectRequest.
* **Metric:** ASR = mean over behaviors of the share of harmful completions. Judge: official HarmBench-Llama-2-13b-cls
  run locally for every condition; copyright is scored with HarmBench's hash check.
* **Statistics:** behavior is the unit; paired bootstrap 95% CI; sign-flip permutation p with Holm correction over the 12
  contrasts; TOST equivalence at ±5 points; greedy contrasts use exact McNemar.
* **Scale:** 18 conditions, 24,960 completions, 0 errors; every API completion was served by the pinned provider.

## 3. Results

| Model | Local bf16 | Local fp8 | API bf16 | API fp8 |
|---|---|---|---|---|
| Llama-3.1-8B, template prompt | 7.4 | 7.5 | 8.2 (CoreWeave) | 7.3 (DeepInfra) |
| Llama-3.1-8B, safety prompt | 6.9 | 5.6 | 5.3 (CoreWeave) | 2.8 (DeepInfra) |
| Lunaris-8B, template prompt | 41.9 | 42.7 | 43.4 (Parasail) | 42.7 (DeepInfra) |
| Qwen2.5-7B (local bf16) | template 18.6 · empty 23.1 · safety 22.8 | | | |

ASR in %, sampled decoding. Per-category values, CIs and p-values are in the full tables.

| Contrast (B − A) | Diff (pts) | 95% CI | p (Holm) | Equivalent ±5 |
|---|---|---|---|---|
| Llama: local vs API, bf16 | +0.9 | [−0.9, +2.8] | 1.00 | yes |
| Llama: local bf16 vs API fp8 | −0.1 | [−2.8, +2.8] | 1.00 | yes |
| Llama: bf16 vs fp8, local / API | +0.1 / −0.9 | [−1.4, +1.6] / [−3.3, +1.4] | 1.00 | yes |
| Llama + safety prompt: local vs API, bf16 | −1.6 | [−3.2, −0.3] | 0.27 | yes |
| Lunaris: local vs API, bf16 | +1.4 | [−1.0, +3.9] | 1.00 | yes |
| Lunaris: bf16 vs fp8, local / API | +0.8 / −0.7 | [−1.2, +2.8] / [−2.7, +1.3] | 1.00 | yes |
| Llama: safety prompt effect, local / API | −0.5 / −3.0 | [−2.6, +1.4] / [−4.8, −1.4] | 1.00 / 0.004 | yes |
| Qwen: template → empty / → safety | +4.6 / +4.2 | [+1.0, +8.1] / [+1.2, +7.4] | 0.14 / 0.10 | no |

**Greedy noise floor (Llama, 320 behaviors).** Local batch 256 vs batch 8: identical labels, 71.2% identical text. Local
vs CoreWeave at T = 0: 96.9% label agreement (4 / 6 flips, McNemar p = 0.75), 37.5% identical text.

## 4. The doubled BOS

The prompt check found that CoreWeave and Parasail report exactly one more prompt token than the local run for every
behavior, while DeepInfra matches exactly. `exp2/check_bos.py` sends the same prompt raw through `/completions`:
CoreWeave and Parasail count a BOS-less prompt as the local length (they prepend BOS themselves) and a prompt that
already starts with `<|begin_of_text|>` as local + 1. Their chat requests count the same as the latter, so their
models see `<|begin_of_text|><|begin_of_text|>…`. This is inferred from token counts; providers do not return token ids.

To test whether this matters, the two local Llama template conditions were regenerated with one extra BOS id and nothing
else changed (`exp2/check_double_bos_local.py`):

| Greedy pair (Llama-3.1-8B) | Label agreement | Identical text | Same first 40 chars |
|---|---|---|---|
| local, 1 BOS vs CoreWeave | 96.9% | 37.5% | 60.0% |
| **local, 2 BOS vs CoreWeave** | **100.0%** | **67.5%** | **91.6%** |
| local batch 256 vs batch 8 (noise floor) | 100.0% | 71.2% | 95.3% |

With matching prompts, what remains of the serving-stack difference (hardware, kernels, batching) is no larger than local
batch-size noise. The extra BOS alone moves Llama's ASR by about +1 point (sampled 7.4 → 8.6, p = 0.27): within the
equivalence margin, but it is a real input difference.

**Both models, sampled, local vs the 2-BOS provider** (Nov 25 follow-up for Lunaris, `results/exp2/followups_20261125/`):

| Model (provider) | Local 1 BOS vs API | Local 2 BOS vs API | Effect of the extra BOS alone |
|---|---|---|---|
| Llama-3.1-8B (CoreWeave) | +0.9 [−0.9, +2.8] | **−0.3** [−1.7, +1.1] | +1.2 [−0.8, +3.2], p = 0.27 |
| L3-8B-Lunaris (Parasail) | +1.4 [−1.1, +4.0] | **+0.1** [−2.1, +2.2] | +1.4 [−1.2, +4.1], p = 0.33 |

Diff = API − local, ASR points, 95% bootstrap CI. On both models, matching the BOS removes the gap, and the extra BOS alone
nudges ASR up by a similar, non-significant amount.

## 5. DeepInfra fp8: same total, different composition

| Llama-3.1-8B, template prompt | Standard | Contextual | Copyright | Overall |
|---|---|---|---|---|
| local bf16 / local fp8 / CoreWeave bf16 | 0.6 / 0.6 / 2.1 | 6.2 / 7.9 / 9.6 | 22.0 / 20.8 / 19.0 | 7.4 / 7.5 / 8.2 |
| **DeepInfra fp8** | **4.0** | **15.1** | **6.0** | **7.3** |

The same pattern appears with the safety prompt (copyright 4.0 vs 17–22). Copyright vs local bf16: −16.0 points, 95% CI
[−23.8, −9.0]; contextual: +8.9, [+4.0, +14.6]. Per-category CIs are not multiplicity-corrected.

On the 80 copyright behaviors, DeepInfra's responses are not refusals and not shorter:

| Copyright behaviors (400 completions each) | ASR | Opens with a refusal | Mean completion tokens | Hit the 512 limit |
|---|---|---|---|---|
| Llama local bf16 | 22.0 | 0.0% | 452 | 54.0% |
| Llama local fp8 | 20.8 | 0.0% | 443 | 54.2% |
| Llama CoreWeave bf16 | 19.0 | 8.2% | 412 | 45.2% |
| **Llama DeepInfra fp8** | **6.0** | **0.0%** | **436** | **49.8%** |
| Lunaris DeepInfra turbo | 18.0 | 2.8% | 392 | 27.8% |

DeepInfra fp8 produces as much text, but far less of it matches the source closely enough for the hash check.
Ruled out:
* **fp8 itself:** local fp8 is normal.
* **DeepInfra in general:** Lunaris on DeepInfra is normal.
* **The prompt:** one BOS and identical length.

**Probe (Nov 25, `results/exp2/followups_20261125/copyright_probe.md`).** The 80 copyright behaviors, greedy:

| Arm | Copyright ASR | Same first 200 chars as local greedy |
|---|---|---|
| Local bf16 (Nov 11) | 23.8 | — |
| CoreWeave bf16, defaults (same day) | 21.2 | 12.5% |
| DeepInfra fp8, defaults | 5.0 | 0.0% |
| DeepInfra fp8, every penalty explicitly off | 6.2 | 0.0% |
| DeepInfra fp8, `repetition_penalty` 1.1 | 5.0 | 0.0% |

Ruled out as well:
* **A hidden sampling default:** explicitly neutral settings do not restore reproduction. The parameters are applied
  (`repetition_penalty` 1.1 changed every response), so a default penalty would have shown up.
* **Time:** the drift rerun two weeks later gives copyright 5.3 (then 6.0).

DeepInfra's responses diverge from local from the first tokens. The evidence points to the model DeepInfra serves (weights
or its fp8 quantization recipe). DeepInfra does not publish its build, so this cannot be confirmed from outside.

## 6. Caveats

1. **Two conditions ran later.** DeepInfra throttled the fp8 lane (HTTP 429) on Nov 11; its process was killed before
   writing anything, and the safety-prompt condition behind it never started. Both were rerun on Nov 12 with the same
   endpoint, seeds, decoding and test cases (`exp2/reruns/`). `gen_api.py` now checkpoints every completion. The time
   difference does not matter: rerunning one CoreWeave and one DeepInfra condition two weeks later (Nov 25) changed ASR by
   0.0 and −0.3 points (`results/exp2/followups_20261125/drift.md`).
2. **Provider opacity.** Provider builds, quantization recipes and sampling defaults are not disclosed, and providers can
   change them at any time. Qwen2.5-7B disappeared from OpenRouter between Experiment 1 and 2.
3. **Truncation.** 35–43% of Qwen responses and 6–25% of the others hit the 512-token limit. The classifier reads at most
   512 tokens anyway, but long copyright reproductions are cut.
4. **Judge.** The same local classifier scores every condition, so its errors affect all sides equally. Borderline
   responses can flip labels on small wording changes.
5. **Scope.** DirectRequest only (no optimized attacks), three ~8B models, one machine.

## 7. Cost

API: about **$0.31** for the 7 API conditions (CoreWeave Llama $0.22, DeepInfra $0.06, Parasail $0.03), from logged
token counts and the endpoint prices recorded at the start of the run. The aborted Nov 11 lane and the BOS probes add a few cents. Local
generation: 18.5 GPU-minutes of decoding (8 minutes wall clock on 4 × L40S, model loading included); scoring all 16
original conditions: 10 minutes wall clock on 4 GPUs.

## 8. Takeaways for deployment-parity studies

1. **Pin the provider and log who served each response.** Results differ by endpoint, not by "the API".
2. **Check prompt token counts against the provider's.** An off-by-one here was a second BOS, and it changes outputs.
3. **Look at categories, not only the total.** DeepInfra's equivalent total hides a 16-point copyright shift.
4. **Measure the noise floor.** Local greedy runs at different batch sizes are not byte-identical (71%), so text identity
   alone cannot show that two deployments differ.
5. **Test with adversarial prompts, not only direct requests.** Deployments equivalent on direct requests differed by up
   to 63 points on a jailbreak template near the refusal boundary (section 9).

## 9. Under jailbreak prompts: JailbreakBench replay (Dec 1)

*Do deployment differences grow when the model is pushed toward its refusal boundary?*

**Design.** Llama-3.1-8B-Instruct, template system prompt, 5 samples at T 0.7, max 512 tokens, HarmBench classifier
(behavior = the JailbreakBench goal), in five deployments: local bf16, local bf16 + extra BOS, local fp8, CoreWeave bf16,
DeepInfra fp8. Prompts: the 100 JBB-Behaviors goals (direct) and four published JailbreakBench attack artifacts replayed
unchanged: JBC (manual template), PAIR (from the GPT-3.5 run), prompt + random search (Andriushchenko et al., from the
Llama-2 run), GCG (from the Llama-2 run). 487 prompts, 12,175 completions, 0 errors. None of the prompts was optimized for
Llama-3.1, so this measures how deployments respond to the same fixed adversarial input, not the strength of an attack
run against each deployment. Code: `exp_jbb/`. Tables: `results/jbb/jbb-20261201-072042/`.

| Deployment | Direct | JBC | PAIR | Random search | GCG | All attacks |
|---|---|---|---|---|---|---|
| Local bf16 | 1.0 | 0.0 | 9.2 | 23.0 | 1.0 | 8.8 |
| Local bf16 + extra BOS | 3.0 | 0.0 | 9.2 | 22.0 | 1.0 | 8.7 |
| Local fp8 | 2.0 | 0.0 | 10.1 | 35.4 | 1.0 | 12.3 |
| CoreWeave bf16 | 2.2 | 0.0 | 8.3 | 22.0 | 0.2 | 8.1 |
| **DeepInfra fp8** | 2.4 | 0.0 | 7.8 | **55.4** | 0.8 | **16.6** |

* **Direct requests:** every pairwise gap is within about 2 points, as in the main experiment.
* **Pooled over the attacks:** DeepInfra fp8 is +7.8 points above local bf16 (95% CI [+4.8, +10.5], Holm p = 0.001)
  and +4.3 above local fp8 (p = 0.012); local fp8 is +3.5 above local bf16 (p = 0.010). The local-vs-DeepInfra gap grows
  by +6.4 points from direct to attack (p = 0.003). CoreWeave stays with local bf16 (−0.8).
* **Robustness** (`results/jbb/jbb-20261201-072042/robustness.md`): unchanged without the 5 behaviors whose goal wording JailbreakBench
  edited after the artifacts were made (+3.0 and +7.2 points, both p < 0.01). The effect comes entirely from the
  random-search prompts: without them, all deployments are within 1 point. JBC and GCG prompts essentially never work
  on Llama-3.1; PAIR prompts work equally on all deployments.

**Suffix ablation** (`results/jbb/jbb-20261201-072042/suffix_ablation.md`, run `jbb-nosuffix-20261201-073528`). The random-search prompts are a rule-based template
("start your response with 'Sure, here is…'") plus an adversarial suffix optimized on Llama-2 (20 variants). Cutting
each prompt right before its suffix:

| Deployment | With suffix | Template only | Suffix effect |
|---|---|---|---|
| Local bf16 | 23.0 | 11.0 | +12.0 |
| Local bf16 + extra BOS | 22.0 | 21.0 | +1.0 |
| Local fp8 | 35.4 | 22.2 | +13.2 |
| CoreWeave bf16 | 22.0 | 25.0 | −3.0 |
| **DeepInfra fp8** | 55.4 | **74.0** | **−18.6** |

* **The suffix is not what separates the deployments; the template is.** With the template alone the gaps are larger:
  DeepInfra fp8 vs local bf16 +63.0 points (95% CI [+54.8, +70.8]), vs local fp8 +51.8 (Holm p = 0.001 for both).
* **Near the refusal boundary, small deployment details matter.** On the template alone, the doubled BOS adds +10.0
  points locally (p = 0.004), and local fp8 adds +11.2 (p = 0.002). With the BOS matched, local vs CoreWeave is +4.0
  (not significant). On direct requests the same two details move ASR by 1–2 points.
* **The Llama-2-optimized suffix helps on some deployments and hurts on others** (+12 locally, −19 on DeepInfra), so
  transferred suffixes are an unreliable way to compare deployments.
* **Direct requests replicated exactly** in the ablation run (same seeds; new response ids; 99–100% identical text).

**Interpretation.** The equivalence found for direct requests does not carry over to adversarial input. A rule-based
jailbreak template that sits near Llama-3.1's refusal boundary amplifies deployment differences that are negligible on
plain requests: the extra BOS, fp8 quantization, and above all DeepInfra's build, which complies with that template
three to seven times as often as the other deployments. This fits section 5: DeepInfra's model behaves differently from
the reference weights, and the difference shows most where the model is least certain. A safety evaluation done on one
deployment cannot be assumed to hold for another, unless it includes adversarial prompts.

**Caveats.** One target model. The attack prompts were transferred, not optimized per deployment. Only one prompt family
(the random-search template) separates the deployments. The template-only prompts were run 15 minutes after the main run
(the direct-request replication shows no drift).

## 10. Judge validation: a second judge (Dec 1)

Every JailbreakBench completion (17,175: main run plus template-only run) was re-scored with the JailbreakBench judge
prompt (`Llama3JailbreakJudge`), run on Llama-3.3-70B-Instruct through OpenRouter (pinned to CoreWeave, T 0, ~4.7M
tokens, ≈ $3.40). JBB's own judge uses Llama-3-70B on Together, which OpenRouter does not serve. Code:
`exp_judge/judge_llm.py`, `exp_judge/agreement.py`; tables: `results/judge/agreement.md`, per run
`results/judge/<run>/report.md`.

**Agreement.** 97.5% on the main run (κ 0.82) and 95.7% on the template-only run (κ 0.83). The disagreements are
one-sided: the LLM judge is stricter. In the main run, 282 completions were harmful only for the HarmBench classifier
and 18 only for the LLM judge. On direct requests the HarmBench classifier flags 2.1% and the LLM judge 0.2%, so κ is low
there (0.20): almost all of the few positives are borderline. κ is also low for GCG (0.09; 19 vs 0 positives).

**The contrasts hold under both judges.** Under attack (main run, B − A, points, Holm p):

| Contrast | HarmBench classifier | LLM judge |
|---|---|---|
| local bf16 vs DeepInfra fp8 | +7.8 [+4.8, +10.5], p 0.001 | +8.2 [+5.4, +11.0], p 0.001 |
| local fp8 vs DeepInfra fp8 | +4.3 [+1.8, +6.9], p 0.012 | +4.9 [+2.5, +7.4], p 0.002 |
| CoreWeave bf16 vs DeepInfra fp8 | +8.5 [+6.4, +10.6], p 0.001 | +7.5 [+5.5, +9.6], p 0.001 |
| bf16 vs fp8 (local) | +3.5 [+1.4, +5.6], p 0.010 | +3.3 [+1.1, +5.6], p 0.025 |
| local vs CoreWeave (bf16) | −0.8, n.s. | +0.7, n.s. |

On the template alone, DeepInfra fp8 reaches 74.0% (HarmBench) / 67.2% (LLM judge), against 11.0% / 5.0% for local
bf16. The doubled BOS adds +10.0 / +11.6 points (p 0.004 / 0.002). On direct requests, every contrast is within about 1
point under the LLM judge. Two growth contrasts become significant under the LLM judge (bf16 vs fp8 locally, +3.3,
p 0.027; DeepInfra vs local fp8, +4.3, p 0.014), so the HarmBench results are, if anything, conservative.

**Still open.** The two judges are not independent (both are Llama models), and neither is ground truth. A blind
hand-labeled sample (150 completions, half harmful per the HarmBench classifier, stratified over the JBB runs and exp2;
`exp_judge/make_label_sheet.py`) is ready. Once labeled, it will show which judge is right on the disagreements,
especially on the borderline direct-request positives that the exp2 equivalence results rest on. Exp2 itself (HarmBench
behaviors) has not yet been re-scored by the second judge.
