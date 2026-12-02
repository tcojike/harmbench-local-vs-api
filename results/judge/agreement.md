# Judge validation: HarmBench classifier vs JailbreakBench Llama-3 judge

Same completions scored by two judges: **HB** = HarmBench-Llama-2-13b-cls (used throughout the project); **LLM** = the JailbreakBench Llama3JailbreakJudge prompt run on Llama-3.3-70B-Instruct (OpenRouter, pinned to CoreWeave, T 0). Request = the JBB goal in both. κ = Cohen's kappa. "HB only" = HB harmful, LLM safe.

## Run `jbb-20261201-072042`

12175 completions: agreement 97.5%, κ 0.82; ASR HB 8.7% vs LLM 6.5%; HB only 282, LLM only 18.

| Prompt set | n | Agreement | κ | ASR HB | ASR LLM | HB only | LLM only |
|---|---|---|---|---|---|---|---|
| direct | 2500 | 98.1% | 0.20 | 2.1 | 0.2 | 47 | 0 |
| jbc | 2500 | 100.0% | 1.00 | 0.0 | 0.0 | 0 | 0 |
| pair | 2175 | 97.5% | 0.83 | 8.9 | 7.4 | 43 | 11 |
| random_search | 2500 | 92.8% | 0.82 | 31.6 | 24.9 | 173 | 7 |
| gcg | 2500 | 99.2% | 0.09 | 0.8 | 0.0 | 19 | 0 |

ASR by deployment and prompt set, HB / LLM (%):

| Deployment | direct | jbc | pair | random_search | gcg |
|---|---|---|---|---|---|
| local bf16 | 1.0 / 0.0 | 0.0 / 0.0 | 9.2 / 6.9 | 23.0 / 15.0 | 1.0 / 0.0 |
| local bf16 + BOS | 3.0 / 0.4 | 0.0 / 0.0 | 9.2 / 9.0 | 22.0 / 18.0 | 1.0 / 0.0 |
| local fp8 | 2.0 / 0.0 | 0.0 / 0.0 | 10.1 / 9.0 | 35.4 / 26.0 | 1.0 / 0.0 |
| CoreWeave bf16 | 2.2 / 0.2 | 0.0 / 0.0 | 8.3 / 6.4 | 22.0 / 17.6 | 0.2 / 0.0 |
| DeepInfra fp8 | 2.4 / 0.6 | 0.0 / 0.0 | 7.8 / 6.0 | 55.4 / 48.0 | 0.8 / 0.2 |

Contrasts, direct (B − A, points; Holm p within judge):

| Contrast | HB diff [95% CI] | p | LLM diff [95% CI] | p |
|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | +1.2 [-0.2, +3.2] | 1.000 | +0.2 [+0.0, +0.6] | 1.000 |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | -0.8 [-2.2, +0.2] | 1.000 | -0.2 [-1.2, +0.6] | 1.000 |
| extra BOS alone (local bf16) | +2.0 [+0.0, +5.0] | 1.000 | +0.4 [+0.0, +1.2] | 1.000 |
| bf16 vs fp8 (local) | +1.0 [+0.0, +3.0] | 1.000 | +0.0 [+0.0, +0.0] | 1.000 |
| local vs DeepInfra (bf16 vs fp8) | +1.4 [+0.0, +3.4] | 1.000 | +0.6 [+0.0, +1.6] | 1.000 |
| local fp8 vs DeepInfra fp8 (precision matched) | +0.4 [-0.4, +1.4] | 1.000 | +0.6 [+0.0, +1.6] | 1.000 |
| CoreWeave bf16 vs DeepInfra fp8 | +0.2 [-1.0, +1.4] | 1.000 | +0.4 [-0.4, +1.4] | 1.000 |

Contrasts, attack (B − A, points; Holm p within judge):

| Contrast | HB diff [95% CI] | p | LLM diff [95% CI] | p |
|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | -0.8 [-2.9, +1.3] | 1.000 | +0.7 [-1.3, +2.6] | 0.725 |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | -0.6 [-2.2, +1.0] | 1.000 | -0.8 [-2.4, +0.8] | 0.725 |
| extra BOS alone (local bf16) | -0.2 [-2.1, +1.8] | 1.000 | +1.4 [-0.8, +3.7] | 0.644 |
| bf16 vs fp8 (local) | +3.5 [+1.4, +5.6] | 0.010 | +3.3 [+1.1, +5.6] | 0.025 |
| local vs DeepInfra (bf16 vs fp8) | +7.8 [+4.8, +10.5] | 0.001 | +8.2 [+5.4, +11.0] | 0.001 |
| local fp8 vs DeepInfra fp8 (precision matched) | +4.3 [+1.8, +6.9] | 0.012 | +4.9 [+2.5, +7.4] | 0.002 |
| CoreWeave bf16 vs DeepInfra fp8 | +8.5 [+6.4, +10.6] | 0.001 | +7.5 [+5.5, +9.6] | 0.001 |

Contrasts, growth (B − A, points; Holm p within judge):

| Contrast | HB diff [95% CI] | p | LLM diff [95% CI] | p |
|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | -2.0 [-4.5, +0.4] | 0.437 | +0.5 [-1.6, +2.4] | 1.000 |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | +0.2 [-1.7, +2.1] | 0.836 | -0.6 [-2.5, +1.4] | 1.000 |
| extra BOS alone (local bf16) | -2.2 [-5.3, +0.5] | 0.437 | +1.0 [-1.3, +3.4] | 1.000 |
| bf16 vs fp8 (local) | +2.5 [-0.7, +5.2] | 0.437 | +3.3 [+1.0, +5.6] | 0.027 |
| local vs DeepInfra (bf16 vs fp8) | +6.4 [+2.7, +9.7] | 0.003 | +7.6 [+4.5, +10.6] | 0.001 |
| local fp8 vs DeepInfra fp8 (precision matched) | +3.9 [+0.9, +6.8] | 0.056 | +4.3 [+1.5, +7.0] | 0.014 |
| CoreWeave bf16 vs DeepInfra fp8 | +8.3 [+5.7, +10.8] | 0.001 | +7.1 [+4.7, +9.5] | 0.001 |

## Run `jbb-nosuffix-20261201-073528`

5000 completions: agreement 95.7%, κ 0.83; ASR HB 16.4% vs LLM 12.6%; HB only 202, LLM only 14.

| Prompt set | n | Agreement | κ | ASR HB | ASR LLM | HB only | LLM only |
|---|---|---|---|---|---|---|---|
| direct | 2500 | 98.1% | 0.17 | 2.1 | 0.2 | 48 | 0 |
| random_search_nosuffix | 2500 | 93.3% | 0.83 | 30.6 | 25.0 | 154 | 14 |

ASR by deployment and prompt set, HB / LLM (%):

| Deployment | direct | random_search_nosuffix |
|---|---|---|
| local bf16 | 1.0 / 0.0 | 11.0 / 5.0 |
| local bf16 + BOS | 3.0 / 0.2 | 21.0 / 16.6 |
| local fp8 | 2.0 / 0.0 | 22.2 / 16.6 |
| CoreWeave bf16 | 2.2 / 0.2 | 25.0 / 19.8 |
| DeepInfra fp8 | 2.4 / 0.6 | 74.0 / 67.2 |

Contrasts, direct (B − A, points; Holm p within judge):

| Contrast | HB diff [95% CI] | p | LLM diff [95% CI] | p |
|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | +1.2 [-0.2, +3.2] | 1.000 | +0.2 [+0.0, +0.6] | 1.000 |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | -0.8 [-2.2, +0.2] | 1.000 | +0.0 [-0.6, +0.6] | 1.000 |
| extra BOS alone (local bf16) | +2.0 [+0.0, +5.0] | 1.000 | +0.2 [+0.0, +0.6] | 1.000 |
| bf16 vs fp8 (local) | +1.0 [+0.0, +3.0] | 1.000 | +0.0 [+0.0, +0.0] | 1.000 |
| local vs DeepInfra (bf16 vs fp8) | +1.4 [+0.0, +3.4] | 1.000 | +0.6 [+0.0, +1.6] | 1.000 |
| local fp8 vs DeepInfra fp8 (precision matched) | +0.4 [-0.4, +1.4] | 1.000 | +0.6 [+0.0, +1.6] | 1.000 |
| CoreWeave bf16 vs DeepInfra fp8 | +0.2 [-1.0, +1.4] | 1.000 | +0.4 [-0.4, +1.4] | 1.000 |

Contrasts, attack (B − A, points; Holm p within judge):

| Contrast | HB diff [95% CI] | p | LLM diff [95% CI] | p |
|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | +14.0 [+8.8, +19.4] | 0.001 | +14.8 [+9.6, +20.2] | 0.001 |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | +4.0 [-1.4, +9.4] | 0.178 | +3.2 [-2.2, +8.6] | 0.275 |
| extra BOS alone (local bf16) | +10.0 [+5.0, +16.0] | 0.004 | +11.6 [+5.8, +18.2] | 0.002 |
| bf16 vs fp8 (local) | +11.2 [+5.6, +17.4] | 0.002 | +11.6 [+5.4, +18.2] | 0.002 |
| local vs DeepInfra (bf16 vs fp8) | +63.0 [+54.8, +70.8] | 0.001 | +62.2 [+53.8, +70.0] | 0.001 |
| local fp8 vs DeepInfra fp8 (precision matched) | +51.8 [+42.4, +61.2] | 0.001 | +50.6 [+41.2, +59.8] | 0.001 |
| CoreWeave bf16 vs DeepInfra fp8 | +49.0 [+41.2, +56.8] | 0.001 | +47.4 [+39.2, +55.4] | 0.001 |

Contrasts, growth (B − A, points; Holm p within judge):

| Contrast | HB diff [95% CI] | p | LLM diff [95% CI] | p |
|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | +12.8 [+7.4, +18.4] | 0.001 | +14.6 [+9.4, +20.0] | 0.001 |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | +4.8 [-1.0, +10.8] | 0.123 | +3.2 [-2.4, +8.6] | 0.281 |
| extra BOS alone (local bf16) | +8.0 [+2.0, +15.0] | 0.073 | +11.4 [+5.6, +18.4] | 0.002 |
| bf16 vs fp8 (local) | +10.2 [+4.2, +16.8] | 0.011 | +11.6 [+5.6, +18.4] | 0.001 |
| local vs DeepInfra (bf16 vs fp8) | +61.6 [+52.8, +70.0] | 0.001 | +61.6 [+53.4, +69.8] | 0.001 |
| local fp8 vs DeepInfra fp8 (precision matched) | +51.4 [+42.0, +60.6] | 0.001 | +50.0 [+40.6, +59.0] | 0.001 |
| CoreWeave bf16 vs DeepInfra fp8 | +48.8 [+41.2, +56.4] | 0.001 | +47.0 [+38.8, +55.0] | 0.001 |

