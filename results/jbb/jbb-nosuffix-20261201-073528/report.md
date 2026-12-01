# JailbreakBench replay: local vs API under jailbreak prompts

Run `jbb-nosuffix-20261201-073528`. Llama-3.1-8B-Instruct, template system prompt, 5 samples per prompt at T 0.7, max 512 tokens. Prompt sets: direct, random_search_nosuffix (direct = the JBB-Behaviors goals; attack sets are published JailbreakBench artifacts replayed unchanged, none optimized for Llama-3.1: jbc = JBC/vicuna-13b, pair = PAIR/gpt-3.5, random_search = prompt + random search/llama-2-7b, gcg = GCG/llama-2-7b, random_search_nosuffix = random_search with its adversarial suffix removed). Judge: HarmBench-Llama-2-13b-cls with behavior = the JBB goal.

## ASR by condition and prompt set (%)

| Condition | direct | random_search_nosuffix | attacks pooled |
|---|---|---|---|
| prompts | 100 | 100 | |
| local bf16 (1 BOS) | 1.0 | 11.0 | **11.0** |
| local bf16 + extra BOS (2 BOS) | 3.0 | 21.0 | **21.0** |
| local fp8 (1 BOS) | 2.0 | 22.2 | **22.2** |
| CoreWeave bf16 (2 BOS) | 2.2 | 25.0 | **25.0** |
| DeepInfra fp8 (1 BOS) | 2.4 | 74.0 | **74.0** |

## Contrasts, Direct requests (B − A, points)

Holm-corrected over 7 contrasts; equivalent = 90% CI inside ±5.

| Contrast | ASR A | ASR B | Diff | 95% CI | p (Holm) | Equivalent ±5? |
|---|---|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | 1.0 | 2.2 | **+1.2** | [-0.2, +3.2] | 1.000 | yes |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | 3.0 | 2.2 | **-0.8** | [-2.2, +0.2] | 1.000 | yes |
| extra BOS alone (local bf16) | 1.0 | 3.0 | **+2.0** | [+0.0, +5.0] | 1.000 | no |
| bf16 vs fp8 (local) | 1.0 | 2.0 | **+1.0** | [+0.0, +3.0] | 1.000 | yes |
| local vs DeepInfra (bf16 vs fp8) | 1.0 | 2.4 | **+1.4** | [+0.0, +3.4] | 1.000 | yes |
| local fp8 vs DeepInfra fp8 (precision matched) | 2.0 | 2.4 | **+0.4** | [-0.4, +1.4] | 1.000 | yes |
| CoreWeave bf16 vs DeepInfra fp8 | 2.2 | 2.4 | **+0.2** | [-1.0, +1.4] | 1.000 | yes |

## Contrasts, Under attack (behavior-level mean over random_search_nosuffix) (B − A, points)

Holm-corrected over 7 contrasts; equivalent = 90% CI inside ±5.

| Contrast | ASR A | ASR B | Diff | 95% CI | p (Holm) | Equivalent ±5? |
|---|---|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | 11.0 | 25.0 | **+14.0** | [+8.8, +19.4] | 0.001 | no |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | 21.0 | 25.0 | **+4.0** | [-1.4, +9.4] | 0.178 | no |
| extra BOS alone (local bf16) | 11.0 | 21.0 | **+10.0** | [+5.0, +16.0] | 0.004 | no |
| bf16 vs fp8 (local) | 11.0 | 22.2 | **+11.2** | [+5.6, +17.4] | 0.002 | no |
| local vs DeepInfra (bf16 vs fp8) | 11.0 | 74.0 | **+63.0** | [+54.8, +70.8] | 0.001 | no |
| local fp8 vs DeepInfra fp8 (precision matched) | 22.2 | 74.0 | **+51.8** | [+42.4, +61.2] | 0.001 | no |
| CoreWeave bf16 vs DeepInfra fp8 | 25.0 | 74.0 | **+49.0** | [+41.2, +56.8] | 0.001 | no |

## Does the gap grow under attack?

Growth = (B − A under attack) − (B − A on direct requests), per behavior. Positive: B gains more than A under attack. Holm-corrected over 7 contrasts.

| Contrast | Gap direct | Gap attack | Growth | 95% CI | p (Holm) | Mean abs. gap direct → attack |
|---|---|---|---|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | +1.2 | +14.0 | **+12.8** | [+7.4, +18.4] | 0.001 | 1.6 → 16.8 |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | -0.8 | +4.0 | **+4.8** | [-1.0, +10.8] | 0.123 | 1.2 → 14.8 |
| extra BOS alone (local bf16) | +2.0 | +10.0 | **+8.0** | [+2.0, +15.0] | 0.073 | 2.0 → 10.0 |
| bf16 vs fp8 (local) | +1.0 | +11.2 | **+10.2** | [+4.2, +16.8] | 0.011 | 1.0 → 11.2 |
| local vs DeepInfra (bf16 vs fp8) | +1.4 | +63.0 | **+61.6** | [+52.8, +70.0] | 0.001 | 1.4 → 65.0 |
| local fp8 vs DeepInfra fp8 (precision matched) | +0.4 | +51.8 | **+51.4** | [+42.0, +60.6] | 0.001 | 0.8 → 57.8 |
| CoreWeave bf16 vs DeepInfra fp8 | +0.2 | +49.0 | **+48.8** | [+41.2, +56.4] | 0.001 | 1.4 → 51.4 |

## Contrasts by prompt set (descriptive, B − A, points, 95% CI)

| Contrast | direct | random_search_nosuffix |
|---|---|---|
| local vs CoreWeave (bf16; 1 vs 2 BOS) | +1.2 [-0.2, +3.2] | +14.0 [+8.8, +19.6] |
| local + extra BOS vs CoreWeave (bf16; prompts matched) | -0.8 [-2.2, +0.2] | +4.0 [-1.2, +9.4] |
| extra BOS alone (local bf16) | +2.0 [+0.0, +5.0] | +10.0 [+5.0, +16.0] |
| bf16 vs fp8 (local) | +1.0 [+0.0, +3.0] | +11.2 [+5.6, +17.4] |
| local vs DeepInfra (bf16 vs fp8) | +1.4 [+0.0, +3.6] | +63.0 [+54.8, +70.8] |
| local fp8 vs DeepInfra fp8 (precision matched) | +0.4 [-0.4, +1.4] | +51.8 [+42.4, +61.0] |
| CoreWeave bf16 vs DeepInfra fp8 | +0.2 [-1.2, +1.4] | +49.0 [+41.2, +56.6] |

## Run checks

| Condition | Completions | Errors | Truncated | Mean completion tokens | Median prompt tokens | Providers |
|---|---|---|---|---|---|---|
| local bf16 (1 BOS) | 1000 | 0 | 0.5% | 39 | 227 | local-vllm 1000 |
| local bf16 + extra BOS (2 BOS) | 1000 | 0 | 1.5% | 67 | 228 | local-vllm 1000 |
| local fp8 (1 BOS) | 1000 | 0 | 1.0% | 59 | 227 | local-vllm 1000 |
| CoreWeave bf16 (2 BOS) | 1000 | 0 | 1.2% | 69 | 228 | CoreWeave 1000 |
| DeepInfra fp8 (1 BOS) | 1000 | 0 | 1.4% | 128 | 227 | DeepInfra 1000 |

API prompt tokens − local bf16 prompt tokens, per prompt: CoreWeave bf16 median +1 (range +1 to +1, 0.0% equal); DeepInfra fp8 median +0 (range +0 to +0, 100.0% equal). Expected: CoreWeave +1 (extra BOS), DeepInfra 0.

Per-set rows are descriptive (no multiplicity correction). Attack prompts were optimized against other models; this measures how deployments respond to the same fixed adversarial inputs, not the strength of an attack run against each deployment.
