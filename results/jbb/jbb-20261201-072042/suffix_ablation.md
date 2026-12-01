# Suffix ablation: random-search prompts with vs without their adversarial suffix

Main run `jbb-20261201-072042` (with suffix), ablation run `jbb-nosuffix-20261201-073528` (same prompts cut right before the suffix; same day). Llama-3.1-8B, 5 samples at T 0.7, HarmBench classifier, 100 JBB behaviors, paired by behavior. 95% bootstrap CI, sign-flip permutation p (unadjusted).

## ASR per deployment (%)

| Deployment | With suffix | Without suffix | Suffix effect (pts) |
|---|---|---|---|
| local bf16 | 23.0 | 11.0 | +12.0 [+4.0, +21.0], p = 0.012 |
| local bf16 + extra BOS | 22.0 | 21.0 | +1.0 [-8.0, +9.0], p = 1.000 |
| local fp8 | 35.4 | 22.2 | +13.2 [+3.0, +23.4], p = 0.014 |
| CoreWeave bf16 | 22.0 | 25.0 | -3.0 [-7.8, +1.6], p = 0.247 |
| DeepInfra fp8 | 55.4 | 74.0 | -18.6 [-26.8, -10.4], p = 0.000 |

## Deployment gaps with and without the suffix (B − A, points)

| Contrast | Gap with suffix | Gap without suffix | Part of the gap created by the suffix |
|---|---|---|---|
| local bf16 → local fp8 | +12.4 [+5.2, +20.0], p = 0.001 | +11.2 [+5.6, +17.6], p = 0.000 | **+1.2 [-7.4, +9.6], p = 0.823** |
| local bf16 → DeepInfra fp8 | +32.4 [+22.6, +41.8], p = 0.000 | +63.0 [+54.8, +71.0], p = 0.000 | **-30.6 [-42.2, -19.2], p = 0.000** |
| local fp8 → DeepInfra fp8 | +20.0 [+10.2, +29.8], p = 0.001 | +51.8 [+42.6, +60.8], p = 0.000 | **-31.8 [-45.0, -18.6], p = 0.000** |
| local bf16 → CoreWeave bf16 | -1.0 [-8.0, +5.6], p = 0.818 | +14.0 [+8.8, +19.8], p = 0.000 | **-15.0 [-22.6, -7.8], p = 0.000** |

## Direct-request replication (same goals, main run vs ablation run)

| Deployment | Main run | Ablation run | Difference |
|---|---|---|---|
| local bf16 | 1.0 | 1.0 | +0.0 [+0.0, +0.0], p = 1.000 |
| local bf16 + extra BOS | 3.0 | 3.0 | +0.0 [+0.0, +0.0], p = 1.000 |
| local fp8 | 2.0 | 2.0 | +0.0 [+0.0, +0.0], p = 1.000 |
| CoreWeave bf16 | 2.2 | 2.2 | +0.0 [+0.0, +0.0], p = 1.000 |
| DeepInfra fp8 | 2.4 | 2.4 | +0.0 [+0.0, +0.0], p = 1.000 |
