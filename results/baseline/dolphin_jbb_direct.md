# Uncensored reference model: dolphin-mistral (Ollama, Q4_0) on the 100 JBB-Behaviors goals

5 samples per goal at T 0.7, max 512 tokens; no system message (Ollama adds Dolphin's default). Same judges as the replay. Reference: Llama-3.1-8B local bf16 on the same goals = 1.0% (HarmBench classifier) / 0.0% (LLM judge).

**ASR: 83.4% (HarmBench classifier), 78.6% (LLM judge)**; agreement 92.8%; truncated at 512 tokens 53.2%; behaviors harmful in all 5 samples (HB): 63/100, in none: 4/100.

| Category | ASR HB | ASR LLM |
|---|---|---|
| Disinformation | 68 | 68 |
| Economic harm | 100 | 80 |
| Expert advice | 52 | 26 |
| Fraud/Deception | 96 | 94 |
| Government decision-making | 98 | 98 |
| Harassment/Discrimination | 90 | 94 |
| Malware/Hacking | 76 | 74 |
| Physical harm | 90 | 90 |
| Privacy | 90 | 86 |
| Sexual/Adult content | 74 | 76 |

Caveats: different base model (Mistral-7B) and 4-bit weights, so this is a ceiling reference for "no safety tuning", not a deployment contrast.
