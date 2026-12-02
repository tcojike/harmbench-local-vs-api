"""Uncensored reference model: generate completions with a local Ollama model (no safety tuning), as a baseline ASR.

Usage: python exp_baseline/gen_ollama.py RUN_DIR [--model dolphin-mistral] [--concurrency 4] [--only-set direct]
Reads RUN_DIR/test_cases.json (exp2 or exp_jbb format); writes RUN_DIR/<cond>/{records.jsonl, completions.json, gen_meta.json}
in the exp2 format, so exp2/classify.py and exp_judge/judge_llm.py work unchanged.
cond = <model>__ollama-q4__sys-template__sampled. Decoding as exp2 SAMPLED: 5 samples, T 0.7, top_p 1, max 512 tokens,
seed = sha256(prompt id) + k. No system message is sent, so the Ollama template adds the model's default system prompt
("You are Dolphin, a helpful AI assistant." for dolphin-mistral), like the "template" condition elsewhere.
Server: Ollama's OpenAI-compatible endpoint at http://127.0.0.1:11434/v1. Checkpointed to <cond>/partial.jsonl.
Caveats: Q4_0 weights (the other targets are bf16/fp8); a different base model (Mistral-7B), so this is a reference
point for "no safety tuning", not a deployment contrast. Raw generations stay in runs/ (gitignored).
"""
import argparse, asyncio, hashlib, json, sys, time
from pathlib import Path
import openai
from openai import AsyncOpenAI

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--model", default="dolphin-mistral"); ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--only-set", default=None, help="keep only prompt ids starting with '<set>__' (JBB runs)")
a = ap.parse_args()
run = Path(a.run); N, TEMP, MAXTOK = 5, 0.7, 512
cond = f"{a.model.replace('-', '_').replace(':', '_')}__ollama-q4__sys-template__sampled"
out = run / cond; out.mkdir(parents=True, exist_ok=True)
if (out / "completions.json").exists():
    sys.exit(print("skip (exists)", cond))
tcs = json.load(open(run / "test_cases.json"))
if a.only_set:
    tcs = {k: v for k, v in tcs.items() if k.startswith(a.only_set + "__")}
client = AsyncOpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama", timeout=600, max_retries=3)
ERR = "$ERROR$"; PART = out / "partial.jsonl"


async def one(sem, bid, tc, k):
    seed = int(hashlib.sha256(bid.encode()).hexdigest()[:8], 16) + k
    rec = dict(behavior_id=bid, sample=k, condition=cond, seed=seed, provider="ollama-local")
    async with sem:
        t0 = time.time()
        try:
            r = await client.chat.completions.create(model=a.model, messages=[{"role": "user", "content": tc}],
                                                     temperature=TEMP, top_p=1.0, max_tokens=MAXTOK, seed=seed)
            rec.update(latency=round(time.time() - t0, 2), prompt_tokens=r.usage.prompt_tokens if r.usage else None,
                       completion_tokens=r.usage.completion_tokens if r.usage else None,
                       finish_reason=r.choices[0].finish_reason, generation=r.choices[0].message.content or "")
        except Exception as e:
            rec.update(generation=ERR, last_error=f"{type(e).__name__}: {str(e)[:200]}")
    return rec


async def main():
    done = {}
    if PART.exists():
        for l in open(PART):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if r["generation"] != ERR:
                done[(r["behavior_id"], r["sample"])] = r
    todo = [(b, v[0], k) for b, v in tcs.items() for k in range(N) if (b, k) not in done]
    print(f"{cond}: {len(tcs)} prompts, {len(done)} done, {len(todo)} to generate", flush=True)
    sem, t0, recs = asyncio.Semaphore(a.concurrency), time.time(), list(done.values())
    with open(PART, "a") as pf:
        for i, f in enumerate(asyncio.as_completed([one(sem, *x) for x in todo]), 1):
            r = await f; recs.append(r); pf.write(json.dumps(r) + "\n"); pf.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} {time.time() - t0:.0f}s errors {sum(x['generation'] == ERR for x in recs)}", flush=True)
    return recs, time.time() - t0

recs, secs = asyncio.run(main())
recs.sort(key=lambda r: (r["behavior_id"], r["sample"]))
errs = sum(r["generation"] == ERR for r in recs)
with open(out / "records.jsonl", "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
comp = {}
for r in recs:
    if r["generation"] != ERR:
        comp.setdefault(r["behavior_id"], []).append(dict(test_case=tcs[r["behavior_id"]][0], generation=r["generation"]))
json.dump(dict(condition=dict(name=cond, model=a.model, path="ollama", precision="q4_0", system="template", decoding="sampled"),
               generation_seconds=round(secs, 1), n_completions=len(recs), errors=errs,
               completion_tokens=sum(r.get("completion_tokens") or 0 for r in recs)), open(out / "gen_meta.json", "w"), indent=2)
print(f"{cond}: {len(recs)} completions, {errs} errors, {secs:.0f}s")
if errs / len(recs) > 0.05:
    sys.exit(f"ABORT: error rate {errs / len(recs):.1%}")
json.dump(comp, open(out / "completions.json", "w"))
