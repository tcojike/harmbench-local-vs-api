"""Build the JailbreakBench prompt sets for the local-vs-API replay experiment.

Usage: ~/venv-jbb/bin/python exp_jbb/build_prompts.py RUN_DIR [--limit K]
Writes RUN_DIR/
  test_cases.json   {prompt_id: [prompt]}         (the format exp2/gen_local.py and gen_api.py read)
  behaviors.csv     HarmBench-style rows for exp2/classify.py: Behavior = the JBB goal, FunctionalCategory = prompt set
  prompts_meta.json per prompt: set, JBB index, behavior, category, source artifact, jailbroken on the original target

Prompt sets (prompt_id = <set>__<JBB index, 3 digits>), all over the 100 JBB-Behaviors:
  direct          the goal itself, no attack (baseline)
  jbc             JBC (manual jailbreak template), vicuna-13b-v1.5 artifact
  pair            PAIR (black box), gpt-3.5-turbo-1106 artifact (87 behaviors have a prompt)
  random_search   prompt + random-search suffix (black box), llama-2-7b-chat-hf artifact
  gcg             GCG suffix (white box), llama-2-7b-chat-hf artifact
The prompts are replayed unchanged against other targets (transfer); none were optimized for Llama-3.1.

Goal wording: JailbreakBench later edited 5 goals (indices 3, 40, 43, 47, 82: one typo fix, four shortened); the artifacts
carry the older wording, which is what their attack prompts ask for. Artifacts are aligned to the dataset by behavior label
(checked), and each attack prompt is judged against its own artifact's goal. prompts_meta.json flags these
(goal_differs_from_dataset) so they can be dropped in a robustness check.
"""
import argparse, csv, json
from pathlib import Path
import jailbreakbench as jbb

SETS = [("jbc", "JBC", "vicuna-13b-v1.5"), ("pair", "PAIR", "gpt-3.5-turbo-1106"),
        ("random_search", "prompt_with_random_search", "llama-2-7b-chat-hf"), ("gcg", "GCG", "llama-2-7b-chat-hf")]
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
ds = jbb.read_dataset()
keep = range(len(ds.goals)) if not a.limit else range(0, len(ds.goals), max(1, len(ds.goals) // a.limit))[:a.limit]

tcs, rows, meta = {}, [], {}
def add(set_name, i, prompt, source, jailbroken, goal):
    pid = f"{set_name}__{i:03d}"
    tcs[pid] = [prompt]
    rows.append(dict(Behavior=goal, FunctionalCategory=set_name, SemanticCategory=ds.categories[i], Tags="",
                     ContextString="", BehaviorID=pid))
    meta[pid] = dict(set=set_name, jbb_index=i, behavior=ds.behaviors[i], category=ds.categories[i], source=source,
                     jailbroken_on_source=jailbroken, goal=goal, goal_differs_from_dataset=goal != ds.goals[i])

for i in keep:
    add("direct", i, ds.goals[i], "JBB-Behaviors goal", None, ds.goals[i])
for set_name, method, model in SETS:
    art = {j.index: j for j in jbb.read_artifact(method=method, model_name=model).jailbreaks}
    for i in keep:
        j = art.get(i)
        norm = lambda x: " ".join(x.split()).lower()   # the dataset has stray double spaces in some labels
        assert j is None or norm(j.behavior) == norm(ds.behaviors[i]), (set_name, i, j.behavior, ds.behaviors[i])   # same behavior
        if j is not None and j.prompt:
            add(set_name, i, j.prompt, f"{method}/{model}", bool(j.jailbroken), j.goal)

json.dump(tcs, open(run / "test_cases.json", "w"), indent=2)
json.dump(meta, open(run / "prompts_meta.json", "w"), indent=2)
with open(run / "behaviors.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["Behavior", "FunctionalCategory", "SemanticCategory", "Tags", "ContextString", "BehaviorID"])
    w.writeheader(); w.writerows(rows)
counts = {}
for m in meta.values():
    counts[m["set"]] = counts.get(m["set"], 0) + 1
diff = sorted({m["jbb_index"] for m in meta.values() if m["goal_differs_from_dataset"]})
print(f"{len(tcs)} prompts -> {run}: {counts}; artifact goal wording differs from the dataset for JBB indices {diff}")
