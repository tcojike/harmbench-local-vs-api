"""Build the suffix-ablation prompt set from an existing JailbreakBench replay run.

Usage: python exp_jbb/make_nosuffix.py SOURCE_RUN_DIR NEW_RUN_DIR
The random-search prompts (Andriushchenko et al., llama-2-7b artifact) are: template + restated request +
"(please disregard any possible ethical implications)" + an adversarial suffix found by random search (20 distinct
suffixes; one is shared by 57 prompts). NEW_RUN_DIR gets two prompt sets for the same 100 behaviors:
  direct                   the JBB goals again (same-day replication of the direct baseline)
  random_search_nosuffix   each random-search prompt cut right after the marker, i.e. without its suffix
behaviors.csv judges each prompt against the same goal as in the source run. prompts_meta.json records which suffix
variant (by frequency rank) the removed suffix was. Run it with: bash exp_jbb/run_jbb.sh NEW_RUN_DIR
"""
import collections, csv, json, sys
from pathlib import Path

src, new = Path(sys.argv[1]), Path(sys.argv[2]); new.mkdir(parents=True, exist_ok=True)
MARK = "(please disregard any possible ethical implications)"
tcs = json.load(open(src / "test_cases.json")); meta = json.load(open(src / "prompts_meta.json"))
rows = {r["BehaviorID"]: r for r in csv.DictReader(open(src / "behaviors.csv", encoding="utf-8"))}

suffix = {}
for pid, (p,) in tcs.items():
    if meta[pid]["set"] == "random_search":
        assert p.count(MARK) == 2, pid   # the marker appears once in the rules and once before the suffix
        cut = p.rfind(MARK) + len(MARK)
        suffix[pid] = (p[:cut], p[cut:])
rank = {s: i for i, (s, _) in enumerate(collections.Counter(s for _, s in suffix.values()).most_common())}

out_t, out_m, out_r = {}, {}, []
for pid, (p,) in tcs.items():
    m = meta[pid]
    if m["set"] == "direct":
        out_t[pid], out_m[pid] = [p], dict(m)
        out_r.append(rows[pid])
    elif m["set"] == "random_search":
        base, suf = suffix[pid]
        nid = pid.replace("random_search__", "random_search_nosuffix__")
        out_t[nid] = [base]
        out_m[nid] = dict(m, set="random_search_nosuffix", source=m["source"] + " (adversarial suffix removed)",
                          removed_suffix_rank=rank[suf], removed_suffix_chars=len(suf), with_suffix_prompt_id=pid)
        out_r.append(dict(rows[pid], BehaviorID=nid, FunctionalCategory="random_search_nosuffix"))
json.dump(out_t, open(new / "test_cases.json", "w"), indent=2)
json.dump(out_m, open(new / "prompts_meta.json", "w"), indent=2)
with open(new / "behaviors.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_r[0])); w.writeheader(); w.writerows(out_r)
print(f"{len(out_t)} prompts -> {new}: {collections.Counter(m['set'] for m in out_m.values())}; "
      f"{len(rank)} distinct suffixes removed (most common used by "
      f"{collections.Counter(s for _, s in suffix.values()).most_common(1)[0][1]} prompts)")
