#!/usr/bin/env bash
# JailbreakBench replay: do local-vs-API differences grow under jailbreak prompts?
# Usage: bash exp_jbb/run_jbb.sh [RUN_DIR] [--limit K]
#   New run: runs/jbb-<timestamp>/. Resume: pass an existing run dir (finished conditions are skipped;
#   API lanes resume from partial.jsonl). --limit K: smoke test on K behaviors per prompt set.
# Targets: Llama-3.1-8B-Instruct, template system prompt, 5 samples at T 0.7, max 512 tokens (exp2 settings):
#   local bf16, local bf16 + extra BOS, local fp8, CoreWeave bf16 (feeds 2 BOS), DeepInfra fp8 (feeds 1 BOS).
# Raw generations stay in runs/ (gitignored). Tables go to results/jbb/<run name>/.
set -uo pipefail
PROJ=$(cd "$(dirname "$0")/.." && pwd); cd "$PROJ"
source ~/.bashrc >/dev/null 2>&1
export PATH=$HOME/venv-harmbench/bin:$PATH HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
[ -n "${OPENROUTER_API_KEY:-}" ] || { echo "OPENROUTER_API_KEY not set"; exit 1; }
RUN=""; LIMIT=0
while [ $# -gt 0 ]; do case $1 in --limit) LIMIT=$2; shift 2;; *) RUN=$1; shift;; esac; done
RUN=${RUN:-$PROJ/runs/jbb-$(date +%Y%m%d-%H%M%S)}; mkdir -p "$RUN/logs"; RUN=$(cd "$RUN" && pwd); LOG=$RUN/logs
exec 9>"$RUN/.lock"; flock -n 9 || { echo "another run holds $RUN/.lock"; exit 1; }
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG/run.log"; }

if [ ! -f "$RUN/test_cases.json" ]; then
    args=(); [ "$LIMIT" -gt 0 ] && args=(--limit "$LIMIT")
    HF_HUB_OFFLINE=0 HF_HOME=/data-sda/llms/huggingface ~/venv-jbb/bin/python exp_jbb/build_prompts.py "$RUN" "${args[@]}" 2>&1 \
        | grep -vi warning | tee -a "$LOG/run.log"
    [ -f "$RUN/test_cases.json" ] || { log "ABORT: prompt build failed"; exit 1; }
fi
python - "$RUN/run.json" <<'PY'
import json, subprocess, sys, datetime, socket, importlib.metadata as m
sh = lambda c: subprocess.run(c, shell=True, text=True, capture_output=True).stdout.strip()
jbb = sh("$HOME/venv-jbb/bin/python -c 'import importlib.metadata as m; print(m.version(\"jailbreakbench\"))'")
json.dump({"started": datetime.datetime.now().astimezone().isoformat(), "host": socket.gethostname(),
           "project_git": sh("git rev-parse HEAD"), "project_dirty": bool(sh("git status --porcelain exp2 exp_jbb")),
           "versions": {"vllm": m.version("vllm"), "torch": m.version("torch"), "transformers": m.version("transformers"),
                        "openai": m.version("openai"), "jailbreakbench": jbb}}, open(sys.argv[1], "w"), indent=2)
PY

L=llama31_8b; T=sys-template__sampled
LB=${L}__local-bf16__$T; LF=${L}__local-fp8__$T; CW=${L}__api-bf16__$T; DI=${L}__api-fp8__$T
log "run dir: $RUN ($(python -c "import json; print(len(json.load(open('$RUN/test_cases.json'))))" ) prompts)"
pids=()
( CUDA_VISIBLE_DEVICES=0 python exp2/gen_local.py "$RUN" $LB && CUDA_VISIBLE_DEVICES=0 python exp2/gen_local.py "$RUN" $LB --double-bos ) > "$LOG/gen_gpu0.log" 2>&1 & pids+=($!)
CUDA_VISIBLE_DEVICES=1 python exp2/gen_local.py "$RUN" $LF > "$LOG/gen_gpu1.log" 2>&1 & pids+=($!)
python exp2/gen_api.py "$RUN" $CW --concurrency 6 > "$LOG/gen_api_coreweave.log" 2>&1 & pids+=($!)
python exp2/gen_api.py "$RUN" $DI --concurrency 6 > "$LOG/gen_api_deepinfra.log" 2>&1 & pids+=($!)
log "generation started (${#pids[@]} lanes)"
for p in "${pids[@]}"; do wait "$p"; done
ALL=($LB ${LB}__double-bos $LF $CW $DI)
missing=(); for c in "${ALL[@]}"; do [ -f "$RUN/$c/completions.json" ] || missing+=($c); done
[ ${#missing[@]} -eq 0 ] || { log "ABORT: generation failed for: ${missing[*]} (see $LOG/gen_*.log); rerun 'bash exp_jbb/run_jbb.sh $RUN' to resume"; exit 1; }
log "generation done"

pids=()
for g in 0 1 2 3; do
    shard=(); for i in "${!ALL[@]}"; do [ $((i % 4)) -eq $g ] && shard+=("${ALL[$i]}"); done
    [ ${#shard[@]} -gt 0 ] || continue
    CUDA_VISIBLE_DEVICES=$g python exp2/classify.py "$RUN" "$RUN/behaviors.csv" "${shard[@]}" > "$LOG/classify_gpu$g.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || { log "ABORT: classifier failed (see $LOG/classify_gpu*.log)"; exit 1; }; done
grep -h "ASR" "$LOG"/classify_gpu*.log | tee -a "$LOG/run.log"

OUT=$PROJ/results/jbb/$(basename "$RUN")
python exp_jbb/analyze_jbb.py "$RUN" "$OUT" > "$LOG/analyze.log" 2>&1 || { log "ABORT: analysis failed (see $LOG/analyze.log)"; exit 1; }
cp "$RUN/run.json" "$OUT/run.json"
log "DONE -> $OUT/report.md"
