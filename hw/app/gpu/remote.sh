#!/usr/bin/env bash
# InvoiceFlow (track B) · steps on the rented Vast.ai machine, one subcommand per phase (vLLM + LoRA).
# Files sent by gpu/local.sh into ~/hw/ before `setup`: ai/ · recorder.py · hidden_eval/ · gpu/remote.sh
# Secrets come only from the environment of the ssh call (never written into ~/hw or the repo):
#   setup: GH_DEPLOY_KEY_B64 · HF_TOKEN       others: none (AI_API_KEY is made by cluster.sh, mode 600)
#
#   remote.sh setup      recorder first, then packages, dataset, split.json, base model download (phase setup)
#   remote.sh train      train.py train -> results/train/ (phase train, stops itself before 55 min)
#   remote.sh eval       NGINX c3 (baseline + trained on both replicas): validation + hidden set (phase eval)
#   remote.sh serve      phase serve, c3 stays up for the web (C1)
#   remote.sh load [c..] c1 -> c2 -> c3 capacity through NGINX :8080 (phase load; default all three)
#   remote.sh failover   c3, N_f users, GPU-1 replica (8002) killed at second 30 (phase failover)
#   remote.sh videos     timelapse frames -> train.mp4 / eval.mp4
#   remote.sh teardown   phase teardown, cluster down, recorder stopped with SIGTERM + final push
#   remote.sh status
set -euo pipefail
NONCE=e0ucnl7yn7wj
TAG=hw-31b-e0ucnl
EXAMINEE=31b
REPO=peerawet/cwn-id31-track-b-run3
HW=$HOME/hw
R=$HW/results
EV=$HOME/evidence
PY=python3
export HF_HOME=$HOME/hf STUDENT_TAG=$TAG ADAPTER_DIR=$R/train/weights/adapter RUNTIME=$HW/runtime LOGDIR=$R/serving
say() { echo "[remote $(date -u +%H:%M:%S)] $*"; }
phase() { echo "$1" > "$HW/PHASE"; say "phase -> $1"; sleep 2; }
key() { export AI_API_KEY; AI_API_KEY=$(cat "$RUNTIME/api_key"); }
cluster() { bash "$HW/ai/serve/cluster.sh" "$@"; }
C="--nonce $NONCE --tag $TAG --prompt $R/train/prompt.md"
H="--manifest $HW/hidden_eval/manifest.csv --images $HW/hidden_eval"

case "${1:-}" in
setup)
  : "${GH_DEPLOY_KEY_B64:?}" "${HF_TOKEN:?}"
  mkdir -p "$R/train" "$R/quality" "$R/serving" "$R/deploy"
  echo setup > "$HW/PHASE"
  { command -v git && command -v ssh-keyscan; } >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git openssh-client >/dev/null; }
  # deploy key (write access to this one repository only) instead of a fine-grained token · deleted at teardown
  install -d -m 700 "$HOME/.ssh"; printf '%s' "$GH_DEPLOY_KEY_B64" | base64 -d > "$HOME/.ssh/evidence_key"; chmod 600 "$HOME/.ssh/evidence_key"
  ssh-keyscan -t ed25519 github.com >> "$HOME/.ssh/known_hosts" 2>/dev/null
  export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/evidence_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes"
  [ -d "$EV/.git" ] || git clone -q --branch evidence-live --single-branch "git@github.com:$REPO.git" "$EV"
  git -C "$EV" config core.sshCommand "$GIT_SSH_COMMAND"
  git -C "$EV" config user.name peerawet; git -C "$EV" config user.email "recorder@$TAG"
  sha256sum "$HW/recorder.py" | grep -q '^954d3c36115e00a9f0d90f5f1024283e3d6addc6126e3ac0ead50517545d4f3a' \
      || { echo "recorder.py sha256 mismatch"; exit 1; }
  if ! pgrep -f "recorder.py --nonce" >/dev/null; then
    nohup $PY "$HW/recorder.py" --nonce "$NONCE" --examinee "$EXAMINEE" --repo "$EV" --watch "$R" \
        --phase-file "$HW/PHASE" > "$HOME/recorder.log" 2>&1 &
    echo $! > "$HOME/recorder.pid"; sleep 5
  fi
  tail -3 "$HOME/recorder.log"
  mkdir -p "$EV/evidence/live/timelapse/frames"
  say "packages (vllm pulls torch + transformers 5)"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nginx ffmpeg curl rsync openssl build-essential >/dev/null   # gcc: triton compiles kernels
  service nginx stop >/dev/null 2>&1 || pkill -x nginx || true
  $PY -m pip install -q -U pip >/dev/null 2>&1   # pip >= 25.1 resumes broken downloads (a large wheel came back corrupted on this host)
  $PY -m pip install -q --resume-retries 20 vllm peft accelerate pyarrow matplotlib pillow huggingface_hub "brotli>=1.2" 2>&1 | grep -v "root user" | tail -3
  $PY -c "import torch,transformers,vllm,peft;print('cuda',torch.cuda.is_available(),torch.cuda.device_count(),'torch',torch.__version__,'tf',transformers.__version__,'vllm',vllm.__version__)" \
      | tee /dev/stderr | grep -q 'cuda True 2' || { echo "need torch.cuda True with 2 GPUs"; exit 1; }
  say "dataset + split.json + base model"
  cp "$HW/hidden_eval/manifest.csv" "$R/quality/manifest.csv"
  cp "$HW/ai/train/prompt.md" "$R/train/prompt.md"
  ( cd "$HW/ai/train" && $PY train.py prepare --data "$HW/data" --out "$R/train" )
  $PY - "$HW/hidden_eval" "$R/train/split.json" <<'PY'
import hashlib, json, os, sys
hid = {hashlib.sha256(open(os.path.join(sys.argv[1], f), "rb").read()).hexdigest()
       for f in os.listdir(sys.argv[1]) if not f.endswith(".csv")}
sp = json.load(open(sys.argv[2]))
bad = [x["id"] for k in ("train", "val") for x in sp[k] if x["sha256"] in hid]
print("K6 self-check: train", len(sp["train"]), "val", len(sp["val"]), "overlap with hidden set", len(bad))
sys.exit(1 if bad or (len(sp["train"]), len(sp["val"])) != (425, 50) else 0)
PY
  $PY -c "from huggingface_hub import snapshot_download as s;print(s('Qwen/Qwen3-VL-2B-Instruct'))"
  say "precompute processor outputs (train + val) so training is GPU-bound"
  ( cd "$HW/ai/train" && $PY train.py precompute --data "$HW/data" --prompt "$R/train/prompt.md" )
  say "setup done";;
train)
  phase train
  ( cd "$HW/ai/train" && $PY train.py train --data "$HW/data" --out "$R/train" --prompt "$R/train/prompt.md" ) 2>&1 \
      | tee "$HW/train.out" | grep -vE "it/s\]|s/it\]" | tail -25
  ls -l "$R/train/weights" "$ADAPTER_DIR";;
eval)
  phase eval
  cluster up c3; key
  V="--split $R/train/split.json --truth $HW/data/val.jsonl --images $HW/data/images --out $R/train/val_predictions.jsonl"
  for m in baseline trained; do $PY "$HW/ai/eval/run_eval.py" val --model $m $C $V; done
  $PY "$HW/ai/eval/run_eval.py" hidden --model baseline $C $H --out "$R/quality/baseline_predictions.jsonl"
  $PY "$HW/ai/eval/run_eval.py" hidden --model trained $C $H --out "$R/quality/predictions.jsonl"
  for f in baseline_predictions predictions; do
    $PY "$HW/ai/eval/run_eval.py" check --pred "$R/quality/$f.jsonl" --manifest "$HW/hidden_eval/manifest.csv" --tag $TAG; done
  $PY "$HW/ai/eval/run_eval.py" check --pred "$R/train/val_predictions.jsonl" --tag $TAG
  $PY "$HW/ai/eval/run_eval.py" metrics --pred "$R/train/val_predictions.jsonl";;
serve)
  phase serve
  [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8080/v1/models)" = 401 ] || cluster up c3
  cluster status;;
load)
  [ "$(cat "$HW/PHASE")" = load ] || phase load
  shift; for c in ${@:-c1 c2 c3}; do
    cluster up $c; key
    n=nginx$( [ $c = c3 ] || echo "_$c" ).conf; cp "$RUNTIME/$n" "$R/serving/$n"
    $PY "$HW/ai/loadgen/loadgen.py" run --config $c --nonce $NONCE --manifest "$HW/hidden_eval/manifest.csv" \
        --hidden-dir "$HW/hidden_eval" --system-prompt "$R/train/prompt.md" --out "$R/serving"
  done;;
failover)
  phase failover; key
  [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8080/v1/models)" = 401 ] && pgrep -f -- '--port 8002' >/dev/null \
      || { cluster up c3; key; }
  NF=$($PY -c "import json;print(max(1, int(json.load(open('$R/serving/summary.json'))['c3']['capacity'] * 0.5)))")
  say "failover with $NF users"
  $PY "$HW/ai/loadgen/loadgen.py" failover --n-users "$NF" --nonce $NONCE --manifest "$HW/hidden_eval/manifest.csv" \
      --hidden-dir "$HW/hidden_eval" --system-prompt "$R/train/prompt.md" --out "$R/serving" \
      --stop-cmd "bash $HW/ai/serve/cluster.sh kill-gpu1" --restart-cmd "bash $HW/ai/serve/cluster.sh up c3"
  $PY "$HW/ai/loadgen/loadgen.py" summarize --raw "$R/serving/loadgen_raw.jsonl"
  head -c 1500 "$R/serving/summary.json";;
videos)
  F=$EV/evidence/live/timelapse
  for p in train eval; do
    ls "$F/frames/${p}_"*.jpg >/dev/null 2>&1 || { say "no $p frames"; continue; }
    ffmpeg -y -loglevel error -framerate 1 -i "$F/frames/${p}_%04d.jpg" -vf scale=1280:-2 -c:v libx264 -crf 28 \
        -preset slow -pix_fmt yuv420p "$F/$p.mp4"
    ls -l "$F/$p.mp4"
  done;;
teardown)
  phase teardown
  cluster down || true
  sleep 70
  kill -TERM "$(cat "$HOME/recorder.pid")"
  for _ in $(seq 1 120); do grep -q 'final_push=ok' "$HOME/recorder.log" && break; sleep 2; done
  tail -3 "$HOME/recorder.log";;
status)
  echo "phase: $(cat "$HW/PHASE" 2>/dev/null)"; tail -2 "$HOME/recorder.log" 2>/dev/null || true
  cluster status 2>/dev/null | tail -6 || true;;
*) sed -n '2,15p' "$0"; exit 2;;
esac
