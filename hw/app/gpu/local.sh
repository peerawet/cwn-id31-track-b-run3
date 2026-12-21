#!/usr/bin/env bash
# InvoiceFlow (track B) · steps on OUR machine (WSL) around the rented Vast.ai machine.
# Keys never pass through this file or the repo: vastai runs inside the `multi-account` container with
# /workspace/.env; tokens for the rented machine are piped over ssh stdin, never put on a command line.
#
#   local.sh keygen                 ssh key ~/.ssh/id_ed25519 (once) + register it with Vast.ai
#   local.sh rent <offer_id>        create the instance (label = tag), wait until ssh works
#   local.sh push                   send ai/ gpu/ recorder.py hidden_eval/ to ~/hw on the machine
#   local.sh run <step>             remote.sh <step> on the machine (setup gets its tokens on stdin)
#   local.sh start-json | end-json  vast_instance_{start,end}.json (secret keys removed) -> evidence/live/
#   local.sh dash <train|eval>      mirror + Live Training Dashboard :3440 + timelapse every 20 s (background)
#   local.sh dash-stop
#   local.sh tunnel                 ssh -L 18080 -> machine 127.0.0.1:8080 (for the web in GPU mode)
#   local.sh fetch                  copy ~/hw/results back into hw/results (byte for byte, no edits)
#   local.sh destroy                vastai destroy + instances_empty.txt
#   local.sh web-gpu | web-gpu-down  web on our machine in GPU mode (compose + ssh tunnel container)
#   local.sh e2e                    C1: 10 items of ORDER through /submit -> gpu-e2e.gif + E2E.md (-> machine results/deploy)
#   local.sh gif <name> [seconds]   /telemetry recording -> gpu-load.gif / gpu-failover.gif
#   local.sh ssh [cmd]              shell on the machine
set -euo pipefail
TAG=hw-31b-e0ucnl
NONCE=e0ucnl7yn7wj
TRACK=b
HERE=$(cd "$(dirname "$0")" && pwd)
APP=$(dirname "$HERE")
REPO_ROOT=$(cd "$APP/../.." && pwd)
CFG=$HOME/.config/cwn-hw-b3   # run 3 of track B next to run 2: own state, ports, compose project
ST=$CFG/$TAG.instance
KIT=$HOME/Teaching_CWN2026/05_Final_Homework/t0_kit
HIDDEN_ZIP=$KIT/hidden_eval/hidden_eval_p03_invoiceflow.zip
DOCKER="/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe"
IMAGE=${IMAGE:-pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime}
DISK=${DISK:-80}
export PATH=$HOME/.local/opt/node-v22.12.0-linux-x64/bin:$PATH NODE_PATH=$HOME/.local/opt/pw/node_modules
mkdir -p "$CFG"; chmod 700 "$CFG"
pw_copy() { cp "$APP/dashboard/timelapse.mjs" "$HOME/.local/opt/pw/timelapse-b3.mjs"; echo "$HOME/.local/opt/pw/timelapse-b3.mjs"; }  # ESM finds playwright there
pw_e2e() { cp "$APP/gpu/e2e.mjs" "$HOME/.local/opt/pw/e2e-b3.mjs"; echo "$HOME/.local/opt/pw/e2e-b3.mjs"; }
say() { echo "[local $(date -u +%H:%M:%S)] $*"; }
vast() { (cd /mnt/c && "$DOCKER" exec -i multi-account bash -lc \
  'set -a; . /workspace/.env; set +a; /workspace/venv/bin/vastai "$@" --api-key "$VAST_API_KEY"' _ "$@"); }
load_st() { [ -s "$ST" ] || { echo "no instance file $ST"; exit 1; }; . "$ST"; }
SSHO=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15)
rsh() { load_st; ssh "${SSHO[@]}" -p "$PORT" "root@$HOST" "$@"; }
scrub() { python3 -c '
import json,sys
d=json.load(sys.stdin); d=d[0] if isinstance(d,list) else d
for k in ("extra_env","jupyter_token","onstart","ssh_key","instance_api_key","api_key"): d.pop(k,None)
json.dump(d,sys.stdout,indent=1,sort_keys=True)'; }

case "${1:-}" in
keygen)
  [ -f ~/.ssh/id_ed25519 ] || { mkdir -p ~/.ssh; chmod 700 ~/.ssh; ssh-keygen -q -t ed25519 -N "" -C "cwn-hw" -f ~/.ssh/id_ed25519; }
  vast create ssh-key "$(cat ~/.ssh/id_ed25519.pub)" >/dev/null 2>&1 || true
  vast show ssh-keys | grep -c "cwn-hw" | sed 's/^/registered keys with comment cwn-hw: /';;
rent)
  [ -s "$ST" ] && { echo "already have $(cat "$ST")"; exit 1; }
  OFFER=${2:?offer id}
  out=$(vast create instance "$OFFER" --image "$IMAGE" --disk "$DISK" --label "$TAG" --ssh --direct --raw)
  ID=$(echo "$out" | python3 -c 'import json,sys;print(json.load(sys.stdin)["new_contract"])')
  echo "ID=$ID" > "$ST"; say "instance $ID created, waiting for ssh"
  vast attach ssh "$ID" "$(cat ~/.ssh/id_ed25519.pub)" >/dev/null 2>&1 || true
  for _ in $(seq 1 90); do
    j=$(vast show instance "$ID" --raw 2>/dev/null || true)
    read -r S H P < <(echo "$j" | python3 -c 'import json,sys
try:
  d=json.load(sys.stdin); d=d[0] if isinstance(d,list) else d
  p=(d.get("ports") or {}).get("22/tcp")
  print(d.get("actual_status"), d.get("public_ipaddr","").strip() if p else d.get("ssh_host"), p[0]["HostPort"] if p else d.get("ssh_port"))
except Exception: print("? ? ?")')
    if [ "$S" = running ] && [ "$H" != None ]; then
      printf 'ID=%s\nHOST=%s\nPORT=%s\n' "$ID" "$H" "$P" > "$ST"
      ssh "${SSHO[@]}" -p "$P" "root@$H" true 2>/dev/null && { say "ssh ok root@$H:$P"; exit 0; }
    fi
    sleep 10
  done; echo "instance did not become reachable"; exit 1;;
push)
  load_st; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
  mkdir -p "$T/hw"; cp -r "$APP/ai" "$APP/gpu" "$T/hw/"; cp "$KIT/recorder.py" "$T/hw/"
  python3 -c "import zipfile,sys;zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$HIDDEN_ZIP" "$T/hw"
  find "$T/hw" -name __pycache__ -prune -exec rm -rf {} + ; rm -rf "$T/hw/ai/serve/runtime"
  rsync -a -e "ssh ${SSHO[*]} -p $PORT" "$T/hw/" "root@$HOST:hw/"; say "pushed"; rsh 'ls ~/hw; ls ~/hw/hidden_eval | wc -l';;
run)
  STEP=${2:?step}; load_st
  if [ "$STEP" = setup ]; then
    { printf "GH_DEPLOY_KEY_B64=%s\n" "$(base64 -w0 "$CFG/deploy-$TRACK")"
      (cd /mnt/c && "$DOCKER" exec -i multi-account bash -lc '. /workspace/.env; printf "HF_TOKEN=%s\n" "$HF_TOKEN"'); } |
      ssh "${SSHO[@]}" -p "$PORT" "root@$HOST" 'set -a; eval "$(cat)"; set +a; bash ~/hw/gpu/remote.sh setup'
  else shift; rsh "bash ~/hw/gpu/remote.sh $*"; fi;;
start-json|end-json)
  load_st; N=vast_instance_${1%-json}.json
  vast show instance "$ID" --raw | scrub > "$CFG/$N"
  grep -qiE 'github_pat_|jupyter_token|"ssh_key"' "$CFG/$N" && { echo "secret left in $N"; exit 1; }
  scp -q -P "$PORT" "${SSHO[@]}" "$CFG/$N" "root@$HOST:evidence/evidence/live/$N"; say "$N -> evidence/live";;
dash)
  P=${2:?train|eval}; load_st; M=$CFG/mirror-$TRACK; mkdir -p "$M/results/train" "$M/results/quality"
  "$0" dash-stop >/dev/null 2>&1 || true; DP=$([ "$TRACK" = a ] && echo 3440 || echo 3442)
  nohup bash -c "while :; do rsync -a --include='*/' --include='*.csv' --include='*.jsonl' --include='PHASE' --exclude='*' \
     -e 'ssh ${SSHO[*]} -p $PORT' root@$HOST:hw/results/ '$M/results/' 2>/dev/null
     ssh ${SSHO[*]} -p $PORT root@$HOST 'cat ~/hw/PHASE; git -C ~/evidence rev-parse --short HEAD' > '$M/.meta' 2>/dev/null
     head -1 '$M/.meta' > '$M/PHASE'; sleep 8; done" > "$CFG/mirror-$TRACK.log" 2>&1 & echo $! > "$CFG/mirror-$TRACK.pid"
  DASH_RESULTS="$M/results" DASH_PHASE_FILE="$M/PHASE" DASH_SHA_FILE="$M/.meta" STUDENT_TAG=$TAG NONCE=$NONCE \
  DASH_VAST_IMG="$CFG/vast-latest-$TRACK.jpg" \
  DASH_NVSMI_CMD="ssh ${SSHO[*]} -p $PORT root@$HOST nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits" \
    nohup python3 "$APP/dashboard/server.py" --port $DP > "$CFG/dash-$TRACK.log" 2>&1 & echo $! > "$CFG/dash-$TRACK.pid"
  sleep 3
  VAST_STORAGE_STATE="$CFG/vast-state.json" DASH_VAST_IMG="$CFG/vast-latest-$TRACK.jpg" \
  SCP_DEST="root@$HOST:evidence/evidence/live/timelapse/frames/" SCP_PORT=$PORT \
    nohup node "$(pw_copy)" --phase "$P" --start-index "${TL_START:-1}" --url "http://127.0.0.1:$DP/" --out "$CFG/frames-$TRACK" > "$CFG/timelapse-$P-$TRACK.log" 2>&1 &
  echo $! > "$CFG/timelapse-$TRACK.pid"; say "dashboard http://127.0.0.1:$DP · timelapse $P every 20 s";;
dash-stop)
  for f in timelapse dash mirror; do [ -s "$CFG/$f-$TRACK.pid" ] && kill "$(cat "$CFG/$f-$TRACK.pid")" 2>/dev/null || true; rm -f "$CFG/$f-$TRACK.pid"; done;;
tunnel)
  load_st; ssh "${SSHO[@]}" -p "$PORT" -N -L 127.0.0.1:18080:127.0.0.1:8080 "root@$HOST";;
fetch)
  load_st; mkdir -p "$REPO_ROOT/hw/results"
  rsync -a --exclude 'train/weights/' --exclude 'train/runs/' -e "ssh ${SSHO[*]} -p $PORT" \
    "root@$HOST:hw/results/" "$REPO_ROOT/hw/results/"
  say "fetched"; du -sh "$REPO_ROOT/hw/results"
  mkdir -p "$CFG/release-$TRACK"; scp -q -P "$PORT" "${SSHO[@]}" "root@$HOST:hw/results/train/weights/adapter.tar.gz" "$CFG/release-$TRACK/"
  ls -l "$CFG/release-$TRACK";;
destroy)
  load_st; vast destroy instance "$ID" -y; sleep 20
  { date -u +%Y-%m-%dT%H:%M:%SZ; vast show instances; } > "$CFG/instances_empty-b.txt"; cat "$CFG/instances_empty-b.txt"
  mv "$ST" "$ST.destroyed";;
web-gpu)
  load_st; E=$CFG/gpu-$TRACK.env; umask 077
  KEY=$(rsh "cat ~/hw/runtime/api_key")
  [ -n "$KEY" ] || { echo "no AI_API_KEY on the machine yet (run eval first)"; exit 1; }
  printf 'AI_API_KEY=%s\nVAST_INSTANCE_ID=%s\nSSH_HOST=%s\nSSH_PORT=%s\nSSH_KEY_DIR=%s\nGIT_COMMIT=%s\n' "$KEY" "$ID" "$HOST" "$PORT" \
    "$(wslpath -w "$HOME/.ssh")" "$(git -C "$REPO_ROOT" rev-parse --short HEAD)" > "$E"
  W=$(wslpath -w "$APP")
  (cd /mnt/c && "$DOCKER" compose -p invoiceflow-demo stop >/dev/null 2>&1 || true
   "$DOCKER" compose --project-directory "$W" -f "$W\\docker-compose.yml" -f "$W\\gpu\\compose.gpu.yml" \
     --env-file "$(wslpath -w "$E")" -p invoiceflow-gpu3 up -d --build db web tunnel 2>&1 | tail -3)
  for _ in $(seq 1 60); do [ "$(curl -s -o /dev/null -w '%{http_code}' -m 3 http://127.0.0.1:3430/api/health)" = 200 ] && break; sleep 3; done
  curl -s -m 3 http://127.0.0.1:3430/api/health; echo;;
web-gpu-down)
  W=$(wslpath -w "$APP"); (cd /mnt/c && "$DOCKER" compose -p invoiceflow-gpu3 down 2>&1 | tail -1);;
e2e)
  load_st; T=$CFG/hid-$TRACK; [ -d "$T/hidden_eval" ] || python3 -c "import zipfile,sys;zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$HIDDEN_ZIP" "$T"
  IDS=$(python3 -c "import csv,hashlib,sys
ids=[r['id'] for r in csv.DictReader(open(sys.argv[1]))]
print(','.join(sorted(ids,key=lambda i:hashlib.sha256(f'$NONCE:{i}'.encode()).hexdigest())[:10]))" "$T/hidden_eval/manifest.csv")
  O=$CFG/gif-$TRACK; mkdir -p "$O"
  node "$(pw_e2e)" e2e --items "$T/hidden_eval" --ids "$IDS" --out "$O" --tag $TAG
  rsh 'mkdir -p ~/hw/results/deploy'; scp -q -P "$PORT" "${SSHO[@]}" "$O/E2E.md" "root@$HOST:hw/results/deploy/E2E.md"
  say "E2E.md -> machine results/deploy · gif in $O";;
gif)
  NAME=${2:?gpu-load|gpu-failover}; SECS=${3:-20}; O=$CFG/gif-$TRACK; mkdir -p "$O"
  T=$CFG/hid-$TRACK; [ -d "$T/hidden_eval" ] || python3 -c "import zipfile,sys;zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$HIDDEN_ZIP" "$T"
  node "$(pw_e2e)" telemetry --seconds "$SECS" --name "$NAME" --out "$O" --items "$T/hidden_eval";;
failover-gif)   # remote failover + gpu-failover.gif recorded from t0 + 22 s for 25 s (covers seconds 25-45)
  load_st; L=$CFG/failover-$TRACK.out; : > "$L"
  rsh 'bash ~/hw/gpu/remote.sh failover' > "$L" 2>&1 & FP=$!
  for _ in $(seq 1 600); do grep -q '^FAILOVER_T0 ' "$L" && break; sleep 0.5; done
  T0=$(sed -n 's/^FAILOVER_T0 //p' "$L" | head -1); [ -n "$T0" ] || { echo "no FAILOVER_T0"; wait $FP; exit 1; }
  W=$(python3 -c "import datetime,time,sys;t=datetime.datetime.fromisoformat(sys.argv[1].replace('Z','+00:00')).timestamp();print(max(0,t+22-time.time()))" "$T0")
  say "t0=$T0 · gif starts in ${W}s"; sleep "$W"; "$0" gif gpu-failover 25; wait $FP; tail -5 "$L";;
setup-bg)   # setup under nohup on the machine (a dropped ssh does not stop it) · keys go to a 600 file that setup deletes first
  load_st
  { printf "GH_DEPLOY_KEY_B64=%s\n" "$(base64 -w0 "$CFG/deploy-$TRACK")"
      (cd /mnt/c && "$DOCKER" exec -i multi-account bash -lc '. /workspace/.env; printf "HF_TOKEN=%s\n" "$HF_TOKEN"'); } | ssh "${SSHO[@]}" -p "$PORT" "root@$HOST" 'umask 077; cat > ~/.setup.env; nohup bash -c "set -a; . ~/.setup.env; set +a; rm -f ~/.setup.env; bash ~/hw/gpu/remote.sh setup" > ~/setup.log 2>&1 < /dev/null & echo started'
  for _ in $(seq 1 240); do sleep 15
    st=$(rsh 'grep -c "setup done" ~/setup.log; pgrep -f "remote.sh setup" >/dev/null && echo run || echo end' 2>/dev/null | tr '\n' ' ')
    case "$st" in 1*) rsh 'tail -n 4 ~/setup.log'; say "setup done"; exit 0;; 0*end*) rsh 'tail -n 15 ~/setup.log'; echo "setup failed"; exit 1;; esac
  done; echo "setup timeout"; exit 1;;
ssh) shift; rsh "$@";;
*) sed -n '2,18p' "$0"; exit 2;;
esac
