#!/bin/bash
# One launcher for everything. Run "bash go.sh" to see the steps.
# Every job is queued per clip: it can be stopped, re-run, or run on several nodes at once.
R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
export R
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
T=$R/tbiom; W=$R/anon2v3
LOGS=$T/logs; mkdir -p "$LOGS"

usage() {
  cat <<'TXT'
  bash go.sh setup          once, on the frontend: downloads and the one new environment
  bash go.sh check          inside a GPU job: does every model load?
  bash go.sh try            inside a GPU job: everything on 2 clips
  bash go.sh inswapper      inside a GPU job: full 256
  bash go.sh deepprivacy2
  bash go.sh fams
  bash go.sh falco
  bash go.sh ciagan
  bash go.sh tests          pose, expression, embeddings, Q-Align, VBench for every method that has videos
  bash go.sh report         the tables (no GPU needed)
  bash go.sh status         how far everything is
TXT
}

# in_env ENV EXTRA_PYTHONPATH script args...   runs our script with that environment's own python
in_env() {
  local P=$R/envs/$1 extra=$2; shift 2
  [ -x "$P/bin/python" ] || { echo "no python at $P/bin/python"; return 1; }
  (
    unset PYTHONPATH LD_LIBRARY_PATH
    SP=$("$P/bin/python" -c "import site;print(site.getsitepackages()[0])")
    libs=""; for d in "$SP"/nvidia/*/lib; do [ -d "$d" ] && libs="$d:$libs"; done
    export LD_LIBRARY_PATH=$libs GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    export PYTHONPATH=$extra
    exec "$P/bin/python" "$@"
  )
}

# FAMS is left out until asked for (it needs about 18 GB):  WITH_FAMS=1 bash go.sh setup
fams_on() { [ "${WITH_FAMS:-0}" = 1 ] || [ -f "$T/weights/fams/sd21/scheduler/scheduler_config.json" ]; }

# job name -> environment and extra path
spec() {
  case $1 in
    inswapper) ENV=a2; XP=; SCRIPT=inswapper_run.py; PER=3 ;;
    embed)     ENV=a2; XP=; SCRIPT=embed_all.py;     PER=3 ;;
    dp2)       ENV=dp2; XP=$R/veilv3/dp2_extra; SCRIPT=dp2_run.py; PER=2 ;;
    fams)      ENV=tbiom_fams; XP=; SCRIPT=fams_run.py; PER=1 ;;
    falco)     ENV=a2; XP=$T/extra_falco; SCRIPT=falco_run.py; PER=1 ;;
    ciagan)    ENV=a2; XP=; SCRIPT=ciagan_run.py;    PER=3 ;;
    posexpr)   ENV=bench; XP=; SCRIPT=posexpr.py; PER=3 ;;
    qalign)    ENV=env_qalign; XP=$T/extra_qalign; SCRIPT=qalign.py; PER=1 ;;
    vbench)    ENV=vbench; XP=$T/extra_vbench:$T/code/VBench; SCRIPT=vbench_run.py; PER=1 ;;
  esac
}

gpus() {
  if [ -n "$CUDA_VISIBLE_DEVICES" ]; then echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' '
  else nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' '; fi
}

PIDS=()
trap '[ ${#PIDS[@]} -gt 0 ] && kill "${PIDS[@]}" 2>/dev/null; exit 130' INT TERM

# pool JOB [args]: that job's workers on every visible GPU, wait for all, show the log tails
pool() {
  local job=$1; shift
  spec "$job"
  local per=${WORKERS:-$PER} g k log logs=()
  local list; list=$(gpus)
  [ -n "${list// /}" ] || { echo "no GPU here: start a GPU job first"; exit 1; }
  echo "== $job: GPUs [$list], $per worker(s) each.  Logs: $LOGS/$job-*.log"
  PIDS=()
  for g in $list; do
    for k in $(seq "$per"); do
      log=$LOGS/$job-$(hostname -s)-g$g-$k.log; logs+=("$log")
      CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 in_env "$ENV" "$XP" "$HERE/$SCRIPT" "$@" >"$log" 2>&1 &
      PIDS+=($!)
    done
  done
  local running=1
  while [ $running -gt 0 ]; do
    sleep "${TICK:-20}"
    running=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && running=$((running+1)); done
    printf '   %s  workers running: %s   clips ok: %s   failed: %s\n' "$(date +%H:%M)" "$running" \
      "$(cat "${logs[@]}" 2>/dev/null | grep -c '\] ok ')" "$(cat "${logs[@]}" 2>/dev/null | grep -c '\] FAILED ')"
  done
  local bad=0 p
  for p in "${PIDS[@]}"; do wait "$p" || bad=$((bad+1)); done
  PIDS=()
  if [ $bad -gt 0 ] || grep -q '\] FAILED ' "${logs[@]}"; then
    echo "   $job had errors. Last lines of one failing log:"
    local f; f=$(grep -lE '\] FAILED |Traceback|Error' "${logs[@]}" | head -1)
    tail -n 15 "${f:-${logs[0]}}"
    return 1
  fi
}

listed() { if [ "${LIMIT:-0}" -gt 0 ]; then head -n "$LIMIT" <(tr -s ' \n' '\n' <"$R/veilv3/run256.txt"); else tr -s ' \n' '\n' <"$R/veilv3/run256.txt"; fi; }

count() {  # count DIR EXT
  local n=0 c
  while read -r c; do [ -n "$c" ] && [ -f "$1/$c$2" ] && n=$((n+1)); done < <(listed)
  echo $n
}

status() {
  local total; total=$(listed | grep -c .)
  local m d
  echo "videos (of $total):"
  for m in ours:swaps anonnet:anonnet_videos inswapper:inswapper_256 deepprivacy2:deepprivacy2_256 fams:fams_256 falco:falco_256 ciagan:ciagan_256 ablA:ablA_256 blur:blur_256 pixelation:pixelation_256; do
    printf '  %-13s %s\n' "${m%%:*}" "$(count "$W/${m#*:}" .mp4)"
  done
  echo "test results (files):"
  for d in embed posexpr qalign vbench; do
    printf '  %-8s %s\n' "$d" "$(find "$T/raw/$d" -type f ! -name '*.tmp-*' 2>/dev/null | wc -l)"
  done
  [ -d "$T/falco_pool" ] && echo "FALCO fake pool: $(find "$T/falco_pool" -name '???.npz' | wc -l) of 60 parts"
}

# the inswapper folder made with the weaker codec is set aside once (kept, not deleted)
set_aside_old_inswapper() {
  if [ -d "$W/inswapper_256" ] && [ ! -e "$W/inswapper_256_mp4v" ] && [ ! -e "$T/queue/inswapper" ]; then
    mv -T "$W/inswapper_256" "$W/inswapper_256_mp4v" 2>/dev/null \
      && echo "old inswapper videos kept in $W/inswapper_256_mp4v"
  fi
  mkdir -p "$W/inswapper_256" "$T/queue/inswapper"
}

falco_all() {
  local parts=${POOL_PARTS:-60}
  pool falco pool || return 1
  while [ "$(find "$T/falco_pool" -name '???.npz' 2>/dev/null | wc -l)" -lt "$parts" ]; do
    echo "   waiting for fake-pool parts held by another node (or left by a stopped job: freed after 5 min)"
    sleep 60
    pool falco pool || return 1
  done
  pool falco run
}

tests() {
  local bad=()
  for j in embed posexpr qalign vbench; do pool $j || bad+=("$j"); done
  [ ${#bad[@]} -eq 0 ] || { echo "tests with errors: ${bad[*]}"; return 1; }
}

check() {
  local bad=0 line name env xp
  local list=("swap a2 -" "dp2 dp2 $R/veilv3/dp2_extra" "falco a2 $T/extra_falco" "ciagan a2 -" "pose bench -"
              "qalign env_qalign $T/extra_qalign" "vbench vbench $T/extra_vbench:$T/code/VBench")
  fams_on && list+=("fams tbiom_fams -")
  for line in "${list[@]}"; do
    read -r name env xp <<<"$line"; [ "$xp" = - ] && xp=
    if in_env "$env" "$xp" "$HERE/check.py" "$name" >"$LOGS/check-$name.log" 2>&1; then
      printf '  OK    %s\n' "$name"
    else
      bad=1; printf '  FAIL  %s   (full log: %s)\n' "$name" "$LOGS/check-$name.log"; tail -n 4 "$LOGS/check-$name.log" | sed 's/^/          /'
    fi
  done
  return $bad
}

try_all() {
  export LIMIT=2 WORKERS=1
  set_aside_old_inswapper
  declare -A res
  pool inswapper;           res[inswapper]=$?
  pool dp2;                 res[deepprivacy2]=$?
  if fams_on; then pool fams; res[fams]=$?; fi
  POOL_PARTS=1 falco_all;   res[falco]=$?
  pool ciagan;              res[ciagan]=$?
  for j in embed posexpr qalign vbench; do pool $j; res[$j]=$?; done
  echo; echo "== trial on 2 clips"
  for j in inswapper deepprivacy2 fams falco ciagan embed posexpr qalign vbench; do
    [ -n "${res[$j]}" ] || continue
    [ "${res[$j]}" = 0 ] && echo "  OK    $j" || echo "  FAIL  $j"
  done
  echo "Look at the videos before the full runs:  $W/inswapper_256  $W/deepprivacy2_256  $T/falco_try"
  if fams_on; then echo "and  $W/fams_256"; fi
}

setup() {
  set -e
  echo "== 1/4 downloads"
  local jobs="code dp2 falco ciagan vbench"; fams_on && jobs="$jobs fams"
  python3 "$HERE/get_weights.py" $jobs || { echo "downloads incomplete: fix that first (run setup again)"; exit 1; }

  if fams_on; then
  echo "== 2/4 new environment for FAMS"
  local E=$R/envs/tbiom_fams BASE="" p v
  if [ ! -x "$E/bin/python" ]; then
    for p in "$R"/envs/{a2,bench,dp2,facex,embed,vbench}/bin/python $(command -v python3.10 python3.11 python3); do
      [ -x "$p" ] || continue
      v=$("$p" -c 'import sys;print(sys.version_info[0]*100+sys.version_info[1])' 2>/dev/null) || continue
      if [ "$v" -ge 309 ] && [ "$v" -le 311 ]; then BASE=$p; break; fi
    done
    [ -n "$BASE" ] || { echo "no python 3.9-3.11 found to build the environment from"; exit 1; }
    "$BASE" -m venv "$E"
  fi
  "$E/bin/python" -m pip install -q --no-cache-dir --upgrade pip
  "$E/bin/python" -m pip install -q --no-cache-dir torch==2.1.2 torchvision==0.16.2 diffusers==0.25.1 transformers==4.46.1 \
    accelerate==1.0.1 "huggingface_hub<0.26" face-alignment==1.4.1 opencv-python-headless "numpy<2" pillow
  else
    echo "== 2/4 FAMS skipped"
  fi

  echo "== 3/4 a few extra packages, in their own folders (no existing environment is changed)"
  [ -d "$T/extra_falco/clip" ] || "$R/envs/a2/bin/python" -m pip install -q --no-cache-dir --no-deps --target "$T/extra_falco" \
    git+https://github.com/openai/CLIP.git ftfy regex tqdm wcwidth packaging
  [ -d "$T/extra_vbench/decord" ] || "$R/envs/vbench/bin/python" -m pip install -q --no-cache-dir --no-deps --target "$T/extra_vbench" \
    decord omegaconf antlr4-python3-runtime==4.9.3 imageio pyyaml

  # some of these environments may lack OpenCV or CLIP; add them beside the environment, not into it
  in_env env_qalign "$T/extra_qalign" -c 'import cv2' 2>/dev/null || "$R/envs/env_qalign/bin/python" -m pip install -q --no-cache-dir \
    --no-deps --target "$T/extra_qalign" "opencv-python-headless<4.11"
  in_env vbench "$T/extra_vbench" -c 'import clip' 2>/dev/null || "$R/envs/vbench/bin/python" -m pip install -q --no-cache-dir \
    --no-deps --target "$T/extra_vbench" git+https://github.com/openai/CLIP.git ftfy regex tqdm wcwidth packaging

  echo "== 4/4 models the libraries download by themselves"
  PYTHONPATH=$T/extra_falco "$R/envs/a2/bin/python" -c '
import os, clip
for n in ("ViT-B/16", "ViT-B/32"):
    clip.clip._download(clip.clip._MODELS[n], os.path.expanduser("~/.cache/clip"))'
  in_env vbench "" -c 'import torch; torch.hub.load("facebookresearch/dino:main","dino_vitb16")' >/dev/null
  fams_on && in_env tbiom_fams "" -c 'import face_alignment as f
f.FaceAlignment(getattr(f.LandmarksType,"TWO_D",getattr(f.LandmarksType,"_2D",None)), device="cpu", face_detector="sfd")'
  echo; echo "SETUP DONE. Next: start a GPU job, then  bash go.sh check"
}

case $1 in
  setup)        setup ;;
  check)        check ;;
  try)          try_all ;;
  inswapper)    set_aside_old_inswapper; pool inswapper; status ;;
  deepprivacy2) pool dp2; status ;;
  fams)         pool fams; status ;;
  falco)        falco_all; status ;;
  ciagan)       pool ciagan; status ;;
  tests)        tests; status ;;
  report)       in_env a2 "" "$HERE/report.py" ;;
  status)       status ;;
  *)            usage ;;
esac
