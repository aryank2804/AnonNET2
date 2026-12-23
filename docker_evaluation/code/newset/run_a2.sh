#!/usr/bin/env bash
# Runs a python script in the a2 environment the way go.sh does (library path, execstack setting). Output is not filtered.
#   bash run_a2.sh warp_error.py ava      bash run_a2.sh face_quality.py ava
export R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
P=$R/envs/a2; [ -x "$P/bin/python" ] || { echo "no python at $P/bin/python"; exit 1; }
S=$1; shift; [ -f "$HERE/$S" ] || { echo "missing: $HERE/$S"; exit 1; }
SP=$("$P/bin/python" -c "import site;print(site.getsitepackages()[0])")
libs=""; for d in "$SP"/nvidia/*/lib; do [ -d "$d" ] && libs="$d:$libs"; done
unset PYTHONPATH LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$libs GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 JOBS=${JOBS:-8}
exec "$P/bin/python" "$HERE/$S" "$@"
