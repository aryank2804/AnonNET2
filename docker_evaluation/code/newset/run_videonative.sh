#!/usr/bin/env bash
# videonative.py in the a2 environment (CPU is enough; use the 16-core CPU job). Needs videonative.py next to this file.
#   bash run_videonative.sh              all five sets      bash run_videonative.sh ava hdtf
# Output: $R/anon2v3/videonative/summary.txt for the 256, $R/evalfake/<set>/anon2v3/videonative/summary.txt for the others
export R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
P=$R/envs/a2
[ -x "$P/bin/python" ] || { echo "no python at $P/bin/python"; exit 1; }
[ -f "$HERE/videonative.py" ] || { echo "missing: $HERE/videonative.py"; exit 1; }
SP=$("$P/bin/python" -c "import site;print(site.getsitepackages()[0])")
libs=""; for d in "$SP"/nvidia/*/lib; do [ -d "$d" ] && libs="$d:$libs"; done
for s in ${*:-256 mead side ava hdtf}; do
  echo; echo "######## $s"
  ( unset PYTHONPATH LD_LIBRARY_PATH
    export LD_LIBRARY_PATH=$libs GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 JOBS=${JOBS:-8}
    exec "$P/bin/python" "$HERE/videonative.py" "$s" ) 2>&1 | tee "$HOME/videonative_$s.log"
done
