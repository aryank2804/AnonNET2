#!/usr/bin/env bash
# stratify.py in the a2 environment, the way go.sh runs its a2 scripts. CPU is enough; reads results only.
#   bash run_stratify.sh              all five sets     bash run_stratify.sh mead side
# Output: $R/anon2v3/stratify/<set>/summary.txt and strata.csv   (rerun after CIAGAN's tests finish: it is picked up then)
export R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
P=$R/envs/a2
[ -x "$P/bin/python" ] || { echo "no python at $P/bin/python"; exit 1; }
[ -f "$HERE/stratify.py" ] || { echo "missing: $HERE/stratify.py"; exit 1; }
SP=$("$P/bin/python" -c "import site;print(site.getsitepackages()[0])")
libs=""; for d in "$SP"/nvidia/*/lib; do [ -d "$d" ] && libs="$d:$libs"; done
for s in ${*:-256 mead side ava hdtf}; do
  echo; echo "######## $s"
  ( unset PYTHONPATH LD_LIBRARY_PATH
    export LD_LIBRARY_PATH=$libs GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    exec "$P/bin/python" "$HERE/stratify.py" "$s" ) 2>&1 | tee "$HOME/stratify_$s.log" | grep -E "^(leak|[0-9a-z]+: methods|set |saved|  face size)|Traceback|Error|missing|nothing"
done
