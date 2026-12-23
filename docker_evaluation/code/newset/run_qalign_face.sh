#!/usr/bin/env bash
# qalign_face.py in env_qalign, the way go.sh runs qalign.py (GPU job). Output is not filtered.
#   bash run_qalign_face.sh 256 ava hdtf side mead
export R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
P=$R/envs/env_qalign; XP=$R/tbiom/extra_qalign
[ -x "$P/bin/python" ] || { echo "no python at $P/bin/python"; exit 1; }
[ -f "$HERE/qalign_face.py" ] || { echo "missing: $HERE/qalign_face.py"; exit 1; }
SP=$("$P/bin/python" -c "import site;print(site.getsitepackages()[0])")
libs=""; for d in "$SP"/nvidia/*/lib; do [ -d "$d" ] && libs="$d:$libs"; done
for s in ${*:-256 ava hdtf side mead}; do
  echo; echo "######## $s"
  ( unset PYTHONPATH LD_LIBRARY_PATH
    export LD_LIBRARY_PATH=$libs GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$XP
    exec "$P/bin/python" "$HERE/qalign_face.py" "$s" )
done
