#!/usr/bin/env bash
# R2.15 (top-k identification) and R2.22 (privacy-utility plots). CPU only, a few minutes. Reads only existing results.
#   bash ~/r215/run_r215_r222.sh
# Output: $R/anon2v3/topk/{summary.txt,cmc.csv}  and  $R/anon2v3/privacy_utility/{privacy_utility_*.pdf,png,points.csv}
export R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
export GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONUNBUFFERED=1
unset PYTHONPATH LD_LIBRARY_PATH PYTHONNOUSERSITE
D=$(cd "$(dirname "$0")" && pwd)
PY=""
for p in "$R/envs/a2/bin/python" "$R/envs/env_qalign/bin/python"; do
  [ -x "$p" ] && "$p" -c "import numpy, matplotlib" 2>/dev/null && { PY=$p; break; }
done
[ -n "$PY" ] || { echo "no python with numpy and matplotlib found in a2 or env_qalign; tell Claude"; exit 1; }
echo "python: $PY"
echo "== R2.15 top-k"; "$PY" "$D/topk.py" || exit 1
echo; echo "== R2.22 privacy-utility plots"; "$PY" "$D/privacy_utility.py"
