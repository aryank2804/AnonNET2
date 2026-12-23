#!/usr/bin/env bash
# The paper's tests on MEAD, side-angle, AVA and HDTF, with the same scripts as the 256.
# Stages (STAGES="..." to choose; default: tests report ssim):
#   tests   go.sh: embeddings, head pose, expression, Q-Align, VBench (+DINO step)         GPU
#   report  go.sh report: identity consistency, pose/expression tables, Q-Align, VBench    any
#   ssim    ssim_outside.py: SSIM/PSNR with the face (and the head) masked out              GPU helps, CPU works
#   attrs   attributes_check.py: age/gender/ethnicity kept (DeepFace)                       CPU node, env anonnet
# The scripts only know the 256, so each set gets a private copy of $R in which the 256's names point at that set
# (veilv3/run256.txt, clips_81f, v3_selection.csv, v3_labels.csv, swaps, anonnet_videos, blur_256, pixelation_256).
# Every result folder of the copy is its own, so nothing of the 256 is ever overwritten. Resumable.
#   bash veil_evals.sh                    all four sets
#   STAGES=attrs bash veil_evals.sh mead  one stage, one set
# Output: $R/anon2v3/veil_evals/<set>/{report.txt,ssim.txt,attributes.txt}
# Privacy (re-identification) is separate: score_sets.sh (MEAD and side only).
export R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
GO=${GO:-$HOME/tbiom_gpu}; SSIM_PY=${SSIM_PY:-$HOME/ssim_outside.py}; ATTR_PY=${ATTR_PY:-$HOME/attributes_check.py}
STAGES=${STAGES:-tests report ssim}
SETS=${*:-mead side ava hdtf}
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
clipdir() { case $1 in mead) echo veilmead/clips_81f;; side) echo veilside/clips_81f;; ava) echo veilwild/clips_v2;; hdtf) echo veilhdtf/clips_81f;; tiktok) echo veiltiktok/clips_81f;; pexels) echo veilpexels/clips_81f;; *) echo "";; esac; }
subdir()  { case $1 in mead) echo veilmead;; side) echo veilside;; *) echo "";; esac; }
has tests  && { [ -x "$GO/go.sh" ] || { echo "no go.sh in $GO (unzip tbiom_gpu.zip there first)"; exit 1; }; }
has ssim   && { [ -f "$SSIM_PY" ] || { echo "no $SSIM_PY (scp ssim_outside.py to ~)"; exit 1; }; }
has attrs  && { [ -f "$ATTR_PY" ] || { echo "no $ATTR_PY (scp attributes_check.py to ~)"; exit 1; }; }

in_a2() {   # run a python script in the a2 environment the way go.sh does
  local P=$R/envs/a2 SP libs="" d
  SP=$("$P/bin/python" -c "import site;print(site.getsitepackages()[0])")
  for d in "$SP"/nvidia/*/lib; do [ -d "$d" ] && libs="$d:$libs"; done
  ( unset PYTHONPATH LD_LIBRARY_PATH; export LD_LIBRARY_PATH=$libs GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONUNBUFFERED=1; exec "$P/bin/python" "$@" )
}

for s in $SETS; do
  d=$(clipdir $s); [ -n "$d" ] || { echo "unknown set: $s"; exit 1; }
  L=$R/anon2v3/sets/$s/list.txt; [ -s "$L" ] || { echo "$s: no clip list at $L"; continue; }
  F=$R/evalfake/$s; sd=$(subdir $s); mkdir -p "$F/veilv3" "$F/anon2v3" "$F/tbiom" "$F/scripts" "$F/extra"
  # top of $R, except the folders we replace
  for x in "$R"/*; do b=$(basename "$x"); case $b in veilv3|anon2v3|tbiom|evalfake) ;; *) ln -sfn "$x" "$F/$b";; esac; done
  # veilv3: real contents except what differs per set
  for x in "$R"/veilv3/*; do b=$(basename "$x"); case $b in clips_81f|run256.txt|v3_selection.csv|v3_labels.csv) ;; *) ln -sfn "$x" "$F/veilv3/$b";; esac; done
  ln -sfn "$R/$d" "$F/veilv3/clips_81f"
  grep -v '^$' "$L" > "$F/veilv3/run256.txt"
  rm -f "$F/veilv3/v3_selection.csv" "$F/veilv3/v3_labels.csv"
  python3 - "$R" "$sd" "$F" <<'PY'
import csv, sys
from pathlib import Path
R, sd, F = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
clips = (F / "veilv3/run256.txt").read_text().split()
sel = R / sd / "selection.csv" if sd else None
if sel and sel.exists():
    rows = list(csv.DictReader(open(sel)))
    (F / "veilv3/v3_selection.csv").write_text("clip,id,role\n" + "".join(f"{r['clip']},{r['id']},{r.get('role', 'probe')}\n" for r in rows))
else:
    (F / "veilv3/v3_selection.csv").write_text("clip,id,role\n" + "".join(f"{c},{c},probe\n" for c in clips))
lab, g = R / sd / "labels.csv" if sd else None, {}
if lab and lab.exists():
    for r in csv.DictReader(open(lab)):
        v = str(r.get("gender", "")).strip().lower()
        g[r["id"]] = "Male" if v in ("m", "male", "man") else "Female" if v in ("f", "female", "woman") else "n/a"
else:
    g = {c: "n/a" for c in clips}
(F / "veilv3/v3_labels.csv").write_text("id,gender\n" + "".join(f"{i},{v}\n" for i, v in g.items()))
print("gender labels:", sum(v != "n/a" for v in g.values()), "of", len(g))
PY
  # method folders: only these, so no result folder of the real 256 is visible
  for x in swaps:swaps_$s anonnet_videos:anonnet_$s blur_256:blur_$s pixelation_256:pixelation_$s; do ln -sfn "$R/anon2v3/${x#*:}" "$F/anon2v3/${x%%:*}"; done
  [ -d "$R/anon2v3/faces" ] && ln -sfn "$R/anon2v3/faces" "$F/anon2v3/faces"
  # tbiom: weights, code and extra packages shared; raw, queue, logs and report are this set's own
  for x in "$R"/tbiom/*; do b=$(basename "$x"); case $b in raw|queue|logs|report.txt|report.json|falco_try) ;; *) ln -sfn "$x" "$F/tbiom/$b";; esac; done
  echo; echo "################ $s: $(grep -c . "$F/veilv3/run256.txt") clips   stages: $STAGES"
  for m in swaps anonnet blur pixelation; do printf '   %-10s %s videos\n' $m "$(find -L "$R/anon2v3/${m}_$s" -maxdepth 1 -name '*.mp4' -type f 2>/dev/null | wc -l)"; done
  mkdir -p "$R/anon2v3/veil_evals/$s"
  if has tests || has report; then
    cp -r "$GO"/. "$F/scripts/"; rm -rf "$F/scripts/__pycache__"
    [ -f "$F/scripts/report_orig.py" ] || mv "$F/scripts/report.py" "$F/scripts/report_orig.py"
    cat > "$F/scripts/report.py" <<'PY'
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report_orig as r
r.privacy = lambda *a, **k: r.say("privacy: scored separately (score_sets.sh); the report's own privacy part needs the 256's gallery files")
r.main()
PY
  fi
  has tests  && { echo "== $s: tests";  R=$F bash "$F/scripts/go.sh" tests; }
  has report && { echo "== $s: report"; R=$F bash "$F/scripts/go.sh" report && cp "$F"/tbiom/report.txt "$F"/tbiom/report.json "$R/anon2v3/veil_evals/$s/" 2>/dev/null; }
  if has ssim; then
    echo "== $s: ssim (face and head masked out)"
    R=$F in_a2 "$SSIM_PY" && cp "$F/anon2v3/ssim_outside/summary.txt" "$R/anon2v3/veil_evals/$s/ssim.txt"
  fi
  if has attrs; then
    echo "== $s: attributes (DeepFace)"
    # same script; where a set has no gender labels, the 'gender right' column prints n/a instead of 0%
    python3 - "$ATTR_PY" "$F/extra/attributes_check.py" <<'PY'
import sys
s = open(sys.argv[1]).read()
a = '    t = cell([p[c]["gender"] == truth[owner[c]] for c in common])'
assert s.count(a) == 1, "attributes_check.py changed: gender line not found"
s = s.replace(a, '    t = "n/a (no labels)" if all(v == "n/a" for v in truth.values()) else cell([p[c]["gender"] == truth[owner[c]] for c in common])')
open(sys.argv[2], "w").write(s)
PY
    ( type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null; type module >/dev/null 2>&1 && module load conda 2>/dev/null
      unset LD_LIBRARY_PATH PYTHONPATH; export GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONUNBUFFERED=1
      R=$F conda run --no-capture-output -n anonnet python "$F/extra/attributes_check.py" ) \
      && cp "$F/anon2v3/attributes/summary.txt" "$R/anon2v3/veil_evals/$s/attributes.txt"
  fi
done
echo; echo "done. results: $R/anon2v3/veil_evals/<set>/"
