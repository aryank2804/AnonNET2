#!/usr/bin/env bash
# quality_check.py (mouth, eyes, gaze, pose, background, sharpness, flicker) on MEAD, side, AVA and HDTF.
# quality_check.py only reads originals from $R/veilv3/clips_81f, so each set gets a private copy of $R
# in which that folder points at the set's own clips. CPU only. Resumable: a method is redone only if its video count changed.
#   bash veil_quality_sets.sh                 all sets, all methods that have videos
#   bash veil_quality_sets.sh mead side       only these sets
# Results: $R/anon2v3/quality_sets/<set>/<method>.csv and .txt (the printed averages)
export R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
export GLIBC_TUNABLES=glibc.rtld.execstack=2
unset LD_LIBRARY_PATH PYTHONNOUSERSITE PYTHONPATH
W=$R/anon2v3; OUT=$W/quality_sets
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null
type module >/dev/null 2>&1 && module load conda 2>/dev/null
command -v conda >/dev/null || { echo "conda not found: run 'module load conda' first"; exit 1; }
[ -f "$W/quality_check.py" ] || { echo "no $W/quality_check.py: cp ~/quality_check.py $W/"; exit 1; }
grep -q "VIDS" "$W/quality_check.py" || { echo "$W/quality_check.py is the old version (no videos-folder argument). Copy the newest one there."; exit 1; }
SETS=${*:-mead side ava hdtf}
clipdir() { case $1 in mead) echo veilmead/clips_81f;; side) echo veilside/clips_81f;; ava) echo veilwild/clips_v2;; hdtf) echo veilhdtf/clips_81f;; tiktok) echo veiltiktok/clips_81f;; pexels) echo veilpexels/clips_81f;; *) echo "";; esac; }
for s in $SETS; do
  d=$(clipdir $s); [ -n "$d" ] || { echo "unknown set: $s"; exit 1; }
  L=$W/sets/$s/list.txt; [ -s "$L" ] || { echo "$s: no clip list at $L"; continue; }
  F=$W/qfake/$s; mkdir -p "$F/anon2v3/quality" "$F/veilv3" "$OUT/$s"
  for x in "$R"/veilv3/*; do [ "$(basename "$x")" = clips_81f ] || ln -sfn "$x" "$F/veilv3/$(basename "$x")"; done
  ln -sfn "$R/$d" "$F/veilv3/clips_81f"; ln -sfn "$R/veilbench" "$F/veilbench"
  for m in swaps anonnet blur pixelation inswapper deepprivacy2 ciagan; do
    V=$W/${m}_$s; [ "$m" = swaps ] && V=$W/swaps_$s
    n=$(find -L "$V" -maxdepth 1 -name '*.mp4' -type f 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] || { echo "$s $m: no videos yet, skipped"; continue; }
    [ "$(cat "$OUT/$s/$m.n" 2>/dev/null)" = "$n" ] && { echo "$s $m: $n videos, already scored"; continue; }
    # only clips that have a video, so unfinished sets are scored on what exists
    grep -v '^$' "$L" | while read -r c; do [ -e "$V/$c.mp4" ] && echo "$c"; done > "$F/list_$m.txt"
    echo "== $s $m: $n videos"; rm -f "$F"/anon2v3/quality/*.csv
    R=$F SIXD=$R/veilbench/6DRepNet_300W_LP_AFLW2000.pth conda run --no-capture-output -n bench \
      python "$W/quality_check.py" "$F/list_$m.txt" "$V" 2>&1 | tee "$OUT/$s/$m.txt" | sed -n '/===/,/weakest/p'
    csv=$(ls -t "$F"/anon2v3/quality/*.csv 2>/dev/null | head -1)
    [ -n "$csv" ] && cp "$csv" "$OUT/$s/$m.csv" && echo "$n" > "$OUT/$s/$m.n" || echo "$s $m: no csv written, see $OUT/$s/$m.txt"
  done
done
echo; echo "done. next: bash veil_all.sh collect, then bash veil_all.sh pick"
