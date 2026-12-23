#!/usr/bin/env bash
# Re-identification scores for any anonymised folders, using your v3_embed.py and v3_attack.py.
#   bash score_sets.sh                       blur and pixelation on 256, mead, side
#   bash score_sets.sh swaps                 ours (later)
#   SETS="mead side" bash score_sets.sh swaps anonnet
# Videos are read from $R/anon2v3/<method>_<set> (ours on the 256: $R/anon2v3/swaps).
set -euo pipefail
export R=${R:-/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana}
export GLIBC_TUNABLES=glibc.rtld.execstack=2 PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH PYTHONPATH PYTHONNOUSERSITE
W=$R/anon2v3
PY=$R/envs/a2/bin/python
METHODS=${*:-blur pixelation}
SETS=${SETS:-256 mead side}
SP=$($PY -c "import site;print(site.getsitepackages()[0])")
for d in cublas cudnn cuda_runtime cuda_nvrtc cufft curand cusolver cusparse nvjitlink; do
  export LD_LIBRARY_PATH=$SP/nvidia/$d/lib:${LD_LIBRARY_PATH:-}
done
cd "$R/veilv3"

embed() {  # output folder, clip list csv, then NAME=DIR ... and the folder of originals
  local out=$1 sel=$2 orig=$3; shift 3
  local src=(); for s in "$@"; do src+=(--source "$s"); done
  $PY v3_embed.py --sel "$sel" --adaface-w "$R/weights/adaface_ir101_ms1mv3.ckpt" --adaface-code "$HOME/AdaFace" \
    --magface-w "$R/weights/magface_iresnet100.pth" --magface-code "$HOME/MagFace" --models adaface,magface_bgr \
    "${src[@]}" --fallback "$orig" --out "$out" | grep "done:"
}

for set in $SETS; do
  case $set in
    256)  SEL=$R/veilv3/v3_selection.csv;   LAB=$R/veilv3/v3_labels.csv; ORIG=$R/veilv3/clips_81f;   LIST=$R/veilv3/run256.txt ;;
    mead) SEL=$R/veilmead/selection.csv;    LAB=$R/veilmead/labels.csv;  ORIG=$R/veilmead/clips_81f; LIST=$R/veilmead/probes.txt ;;
    side) SEL=$R/veilside/selection.csv;    LAB=$R/veilside/labels.csv;  ORIG=$R/veilside/clips_81f; LIST=$R/veilside/probes.txt ;;
    *) echo "no identity labels for '$set', nothing to score"; continue ;;
  esac
  OUT=$W/privacy/scores/$set; mkdir -p "$OUT"
  echo; echo "######## $set"
  if [ $set = 256 ]; then
    GAL=$R/veilv3/emb_v3                       # originals were embedded earlier
  else
    GAL=$OUT
    [ -f "$OUT/magface_bgr_original.json" ] || embed "$OUT" "$SEL" "$ORIG" original="$ORIG"
  fi

  for method in original $METHODS; do
    if [ $method = original ]; then DIR=$ORIG
    elif [ $set = 256 ] && [ $method = swaps ]; then DIR=$W/swaps
    else DIR=$W/${method}_$set; fi

    # gallery = original clips; probes = only the listed clips that this method really has
    n=$($PY - "$SEL" "$LIST" "$DIR" "$OUT/$method" <<'PYEOF'
import csv, os, sys
sel, lst, d, out = sys.argv[1:]
rows = list(csv.DictReader(open(sel)))
want = set(open(lst).read().split())
probes = [r for r in rows if r["role"] == "probe" and r["clip"] in want and os.path.exists(f"{d}/{r['clip']}.mp4")]
for name, data in [("probe", probes), ("attack", [r for r in rows if r["role"] == "gallery"] + probes)]:
    with open(f"{out}_{name}.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(data)
print(len(probes))
PYEOF
)
    echo "$method: $n of $(grep -c . "$LIST") probe videos"
    if [ "$n" = 0 ]; then echo "  none in $DIR, skipped"; rm -f "$OUT"/result_*_$method.json; continue; fi
    if [ $method = original ]; then EMB=$GAL; else EMB=$OUT; embed "$OUT" "$OUT/${method}_probe.csv" "$ORIG" $method="$DIR"; fi
    for m in adaface magface_bgr; do
      $PY v3_attack.py --sel "$OUT/${method}_attack.csv" --labels "$LAB" --gallery "$GAL/${m}_original.json" \
        --probe "$EMB/${m}_$method.json" --out "$OUT/result_${m}_$method.json" > /dev/null
    done
  done
done

$PY - "$W/privacy/scores" "$SETS" "original $METHODS" <<'PYEOF' | tee "$W/privacy/scores/summary.txt"
import json, os, sys
root, sets, methods = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
print("\nset   method       attacker     probes  rank-1 [95% CI]        EER [95% CI]          chance rank-1")
angles = []
for s in sets:
    for method in methods:
        for m in ("adaface", "magface_bgr"):
            p = f"{root}/{s}/result_{m}_{method}.json"
            if not os.path.exists(p):
                continue
            d = json.load(open(p)); o, ci = d["overall"], d["ci95"]
            print(f"{s:5s} {method:12s} {m.split('_')[0]:10s} {d['n_probes']:6d}  "
                  f"{o['rank1']:.3f} [{ci['rank1'][0]:.3f},{ci['rank1'][1]:.3f}]  "
                  f"{o['eer']:.3f} [{ci['eer'][0]:.3f},{ci['eer'][1]:.3f}]   {1 / d['n_gallery']:.3f}")
            if s == "mead":
                for a, v in sorted(d.get("by_probe_pose_proxy", {}).items(), key=lambda x: int(x[0])):
                    angles.append(f"  {method:12s} {m.split('_')[0]:10s} {a:>2s} deg  n={v['n_probes']:3d}  rank-1 {v['rank1']:.3f}  EER {v['eer']:.3f}")
if angles:
    print("\nMEAD by head angle"); print("\n".join(angles))
PYEOF
echo; echo "saved: $W/privacy/scores/summary.txt"
