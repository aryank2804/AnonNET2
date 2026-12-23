#!/usr/bin/env python3
"""Downloads every model file the pipeline needs into the weights folder (mounted at /weights). Env: flux.
Run once; files already there are not downloaded again. Needs a Hugging Face login (`anonymize login`) that has
accepted the licences of black-forest-labs/FLUX.1-dev and black-forest-labs/FLUX.1-Krea-dev.

Only the files the pipeline loads are fetched (about 50 GB):
  FLUX.1-dev        text encoders, tokenizers, VAE, scheduler (gen_faces_sets.py: text_encoder_2 + pipeline parts)
  FLUX.1-Krea-dev   transformer                                   (gen_faces_sets.py --model krea)
  Wan2.1-T2V-1.3B   T5 encoder, its tokenizer, VAE                (DreamID-V config swapface: t5/vae/tokenizer)
  DreamID-V         dreamidv.pth                                  (same URL as the cluster's dvx/setup.sh)
  FaceXFormer       ckpts/model.pt                                (same file as the cluster's setup_facexformer.sh)
  InsightFace       buffalo_l                                     (InsightFace's own downloader, as on the cluster)
Hugging Face files go to /weights/huggingface (the standard cache layout), InsightFace to /weights/insightface."""
import hashlib, json, os, sys, time
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

W = Path("/weights")
HF = [
    ("black-forest-labs/FLUX.1-dev", ["model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*",
                                      "tokenizer/*", "tokenizer_2/*", "vae/*"]),
    ("black-forest-labs/FLUX.1-Krea-dev", ["transformer/*"]),
    ("Wan-AI/Wan2.1-T2V-1.3B", ["Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*"]),
    ("XuGuo699/DreamID-V", ["dreamidv.pth"]),
    ("kartiknarayan/facexformer", ["ckpts/model.pt"]),
]
# sha256 of the cluster's models/wan2.1-1.3B/Wan2.1_VAE.pth, equal to the one Hugging Face shows for this file
KNOWN = {("Wan-AI/Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth"): "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"}
# sizes of the cluster's $R/.insightface/models/buffalo_l files
BUFFALO = {"1k3d68.onnx": 143607619, "2d106det.onnx": 5030888, "det_10g.onnx": 16923827,
           "genderage.onnx": 1322532, "w600k_r50.onnx": 174383860}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


if not os.access(W, os.W_OK):
    sys.exit("/weights is not writable: mount a folder of yours there (docker -v DIR:/weights, apptainer -B DIR:/weights)")

manifest = {"fetched": time.strftime("%Y-%m-%d %H:%M:%S"), "huggingface": {}}
for repo, patterns in HF:
    print(f"\n== {repo}  ({', '.join(patterns)})", flush=True)
    try:
        # branch main, so that the cache records it as main: the pipeline asks for main, offline
        path = snapshot_download(repo, allow_patterns=patterns)
    except (GatedRepoError, RepositoryNotFoundError) as e:
        sys.exit(f"\nCannot download {repo}: {type(e).__name__}.\nIf it is a FLUX repo: open https://huggingface.co/{repo} "
                 f"with the account you logged in with, accept the licence, then run fetch again.")
    rev = Path(path).name                         # the snapshot folder is named after the commit
    files = sorted(str(p.relative_to(path)) for p in Path(path).rglob("*") if p.is_file())
    size = sum((Path(path) / f).stat().st_size for f in files)
    print(f"   revision {rev}: {len(files)} files, {size / 1e9:.1f} GB", flush=True)
    manifest["huggingface"][repo] = {"revision": rev, "files": files, "bytes": size}
    for (r, f), want in KNOWN.items():
        if r == repo:
            got = sha256(Path(path) / f)
            print(f"   sha256 {f}: {'same as the cluster' if got == want else 'DIFFERENT from the cluster: ' + got}")
            manifest["huggingface"][repo]["sha256_" + f] = got

print("\n== InsightFace buffalo_l", flush=True)
from insightface.utils.storage import ensure_available  # the downloader FaceAnalysis(name="buffalo_l") calls
d = Path(ensure_available("models", "buffalo_l", root="~/.insightface"))
bad = {f: (d / f).stat().st_size if (d / f).exists() else None for f, n in BUFFALO.items()
       if not (d / f).exists() or (d / f).stat().st_size != n}
print("   sizes same as the cluster" if not bad else f"   DIFFERENT from the cluster: {bad}")
manifest["insightface_buffalo_l"] = {"dir": str(d), "sizes_match_cluster": not bad}

(W / "manifest.json").write_text(json.dumps(manifest, indent=1))
print("\nall weights in place; list of what was fetched: manifest.json in your weights folder")
