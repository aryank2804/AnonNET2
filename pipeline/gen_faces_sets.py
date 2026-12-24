#!/usr/bin/env python3
"""Step 1 of AnonNET2 v3: one synthetic face per clip.
Usage: gen_faces.py {pilot | list.txt} --model {dev|dev_lora|krea}
Attributes come from the clip itself, never from benchmark labels."""
import argparse, collections, csv, gc, hashlib, json, os, subprocess, time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image"))
from runtime import configure_ort, snapshot, transformer

import cv2, numpy as np, torch
from insightface.app import FaceAnalysis
configure_ort()
import prompt_bank as pb
from long_video import MAX_FRAMES, checked_lengths, decoded

ap = argparse.ArgumentParser()
ap.add_argument("clips")
ap.add_argument("--model", required=True, choices=["dev", "dev_lora", "krea"])
a = ap.parse_args()

R = Path(os.environ["R"]); W = R / os.environ.get("WORK", "anon2v3"); FACES = W / "faces"; CROPS = W / "crops"
FACES.mkdir(parents=True, exist_ok=True); CROPS.mkdir(exist_ok=True)
DEV, KREA = "black-forest-labs/FLUX.1-dev", "black-forest-labs/FLUX.1-Krea-dev"
LORA = "strangerzonehf/Flux-Super-Realism-LoRA"
GATE, TRIES = 0.3, 5

def h(s):
    return hashlib.sha256(s.encode()).hexdigest()

def pilot_list():
    """20 people x 2 clips, spread over the gender x race cells. Labels are used only to choose who is in the pilot."""
    path = W / "pilot40.txt"
    if not path.exists():
        clips = (R / "veilv3/run256.txt").read_text().split()
        lab = {r["id"]: r for r in csv.DictReader(open(R / "veilv3/v3_labels.csv"))}
        cells = collections.defaultdict(list)
        for i in sorted({c.split("__")[0] for c in clips}, key=h):
            cells[(lab[i]["gender"], lab[i]["race_group"])].append(i)
        ids = []
        while len(ids) < 20 and any(cells.values()):
            for k in sorted(cells):
                if cells[k] and len(ids) < 20:
                    ids.append(cells[k].pop(0))
        path.write_text("\n".join(c for i in ids for c in clips if c.startswith(i + "__")) + "\n")
    return path.read_text().split()

clips = pilot_list() if a.clips == "pilot" else Path(a.clips).read_text().split()
print(f"{len(clips)} clips, model {a.model}", flush=True)

# ---- who is in the clip (5 frames) ----
# only the three models used here (skips the landmark models), on the GPU
app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition", "genderage"],
                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))
print("face finder running on:", app.det_model.session.get_providers()[0], flush=True)

def biggest(img):
    faces = app.get(img)
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if faces else None

def padded(img, p):
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))

CACHE = W / "attrs.json"                      # saved after every clip, so a restart skips this work
saved = json.loads(CACHE.read_text()) if CACHE.exists() else {}

def save_cache():
    tmp = W / "attrs.json.tmp"
    tmp.write_text(json.dumps(saved))
    tmp.replace(CACHE)

new = [c for c in clips if c not in saved]
lengths = checked_lengths()
print(f"attributes: {len(clips) - len(new)} already saved, {len(new)} to do", flush=True)
t0 = time.time()
for n, clip in enumerate(new, 1):
    if n % 10 == 0:
        print(f"  looked at {n}/{len(new)} ({(time.time() - t0) / (n - 1):.1f} s per clip)", flush=True)
    cap = cv2.VideoCapture(str(R / os.environ.get("CLIPS", "veilv3/clips_81f") / f"{clip}.mp4"))
    length = lengths.get(clip, 0)
    if length > MAX_FRAMES:
        # Same five linspace positions, without retaining the entire source.
        selected = set(np.linspace(0, length - 1, 5).astype(int))
        frames = [f for i, f in enumerate(decoded(cap)) if i in selected]
        cap.release()
    else:
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    ages, embs, paths = [], [], []
    for k, i in enumerate(np.linspace(0, len(frames) - 1, 5).astype(int) if frames else []):
        img = padded(frames[i], 100)          # VoxCeleb crops are tight; the detector needs a border
        f = biggest(img)
        if f is None:
            continue
        x1, y1, x2, y2 = f.bbox
        mx, my = 0.35 * (x2 - x1), 0.35 * (y2 - y1)
        crop = img[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)]
        p = CROPS / f"{clip}_{k}.png"
        cv2.imwrite(str(p), crop)
        paths.append(str(p)); ages.append(float(f.age)); embs.append(f.normed_embedding)
    if not paths:
        print("NO FACE FOUND:", clip, flush=True)
        continue
    e = np.mean(embs, axis=0)
    saved[clip] = {"age_years": float(np.median(ages)), "emb": (e / np.linalg.norm(e)).tolist(), "crops": paths}
    save_cache()

# ---- gender and race (FaceXFormer, facex env) ----
need = {c: saved[c]["crops"] for c in clips if c in saved and "gender" not in saved[c]}
if need:
    repo = os.environ.get("FACEX_REPO") or next(
        (str(p) for pat in ("facexformer", "*/facexformer", "*/*/facexformer") for p in sorted(R.glob(pat))
         if (p / "network").exists()), None)
    assert repo, "FaceXFormer folder not found: set FACEX_REPO"
    ckpt = os.environ.get("FACEX_CKPT") or str(Path(repo) / "ckpts/model.pt")
    assert Path(ckpt).exists(), "FaceXFormer checkpoint not found: set FACEX_CKPT"
    (W / "facex_in.json").write_text(json.dumps(need))
    subprocess.run(["conda", "run", "--no-capture-output", "-n", "facex", "python",
                    str(Path(__file__).with_name("facex_batch.py")), repo, ckpt,
                    str(W / "facex_in.json"), str(W / "facex_out.json")], check=True)
    for clip, at in json.loads((W / "facex_out.json").read_text()).items():
        saved[clip].update(at)
    save_cache()

info = {c: {**saved[c], "emb": np.array(saved[c]["emb"], dtype=np.float32)} for c in clips if c in saved}
crops = {c: info[c]["crops"] for c in info}

jobs = {}
for clip, d in info.items():
    group = pb.age_group(d["age_years"])
    first = pb.build(clip, d["gender"], d["race"], group)
    seeds = [pb.build(clip, d["gender"], d["race"], group, t)["seed"] for t in range(TRIES)]
    jobs[clip] = {"prompt": first["prompt"], "seeds": seeds, "gender": d["gender"], "race": d["race"],
                  "age_years": d["age_years"], "group": group}

# ---- FLUX ----
from diffusers import BitsAndBytesConfig as DiffBnB, FluxPipeline, FluxTransformer2DModel
from huggingface_hub import list_repo_files
from transformers import BitsAndBytesConfig as TfBnB, T5EncoderModel

free_gb = torch.cuda.mem_get_info()[0] / 1024**3
FULL = free_gb >= 30
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print(f"{free_gb:.0f} GB free on GPU ->", "full quality" if FULL else "4-bit (compressed)", flush=True)

def quant(cls):
    if FULL:
        return {}
    return {"quantization_config": cls(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPE),
            "device_map": {"": 0}}

todo = [c for c in jobs if not (FACES / f"{c}.png").exists()]
if todo:
    dev = str(snapshot(DEV))
    t5 = T5EncoderModel.from_pretrained(str(Path(dev) / "text_encoder_2"), local_files_only=True, torch_dtype=DTYPE, **quant(TfBnB))
    enc = FluxPipeline.from_pretrained(dev, local_files_only=True, text_encoder_2=t5, transformer=None, vae=None, torch_dtype=DTYPE)
    enc.text_encoder.to("cuda")
    if FULL:
        enc.text_encoder_2.to("cuda")
    emb = {}
    with torch.no_grad():
        for c in todo:
            pe, pooled, _ = enc.encode_prompt(prompt=jobs[c]["prompt"], prompt_2=jobs[c]["prompt"], device="cuda",
                                              max_sequence_length=512)
            emb[c] = (pe.to(DTYPE).cpu(), pooled.to(DTYPE).cpu())
    del enc, t5; gc.collect(); torch.cuda.empty_cache()

    repo_id = KREA if a.model == "krea" else DEV
    tr = FluxTransformer2DModel.from_pretrained(transformer(repo_id), local_files_only=True, torch_dtype=DTYPE, **quant(DiffBnB))
    pipe = FluxPipeline.from_pretrained(dev, local_files_only=True, transformer=tr, text_encoder=None, text_encoder_2=None,
                                        tokenizer=None, tokenizer_2=None, torch_dtype=DTYPE)
    if FULL:
        pipe.transformer.to("cuda")
    pipe.vae.to("cuda"); pipe.vae.enable_tiling()
    if a.model == "dev_lora":
        weights = sorted(f for f in list_repo_files(LORA) if f.endswith(".safetensors"))
        pipe.load_lora_weights(LORA, weight_name=weights[-1])
    guidance = 4.5 if a.model == "krea" else 3.5

    log = open(W / "faces_log.jsonl", "a")
    for n, c in enumerate(todo, 1):
        best = None
        for t, seed in enumerate(jobs[c]["seeds"]):
            img = pipe(prompt_embeds=emb[c][0].to("cuda"), pooled_prompt_embeds=emb[c][1].to("cuda"), height=1024,
                       width=1024, guidance_scale=guidance, num_inference_steps=28,
                       generator=torch.Generator("cpu").manual_seed(seed)).images[0]
            bgr = np.array(img)[:, :, ::-1].copy()
            f = biggest(bgr) or biggest(padded(bgr, 256))
            if f is None:
                continue
            sim = float(np.dot(info[c]["emb"], f.normed_embedding))
            if best is None or sim < best[0]:
                best = (sim, t + 1, seed, img)
            if sim < GATE:
                break
        passed = best is not None and best[0] < GATE
        row = {"clip": c, "model": a.model, **{k: v for k, v in jobs[c].items() if k != "seeds"},
               "passed": passed, "sim": best and round(best[0], 4), "tries": best and best[1], "seed": best and best[2]}
        log.write(json.dumps(row) + "\n"); log.flush()
        if passed:
            best[3].save(W / "face.tmp.png")
            (W / "face.tmp.png").replace(FACES / f"{c}.png")
        print(f"[{n}/{len(todo)}] {c}: {jobs[c]['gender']} {jobs[c]['race']} {jobs[c]['age_years']:.0f}y "
              f"-> {'ok' if passed else 'FAILED GATE'}", flush=True)
print("faces ready:", sum((FACES / f"{c}.png").exists() for c in clips), "of", len(clips))

# ---- picture to check by eye: original frame | new face ----
tiles = []
for c in clips:
    new = cv2.imread(str(FACES / f"{c}.png"))
    if new is None or c not in jobs:
        continue
    old = cv2.imread(crops[c][len(crops[c]) // 2])
    pair = np.hstack([cv2.resize(old, (256, 256)), cv2.resize(new, (256, 256))])
    j = jobs[c]
    cv2.putText(pair, f"{j['gender']} {j['race']} {j['age_years']:.0f}y", (6, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 2)
    tiles.append(pair)
if tiles:
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(os.path.expanduser("~/pilot_faces.jpg"), sheet)
    print("picture to check: ~/pilot_faces.jpg")
