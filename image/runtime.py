"""Inference-only cache checks and InsightFace session configuration."""
import json
import os
from pathlib import Path


def snapshot(repo):
    from huggingface_hub import snapshot_download

    entry = json.loads(Path("/weights/manifest.json").read_text())["huggingface"][repo]
    root = Path(snapshot_download(repo, revision=entry["revision"], local_files_only=True))
    for name in entry["files"]:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    return root


def transformer(repo):
    folder = snapshot(repo) / "transformer"
    config = json.loads((folder / "config.json").read_text())
    if not config:
        raise ValueError(f"Empty config in {folder}")
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    shards = (set(json.loads(index.read_text())["weight_map"].values()) if index.exists()
              else {"diffusion_pytorch_model.safetensors"})
    if not shards:
        raise ValueError(f"Empty checkpoint index in {folder}")
    for name in shards:
        if not (folder / name).stat().st_size:
            raise ValueError(f"Empty shard: {name}")
    return str(folder)


def configure_ort():
    import onnxruntime as ort

    count = len(os.sched_getaffinity(0))
    allocation = os.getenv("SLURM_CPUS_PER_TASK", "")
    if allocation.isdigit():
        count = min(count, max(1, int(allocation)))
    # InsightFace constructs its own InferenceSession subclass without session options.
    original = ort.InferenceSession.__init__

    def init(self, path_or_bytes, sess_options=None, *args, **kwargs):
        options = sess_options or ort.SessionOptions()
        options.intra_op_num_threads = min(count, 4)
        options.inter_op_num_threads = 1
        original(self, path_or_bytes, options, *args, **kwargs)

    ort.InferenceSession.__init__ = init


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "display":
        import re

        quiet = re.compile(
            r"Applied providers:|find model:|model ignore:|set det-size:|"
            r"Loading (checkpoint shards|pipeline components|weights)|"
            r"Using a slow image processor|You set .add_prefix_space.|"
            r"Using NORM_RECT without IMAGE_DIMENSIONS|"
            r"A NumPy version .* is required for this version of SciPy|"
            r"^\s*warnings.warn\(.A NumPy version|^\s*(source \d+x|attributes:|facex:|faces ready:|"
            r"picture to check:|loading model|crop:|finished \d+|\d+ clips, model|"
            r"looked at \d+|\d+ GB free on GPU|filled face gaps|\[\d+/\d+\])"
        )
        for line in sys.stdin:
            if "CPUExecutionProvider" in line and "running on" in line:
                print("Warning: InsightFace is using the CPU.", flush=True)
            elif not quiet.search(line) and "face finder running on" not in line:
                print(line, end="", flush=True)
    elif sys.argv[1] == "paths":
        snapshot("black-forest-labs/FLUX.1-dev")
        transformer("black-forest-labs/FLUX.1-Krea-dev")
        buffalo = Path.home() / ".insightface/models/buffalo_l"
        for name in ("det_10g.onnx", "genderage.onnx", "w600k_r50.onnx"):
            if not (buffalo / name).stat().st_size:
                raise ValueError(f"Empty model: {name}")
        wan = snapshot("Wan-AI/Wan2.1-T2V-1.3B")
        dv = snapshot("XuGuo699/DreamID-V") / "dreamidv.pth"
        fx = snapshot("kartiknarayan/facexformer") / "ckpts/model.pt"
        print(wan, dv, fx)
