#!/usr/bin/env python3
"""Q-Align (one-align) quality and aesthetics: 8 frames per video, scored as images, averaged. Env: env_qalign.
The original clips are scored too (the paper's GT column)."""
import common as C

OUT = C.T / "raw/qalign"


def main():
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        "q-future/one-align", trust_remote_code=True, attn_implementation="eager",
        torch_dtype=torch.float16, device_map={"": "cuda:0"}).eval()

    def one(key):
        method, clip = key.split("/")
        frames, _ = C.read_video(C.METHODS[method] / f"{clip}.mp4")
        pick = [Image.fromarray(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB))
                for i in np.linspace(0, len(frames) - 1, 8, dtype=int)]
        res = {}
        for task in ("quality", "aesthetics"):           # the two task words in Q-Align's own instructions
            res[task] = float(model.score(pick, task_=task, input_="image").float().mean())
        C.write_json(OUT / method / f"{clip}.json", res)

    keys = [f"{m}/{c}" for m in C.methods_present() for c in C.available(m)]
    for m in C.methods_present():
        (C.T / "queue/qalign/locks" / m).mkdir(parents=True, exist_ok=True)
        (C.T / "queue/qalign/failed" / m).mkdir(parents=True, exist_ok=True)

    def done(k):
        m, c = k.split("/")
        out, src = OUT / m / f"{c}.json", C.METHODS[m] / f"{c}.mp4"
        return out.exists() and out.stat().st_mtime >= src.stat().st_mtime

    C.work(keys, done, one, C.T / "queue/qalign", "qalign")


if __name__ == "__main__":
    main()
