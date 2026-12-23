#!/usr/bin/env python3
"""One check per environment: imports, weights and (where cheap) a model load. usage: check.py <name>"""
import os, sys
import common as C


def need(*paths):
    missing = [str(p) for p in paths if not os.path.exists(os.path.expanduser(str(p)))]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("torch sees no GPU (are you inside a GPU job?)")


def swap():
    gpu()
    import onnxruntime, insightface                                      # noqa: F401
    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        raise SystemExit("onnxruntime has no GPU support here")
    need(C.R / "weights/inswapper_128.onnx", C.R / "weights/adaface_ir101_ms1mv3.ckpt",
         C.R / "weights/magface_iresnet100.pth", "~/AdaFace", "~/MagFace", C.V / "v3_embed.py",
         C.V / "emb_v3/adaface_original.json", C.V / "emb_v3/magface_bgr_original.json")
    sys.path.insert(0, str(C.V))
    from v3_embed import load_adaface, load_magface, read_frames          # noqa: F401


def dp2():
    gpu()
    import dp2_run
    dp2_run.load_model()


def fams():
    gpu()
    W = C.WEIGHTS / "fams"
    need(W / "face-anon-simple/unet", W / "clip-vit-large-patch14/model.safetensors",
         W / "sd21/scheduler/scheduler_config.json", W / "sd21/vae", C.T / "code/face_anon_simple")
    sys.path.insert(0, str(C.T / "code/face_anon_simple"))
    import face_alignment                                                 # noqa: F401
    from src.diffusers.pipelines.referencenet.pipeline_referencenet import StableDiffusionReferenceNetPipeline  # noqa
    from utils.extractor import extract_faces                             # noqa: F401


def falco():
    gpu()
    import falco_run
    falco_run.check()


def ciagan():
    gpu()
    need(C.WEIGHTS / "ciagan/modelG.pth", C.T / "code/ciagan/source")
    import ciagan_run
    ciagan_run.load_generator()


def pose():
    gpu()
    import mediapipe, sixdrepnet, insightface                             # noqa: F401
    mediapipe.solutions.face_mesh.FACEMESH_LIPS                           # noqa: B018
    need(C.R / "veilbench/6DRepNet_300W_LP_AFLW2000.pth")


def qalign():
    gpu()
    import cv2                                                            # noqa: F401
    from transformers import AutoConfig
    AutoConfig.from_pretrained("q-future/one-align", trust_remote_code=True)


def vbench():
    gpu()
    need(C.WEIGHTS / "amt-s.pth", C.T / "code/VBench")
    from vbench.subject_consistency import subject_consistency            # noqa: F401
    from vbench.background_consistency import background_consistency      # noqa: F401
    from vbench.motion_smoothness import MotionSmoothness                 # noqa: F401


if __name__ == "__main__":
    {"swap": swap, "dp2": dp2, "fams": fams, "falco": falco, "ciagan": ciagan, "pose": pose, "qalign": qalign,
     "vbench": vbench}[sys.argv[1]]()
