#!/usr/bin/env python3
"""FaceXFormer gender and race for many face crops, loading the model once. Env: facex.
Same model call and labels as anonnet2/run_facexformer.py."""
import json, sys
import torch
import torchvision.transforms as T
from PIL import Image

repo, ckpt, in_json, out_json = sys.argv[1:5]
sys.path.insert(0, repo)
from network import FaceXFormer  # noqa

RACE = ["White", "Black", "Asian", "Indian", "Others"]
GENDER = ["Male", "Female"]
model = FaceXFormer()
model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict_backbone"])
model = model.cuda().eval()
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

out = {}
for clip, crops in json.load(open(in_json)).items():
    genders, races = [], []
    for path in crops:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).cuda()
        with torch.no_grad():
            (_, _, _, _, _, g, r, _) = model(x, None, torch.tensor([4]).cuda())
        genders.append(GENDER[int(g[0].argmax())]); races.append(RACE[int(r[0].argmax())])
    out[clip] = {"gender": max(GENDER, key=genders.count), "race": max(RACE, key=races.count)}
json.dump(out, open(out_json, "w"), indent=1)
print(f"facex: {len(out)} clips")
