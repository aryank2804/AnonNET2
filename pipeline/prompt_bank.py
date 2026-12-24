"""Prompt bank for AnonNET2 step 1. Same clip_id + attempt always gives the same prompt and seed."""
import hashlib

TEMPLATES = [
    "A realistic candid photo of {who} in {his} {decade}, looking straight at the camera, relaxed face, mouth closed, soft even indoor light, plain light background, natural skin texture.",
    "A realistic head-and-shoulders photo of {who} in {his} {decade}, facing the camera with a neutral expression and closed mouth, soft daylight, plain wall behind, natural skin.",
    "An unretouched portrait photo of {who} in {his} {decade}, calm neutral face, lips closed, eyes on the camera, even lighting, plain pale background, visible skin texture.",
    "A realistic ID-style photo of {who} in {his} {decade}, front view, neutral expression, mouth closed, flat even light, plain white background, natural skin texture.",
    "A realistic photo of {who} in {his} {decade} looking directly into the camera with a relaxed face and closed mouth, soft diffused light, plain background, natural skin.",
    "A realistic everyday snapshot of {who} in {his} {decade}, facing forward, serious calm face, mouth closed, gentle even light, simple light background, true-to-life skin.",
    "A realistic close-up photo of {who} in {his} {decade}, straight-on view, relaxed neutral expression, closed lips, soft window light from the front, plain background, real skin pores.",
    "A documentary-style photo of {who} in {his} {decade}, looking at the camera, face at rest, mouth closed, even natural light, uncluttered light background, unretouched skin.",
    "A realistic staff photo of {who} in {his} {decade}, head straight, neutral face, mouth closed, soft even office light, plain grey background, natural complexion.",
    "A realistic front-facing photo of {who} in {his} {decade}, neutral and relaxed expression, lips together, balanced soft light on both sides, plain light background, natural skin detail.",
    "A realistic amateur photo of {who} in {his} {decade}, looking into the lens, calm face, mouth closed, ordinary even indoor light, blank light wall, natural skin.",
    "A realistic photo of {who} in {his} {decade} posing for a plain headshot, eyes forward, neutral face, mouth closed, soft even light, plain background, natural skin texture.",
]

DECADES = {"young": ["twenties", "thirties"], "old": ["forties", "fifties", "sixties"]}

# keys are FaceXFormer's five race classes
RACE_WORDS = {
    "White":  ["White"],
    "Black":  ["Black"],
    "Asian":  ["East Asian"],
    "Indian": ["South Asian", "Indian"],
    "Others": ["Middle Eastern", "Latin"],   # "Latin" becomes Latino / Latina
}


def age_group(years):
    return "young" if years < 40 else "old"


def build(clip_id, gender, race, group, attempt=0):
    """gender: 'Male'/'Female'; race: a key of RACE_WORDS; group: 'young'/'old'."""
    h = hashlib.sha256(f"{clip_id}|{attempt}".encode()).digest()
    pick = lambda options, i: options[int.from_bytes(h[i:i + 4], "big") % len(options)]
    female = {"Female": True, "Male": False}[gender]
    word = pick(RACE_WORDS[race], 4)
    if word == "Latin":
        word = "Latina" if female else "Latino"
    article = "an" if word[0] in "AEIOU" else "a"
    who = f"{article} {word} {'woman' if female else 'man'}"
    t = int.from_bytes(h[8:12], "big") % len(TEMPLATES)
    prompt = TEMPLATES[t].format(who=who, his="her" if female else "his", decade=pick(DECADES[group], 12))
    return {"prompt": prompt, "seed": int.from_bytes(h[0:4], "big") % (2**31), "template": t}
