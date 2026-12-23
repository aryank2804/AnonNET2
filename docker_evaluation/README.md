# VEIL-Bench: evaluation of video face anonymization (Docker)

Scores anonymized videos on the seven VEIL-Bench sets with the measurements of the paper: re-identification by
AdaFace and MagFace, head pose and expression, mouth and eye motion, background change, attribute preservation,
temporal stability, Q-Align and VBench.

| set | clips | source dataset |
|---|---|---|
| `256` | 256 (+ gallery) | VoxCeleb2 (dev and test) |
| `side` | 48 (+ gallery) | VoxCeleb2 (test) |
| `mead` | 96 (+ gallery) | MEAD |
| `ava` | 150 | AVA-ActiveSpeaker (val) |
| `hdtf` | 50 | [HDTF](https://github.com/MRzzm/HDTF) |
| `pexels` | 100 | Pexels videos listed by HumanVid (downloaded automatically) |
| `tiktok` | 100 | HDNet TikTok dataset |

## Requirements

- Linux, Docker with the NVIDIA Container Toolkit
- NVIDIA GPU with at least 40 GB memory, driver 580 or newer
- About 30 GB for the image, 20 GB for the models, and your copies of the datasets above

## 1. Build the image and download the models (once)

```bash
docker build -t veilbench .
W=/path/to/weights; mkdir -p $W
docker run --rm --user $(id -u):$(id -g) -v $W:/weights veilbench fetch
```

## 2. Cut the benchmark clips from your datasets (once)

The clips cannot be distributed; this cuts exactly the benchmark clips from your own downloads.
Put (or link) each dataset under one folder:

```
DATA/voxceleb2/mp4/<id>/<video>/<utt>.mp4          VoxCeleb2 test
DATA/voxceleb2/dev/mp4/<id>/<video>/<utt>.mp4      VoxCeleb2 dev
DATA/mead/<actor>/video/<view>/neutral/level_1/<n>.mp4
DATA/ava/<video file>                               AVA-ActiveSpeaker val videos
DATA/hdtf/<name>.mp4                                HDTF clips, e.g. WRA_LisaMurkowski0_000.mp4
DATA/tiktok/<seq_...>/YouTube.mp4                   TikTok_Raw_Videos of the HDNet TikTok dataset
```

```bash
B=/path/to/bench; mkdir -p $B
docker run --rm --user $(id -u):$(id -g) -v DATA:/data:ro -v $B:/bench veilbench build 256 side mead ava hdtf pexels tiktok
```

Clips go to `$B/<set>/clips_81f/<clip>.mp4`.

HDTF is distributed as YouTube links with time stamps and face windows; download and split it with the scripts of the
[HDTF repository](https://github.com/MRzzm/HDTF), which name each clip after its video and clip index, e.g. `WRA_LisaMurkowski0_000.mp4`. The benchmark clips
are the first 81 frames of 50 of those, so a copy processed differently gives slightly different clips.

## 3. Anonymize the clips with your method

For every clip of `$B/<set>/clips_81f`, write your result as `VIDEOS/<set>/<clip>.mp4`, with the same size and number
of frames as the clip. (Output of the AnonNET2 image, `<clip>_anonymized.mp4`, is accepted as is.)

## 4. Score

```bash
docker run --rm --gpus all --user $(id -u):$(id -g) \
  -v $W:/weights -v $B:/bench:ro -v VIDEOS:/videos:ro -v /path/to/results:/out \
  veilbench score 256 side mead ava hdtf pexels tiktok
```

Results are in `/out/<set>/` as text tables; in every table **your method is the row `ours` (or `swaps`)** and
`original` is the unchanged clip. A full run takes many hours. It can be stopped and started again with the same
command: finished work is kept in `/out/_work`. To run only some measurements, add `--stages "..."`
(`veilbench help` lists them).

| file | content |
|---|---|
| `privacy.txt` | rank-1 and EER of AdaFace and MagFace (256, side, mead) |
| `report.txt` | T1/T2/T3a privacy, identity consistency, pose and expression error, Q-Align, VBench |
| `topk.txt` | rank-1/5/10/20 identification (256, side, mead) |
| `quality.txt` | mouth and eye motion, gaze, head pose, background, sharpness, flicker |
| `ssim_outside.txt` | SSIM/PSNR outside the face |
| `attributes.txt` | age, gender, ethnicity kept (DeepFace) |
| `videonative.txt`, `warp.txt` | untouched frames, flicker, warping error |
| `face_quality.txt`, `qalign_face.txt` | face-only quality |
| `stratify.txt` | results by head angle, face size, gender, ethnicity, age |
| `privacy_utility_*.pdf` | privacy-utility plots (256) |

## Without Docker (Apptainer)

```bash
docker save veilbench -o veilbench.tar && apptainer build veilbench.sif docker-archive://veilbench.tar
apptainer run --nv -B $W:/weights -B $B:/bench -B VIDEOS:/videos -B /path/to/results:/out veilbench.sif score 256
```

## Licences

The datasets keep their own licences. AdaFace, MagFace, 6DRepNet, Q-Align, VBench, DeepFace and InsightFace models are
downloaded from their authors and keep their licences; InsightFace models are for non-commercial research only.
