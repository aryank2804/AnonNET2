# AnonNET2: video anonymization (Docker)

Replaces the face in a video with a synthetic face of the same apparent gender, ethnicity and age group.
A video must show **one person** and be **at most 81 frames** long; other videos are refused.

**[Project page](https://anilegin.github.io/anonnet2-project-website/)** · **[Paper (PDF)](https://anilegin.github.io/anonnet2-project-website/assets/paper/AnonNET2.pdf)**

## Requirements

- Linux, Docker with the NVIDIA Container Toolkit
- NVIDIA GPU, Ampere or newer, with at least 30 GB free memory (A100, A40, A6000 class)
- A Hugging Face account that has accepted the licences of
  [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and
  [FLUX.1-Krea-dev](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev), and an access token (read access)

## Build

```bash
docker build -t anonnet2 .
```

## Download the models (once, about 50 GB)

```bash
W=/path/to/weights; mkdir -p $W
docker run --rm -it --user $(id -u):$(id -g) -v $W:/weights anonnet2 login    # paste your Hugging Face token
docker run --rm     --user $(id -u):$(id -g) -v $W:/weights anonnet2 fetch
```

The token is saved in your weights folder; keep it private.

## Run

```bash
docker run --rm --gpus all --user $(id -u):$(id -g) \
  -v $W:/weights -v /path/to/videos:/in:ro -v /path/to/results:/out \
  anonnet2 run /in
```

`run /in` processes every video in the folder; `run /in/a.mp4 /in/b.mov` processes only those.
To check your setup first, run `anonnet2 selftest` with the same `/weights` and `/out` folders.

For each input `NAME` you get, in `/out`:

| file | content |
|---|---|
| `NAME_anonymized.mp4` | the anonymized video (no sound) |
| `NAME_newface.png` | the synthetic face used |
| `NAME_report.json` | input check, prompt, seed, identity score; or why the video was refused |

Inference runs offline using the revisions in `/weights/manifest.json`. Each run writes a diagnostic
log in the output directory. The NumPy 1.26.4 / SciPy compatibility warning is retained there.

Options for `run`:

| option | effect |
|---|---|
| `--verbose` | show detailed diagnostics on the terminal |
| `--keep-audio` | keep the original sound |
| `--max-gap N` | frames in a row the face may be lost and filled in (default 8) |
| `--no-crop-retry` | do not retry small faces on a crop around the face |
| `--allow-4bit` | run with less than 30 GB free GPU memory (FLUX in 4-bit; faces will differ) |

The synthetic face depends on the file name: the same name always gives the same face.

## Without Docker (Apptainer)

```bash
docker save anonnet2 -o anonnet2.tar && apptainer build anonnet2.sif docker-archive://anonnet2.tar
apptainer run --nv -B $W:/weights -B /path/to/videos:/in -B /path/to/results:/out anonnet2.sif run /in
```

## Licences

FLUX.1-dev and FLUX.1-Krea-dev: FLUX.1 [dev] non-commercial licence. InsightFace models: non-commercial research only.
