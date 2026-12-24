<h1 align="center">AnonNET2: Robust Video Face Anonymization with Standardized Privacy Evaluation</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-yellow" alt="MIT License"></a>
  <a href="https://anilegin.github.io/anonnet2-project-website/assets/paper/AnonNET2.pdf"><img src="https://img.shields.io/badge/Paper-AnonNET2-red" alt="Paper"></a>
  <a href="https://anilegin.github.io/anonnet2-project-website/"><img src="https://img.shields.io/badge/Project-AnonNET2-green" alt="Project page"></a>
  <a href="https://github.com/anilegin/VEIL-Bench"><img src="https://img.shields.io/badge/Benchmark-VEIL--Bench-purple" alt="VEIL-Bench evaluation repository"></a>
  <a href="https://github.com/aryank2804/AnonNET2/pkgs/container/anonnet2"><img src="https://img.shields.io/badge/GHCR-anonnet2-blue" alt="Container image"></a>
  <a href="https://github.com/aryank2804/AnonNET2"><img src="https://img.shields.io/github/stars/aryank2804/AnonNET2" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="https://aryank2804.github.io">Aryan Khurana</a><sup>1,3</sup>,
  <a href="https://anilegin.com">Anil Egin</a><sup>2</sup>,
  <a href="https://www.michalbalazia.com/">Michal Balazia</a><sup>1</sup>,
  Vinay Chamola<sup>3</sup>,
  <a href="https://www-sop.inria.fr/members/Antitza.Dantcheva/">Antitza Dantcheva</a><sup>1</sup>
  <br>
  <sup>1</sup> Inria, Université Côte d’Azur ·
  <sup>2</sup> Sapienza University of Rome ·
  <sup>3</sup> BITS Pilani
</p>

<p align="center">
  <img src="./assets/inria-logo.png" alt="Inria" height="50">
  <img src="./assets/sapienza-transparent.png" alt="Sapienza University of Rome" height="50">
  <img src="./assets/BITS_Pilani-Logo.svg.webp" alt="Birla Institute of Technology and Science, Pilani" height="50">
</p>

**AnonNET2** replaces the face of one person in a video with a synthetic identity while preserving facial expression, head motion, pose, and scene context. This repository provides the inference pipeline. See the [project page](https://anilegin.github.io/anonnet2-project-website/) for video examples and evaluation results.

We introduced [VEIL-Bench](https://github.com/anilegin/VEIL-Bench) in the AnonNET2 paper to compare video face anonymization methods. You can use it to evaluate AnonNET2 or your own method across seven benchmark sets and see how well each protects identity while preserving facial motion, visual quality, and the surrounding scene.

## How it works

- **Face analysis.** InsightFace detects the face and FaceXFormer estimates apparent age, gender, and ethnicity.
- **Synthetic identity.** FLUX.1 Krea generates a face conditioned on those attributes. An ArcFace similarity check screens candidates against the input identity.
- **Video anonymization.** DreamID-V uses pose and mask information to transfer the synthetic face into the video. AnonNET2 can fill short tracking gaps and retry difficult clips with a tighter crop.

<p align="center">
  <img src="./assets/pipeline.png" alt="AnonNET2 pipeline from input video through synthetic identity generation to anonymized video" width="100%">
</p>

## Requirements

- Linux with an NVIDIA Ampere or newer GPU and at least 30 GB of free GPU memory for full quality.
- Docker with the NVIDIA Container Toolkit, or Apptainer with NVIDIA GPU support.
- A Hugging Face read token and accepted licences for [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [FLUX.1-Krea-dev](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev).

Each clip must show **one person**. AnonNET2 checks the entire video and refuses clips with multiple faces in any frame.

### Long videos

The same command handles all lengths. AnonNET2 counts decoded frames at the source frame rate. Up to 81 frames use the original single generation. From 82 frames onward, DreamID-V processes overlapping windows sequentially.

AnonNET2 selects one synthetic face per video and uses the same `NAME_newface.png` reference and seed for every window. The swap process loads DreamID-V once and reuses it across windows and clips. Each window requires a generation pass, and model offloading can move weights between CPU and GPU.

If tracking fails, the crop retry reuses completed windows and runs DreamID-V only for missing windows. It uses a crop based on the affected window when at least five face detections are available, otherwise it uses the clip-wide crop. The default limit of eight consecutive missing frames still applies. If a window fails again, AnonNET2 refuses the clip.

Use `--keep-work` to retain the work directory printed at exit. Under `R/anon2v3/work/out/NAME/windows/`, each directory is named after its zero-based starting frame. It contains the generated `result_hr.mp4`, crop coordinates in `crop.txt`, and separate `initial/` and `retry/` folders for inputs, poses and masks. Final assembly reads these saved results in order. The work directory also contains sensitive face data.

Each generation uses at most 81 frames and advances by 73. For example, a 155-frame video uses frames 1–81, 74–154 and 147–155. The first eight source frames in each later window provide context. AnonNET2 discards their generated copies and appends the remaining frames without blending. When necessary, it repeats the last input frame to reach a length of `4n + 1` and removes the padding from the output. Inspect boundaries for possible changes in appearance.

This independent implementation follows the overlap procedure in [Goldlionren's Apache-2.0 DreamID-V sampler](https://github.com/Goldlionren/ComfyUI_JR_DreamID-V/blob/main/nodes.py), a fork of HM-RunningHub's work. It includes no ComfyUI code or dependencies. [DreamID-V issue 18](https://github.com/bytedance/DreamID-V/issues/18) discusses identity drift and weighting shared frames. Here the earlier window supplies all shared output frames.

## Storage requirements

- Docker image (uncompressed) — approximately 17 GB.
- Singularity or Apptainer image — approximately 8 GiB.
- Model weights (downloaded separately) — approximately 51 GiB.

We recommend **at least 100 GiB of free disk space** to accommodate the image, weights, temporary files, caches, and inference outputs.

## Prepare your folders

The examples use a dedicated directory outside the source checkout. Set `ROOT` to an absolute path on shared storage if you run on a cluster. Use the same variables in each shell or job script. Put clips in `$IN`. If you already ran `fetch`, point `$W` to the existing folder containing `manifest.json`.

```bash
ROOT="$HOME/anonnet2-data"
W="$ROOT/weights"
IN="$ROOT/videos"
OUT="$ROOT/results"
mkdir -p "$W" "$IN" "$OUT" "$ROOT/images"
IMAGE=ghcr.io/aryank2804/anonnet2:latest
```

For a reproducible run, replace `latest` with the `sha-<full-commit-hash>` tag from a successful [GitHub Actions build](https://github.com/aryank2804/AnonNET2/actions/workflows/publish-docker.yml).

## Run with Docker

Pull the published image from GitHub Packages.

```bash
docker pull "$IMAGE"
```

**One-time setup.** On a machine with internet access, paste your token when prompted and download the models. Skip this step if you already have the weights.

```bash
docker run --rm -it --user "$(id -u):$(id -g)" -v "$W:/weights" "$IMAGE" login
docker run --rm --user "$(id -u):$(id -g)" -v "$W:/weights" "$IMAGE" fetch
```

**Offline inference.** Process all supported videos in the input folder.

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$W:/weights" -v "$IN:/in:ro" -v "$OUT:/out" \
  "$IMAGE" run /in
```

## Run with Apptainer

Pull the same image directly from GitHub Packages on a host with internet access.

```bash
SIF="$ROOT/images/anonnet2.sif"
apptainer pull "$SIF" "docker://$IMAGE"
```

**One-time setup.** If needed, download the weights using the same folder layout as Docker.

```bash
apptainer run -B "$W:/weights" "$SIF" login
apptainer run -B "$W:/weights" "$SIF" fetch
```

**Offline inference.** On a GPU compute node, use paths accessible from that node. If you prepared the image and weights elsewhere, copy the SIF and the entire weights directory, preserving symlinks.

```bash
apptainer run --nv -B "$W:/weights" -B "$IN:/in:ro" -B "$OUT:/out" \
  "$SIF" run /in
```

Both runtimes store the Hugging Face token in the weights folder. Keep that folder private. Inference uses the cached revisions in `manifest.json`.

## Video anonymization options

Replace `run /in` with `run /in/a.mp4 /in/b.mov` to select individual clips. Use `selftest` instead of `run /in` to process the bundled sample. The clip name determines the prompt and seeds.

| Option | Effect |
|---|---|
| `--verbose` | Show detailed diagnostics on the terminal |
| `--keep-audio` | Keep the original audio, which may identify the speaker |
| `--max-gap N` | Fill up to N consecutive frames with missing face tracking (default 8) |
| `--no-crop-retry` | Skip the retry with a tighter face crop |
| `--allow-4bit` | Allow 4-bit FLUX below 30 GB free GPU memory. Generated faces may differ |
| `--out DIR` | Write to a different mounted directory inside the container (default `/out`) |
| `--keep-work` | Retain temporary files, including face crops and the input face embedding |

## Results

The terminal reports each clip’s status, saved paths, elapsed time, and DreamID-V peak GPU allocation when measured.

| File in `$OUT` | Contents |
|---|---|
| `NAME_anonymized.mp4` | Anonymized video, silent by default |
| `NAME_newface.png` | Synthetic identity used in the video |
| `NAME_report.json` | Input checks, generation details and similarity score, or the reason for refusal or failure |
| `anonymize_*.log` | Per-run diagnostics, including the NumPy 1.26.4 / SciPy compatibility warning |

## Build from source

Build from the repository root on a Docker host. The image contains the dependencies and pipeline. Model weights stay in `$W`.

```bash
git clone https://github.com/aryank2804/AnonNET2.git "$ROOT/source"
docker build -t anonnet2:local "$ROOT/source"
IMAGE=anonnet2:local
```

Use the Docker commands above starting with setup or inference. To convert this local build to a SIF, transfer the archive to a machine with Apptainer if needed.

```bash
docker save "$IMAGE" -o "$ROOT/images/anonnet2.tar"
SIF="$ROOT/images/anonnet2-local.sif"
apptainer build "$SIF" "docker-archive://$ROOT/images/anonnet2.tar"
```

To publish changes, open [AnonNET2 Docker Image](https://github.com/aryank2804/AnonNET2/actions/workflows/publish-docker.yml) in GitHub Actions, select **Run workflow**, choose `main` and start a new run. The workflow runs only on manual dispatch. Re-running an older job builds its original commit.

After publication, pull the new image using the commit-specific tag. For Leonardo, rebuild the SIF from that image and use the new SIF in your job. You can reuse the existing weights.

## Citation

```bibtex
@article{khurana2026anonnet2,
  title  = {AnonNET2: Robust Video Face Anonymization with Standardized Privacy Evaluation},
  author = {Khurana, Aryan and Egin, Anil and Balazia, Michal and Chamola, Vinay and Dantcheva, Antitza},
  year   = {2026}
}
```

## Contact

For questions or feedback, contact [Aryan Khurana](mailto:aryan28khurana04@gmail.com).

## License

The repository code is released under the [MIT License](LICENSE). FLUX.1-dev and FLUX.1-Krea-dev have separate non-commercial licences. InsightFace models are for non-commercial research only.
