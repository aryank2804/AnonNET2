# AnonNET2 and VEIL-Bench

Code for the paper *AnonNET2: Robust Video Face Anonymization with Standardized Privacy Evaluation*, packaged as two
Docker images.

**[Project page](https://anilegin.github.io/anonnet2-project-website/)** · **[Paper (PDF)](https://anilegin.github.io/anonnet2-project-website/assets/paper/AnonNET2.pdf)**

| folder | image | what it does |
|---|---|---|
| [`docker_inference/`](docker_inference/) | `anonnet2` | anonymizes your videos: replaces the person's face with a synthetic face of the same apparent gender, ethnicity and age group |
| [`docker_evaluation/`](docker_evaluation/) | `veilbench` | evaluates anonymized videos on the seven VEIL-Bench sets with the measurements of the paper (privacy, motion, quality) |

Both need Linux, Docker with the NVIDIA Container Toolkit and an NVIDIA GPU (A100, A40 or A6000 class).
On a cluster without Docker, both run with Apptainer; see the README in each folder.

## Anonymize videos

```bash
cd docker_inference && docker build -t anonnet2 .
W=/path/to/anonnet2_weights; mkdir -p $W
docker run --rm -it -v $W:/weights anonnet2 login     # Hugging Face token (FLUX licences accepted)
docker run --rm     -v $W:/weights anonnet2 fetch     # models, once
docker run --rm --gpus all -v $W:/weights -v /path/to/videos:/in:ro -v /path/to/results:/out anonnet2 run /in
```

Details: [`docker_inference/README.md`](docker_inference/README.md).

## Evaluate on VEIL-Bench

```bash
cd docker_evaluation && docker build -t veilbench .
W2=/path/to/veilbench_weights; B=/path/to/bench; mkdir -p $W2 $B
docker run --rm -v $W2:/weights veilbench fetch                                   # models, once
docker run --rm -v DATA:/data:ro -v $B:/bench veilbench build 256                  # cut the clips from your datasets
docker run --rm --gpus all -v $W2:/weights -v $B:/bench:ro -v VIDEOS:/videos:ro -v /path/to/results:/out veilbench score 256
```

The benchmark clips cannot be redistributed: `build` cuts exactly the benchmark clips from your own copies of the
datasets (VoxCeleb2, MEAD, AVA-ActiveSpeaker, HDTF, Pexels, HDNet TikTok). The two images work together: run
`anonnet2` on `$B/<set>/clips_81f` and give its output folder to `veilbench score`.
Details: [`docker_evaluation/README.md`](docker_evaluation/README.md).

## Licences

The models are downloaded from their authors and keep their licences: FLUX.1-dev and FLUX.1-Krea-dev are under the
FLUX.1 [dev] non-commercial licence, and the InsightFace models are for non-commercial research only. The datasets keep
their own licences.
