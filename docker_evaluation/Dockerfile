# VEIL-Bench evaluation: scores anonymized videos with the paper's measurements, on the paper's clips.
# Build:  docker build -t veilbench .      (about 30 GB: five Python environments; models are not inside, see README.md)
#   code/    the cluster's evaluation scripts, unchanged
#   sets/    the frozen clip lists of the seven sets (no video: users cut the clips from their own dataset copies)
#   envs/    the five environments the scripts run in, versions from the cluster's pip freeze
#   vendor/  mediapipe 0.10.14 as installed on the cluster (PyPI no longer has it)
#   image/   new: the veilbench command, the clip builder, the model download
# Debian 13 like the Grid'5000 nodes: same ffmpeg (clip cutting) and the same glibc the scripts were written for.
FROM debian:trixie

ARG VBENCH_COMMIT=fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490
ARG ADAFACE_COMMIT=e4c9042d4e144dc7f48596697e0894be42fa6bc1
ARG MAGFACE_COMMIT=99bae614ac2643b9694bf18e0c5645272ff6acfa

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git ffmpeg python3 libgl1 libglib2.0-0t64 libegl1 libgles2 libgomp1 procps \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_PREFERENCE=only-managed UV_NO_CACHE=1 UV_LINK_MODE=copy
RUN uv python install 3.10.20 3.9.25 \
 && for e in a2 bench env_qalign vbench; do uv venv --python 3.10.20 /opt/envs/$e; done \
 && uv venv --python 3.9.25 /opt/envs/anonnet
COPY envs/ /opt/veilbench/envs/
# --no-deps: exactly the listed versions, nothing resolved anew (the cluster envs were pinned that way too)
RUN uv pip install --python /opt/envs/a2/bin/python --no-deps --index-strategy unsafe-best-match -r /opt/veilbench/envs/a2.lock
RUN uv pip install --python /opt/envs/bench/bin/python --no-deps --index-strategy unsafe-best-match -r /opt/veilbench/envs/bench.lock
RUN uv pip install --python /opt/envs/env_qalign/bin/python --no-deps -r /opt/veilbench/envs/env_qalign.lock
RUN uv pip install --python /opt/envs/vbench/bin/python --no-deps -r /opt/veilbench/envs/vbench.lock
RUN uv pip install --python /opt/envs/anonnet/bin/python --no-deps -r /opt/veilbench/envs/anonnet.lock
RUN uv pip install --python /opt/envs/vbench/bin/python --no-deps --target /opt/extra_vbench -r /opt/veilbench/envs/extra_vbench.txt
COPY vendor/ /opt/veilbench/vendor/
RUN tar -xzf /opt/veilbench/vendor/mediapipe_0.10.14_bench.tar.gz -C /opt/envs/bench/lib/python3.10/site-packages \
 && /opt/envs/bench/bin/python -c "import mediapipe; print('mediapipe', mediapipe.__version__)"
# Apptainer --nv puts the GPU driver in /.singularity.d/libs; the scripts add every site-packages/nvidia/*/lib to the
# library path, so one more such folder points there (absent under Docker, where the scripts skip it). Needed by Q-Align.
RUN for e in a2 bench env_qalign vbench anonnet; do \
      d=$(ls -d /opt/envs/$e/lib/python3.*/site-packages); mkdir -p $d/nvidia/00_apptainer_driver; \
      ln -s /.singularity.d/libs $d/nvidia/00_apptainer_driver/lib; done

# ---- source the scripts import from a folder (as on the cluster: ~/AdaFace, ~/MagFace, $R/tbiom/code/VBench) ----
RUN set -e; for x in "VBench https://github.com/Vchitect/VBench.git $VBENCH_COMMIT" \
                     "AdaFace https://github.com/mk-minchul/AdaFace.git $ADAFACE_COMMIT" \
                     "MagFace https://github.com/IrvingMeng/MagFace.git $MAGFACE_COMMIT"; do \
      set -- $x; git init -q /opt/$1; git -C /opt/$1 fetch -q --depth 1 $2 $3; git -C /opt/$1 checkout -q FETCH_HEAD; \
      echo "$1 $(git -C /opt/$1 rev-parse HEAD)"; done

# ---- models with permissive licences that the libraries would download at run time: kept in the image ----
#   DINO ViT-B/16 via torch.hub (VBench subject consistency and the DINO step), CLIP ViT-B/32 (VBench background)
RUN TORCH_HOME=/opt/caches/torch /opt/envs/vbench/bin/python -c \
      "import torch; torch.hub.load('facebookresearch/dino:main', 'dino_vitb16', trust_repo=True)" \
 && PYTHONPATH=/opt/extra_vbench /opt/envs/vbench/bin/python -c \
      "import clip; clip.load('ViT-B/32', device='cpu', download_root='/opt/caches/clip')"

COPY code/ /opt/veilbench/code/
COPY sets/ /opt/veilbench/sets/
COPY image/ /opt/veilbench/image/
RUN chmod +x /opt/veilbench/image/veilbench /opt/veilbench/image/shim/conda /opt/veilbench/code/*/*.sh \
 && ln -s /opt/veilbench/image/veilbench /usr/local/bin/veilbench \
 && mkdir -p /weights /bench /videos /out /data && chmod 777 /weights /bench /out \
 && chmod -R a+rX /opt/caches

# ---- import checks (no GPU needed) and a record of what is inside ----
RUN set -e; I=/opt/veilbench/BUILD_INFO; export HOME=/tmp/check; mkdir -p $HOME; \
    echo "veilbench evaluation image, built $(date -u +%Y-%m-%d), VBench ${VBENCH_COMMIT}" > $I; \
    /opt/envs/a2/bin/python -c "import sys, torch, cv2, insightface, onnxruntime as o, matplotlib; \
print('a2:', sys.version.split()[0], 'torch', torch.__version__, 'insightface', insightface.__version__, 'onnxruntime', o.__version__, o.get_available_providers())" >> $I; \
    /opt/envs/bench/bin/python -c "import sys, torch, cv2, mediapipe, sixdrepnet, insightface; \
print('bench:', sys.version.split()[0], 'torch', torch.__version__, 'mediapipe', mediapipe.__version__, 'opencv', cv2.__version__)" >> $I; \
    /opt/envs/env_qalign/bin/python -c "import sys, torch, cv2, transformers; \
print('env_qalign:', sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__)" >> $I; \
    cd /opt/VBench && PYTHONPATH=/opt/extra_vbench:/opt/VBench /opt/envs/vbench/bin/python -c "import sys, torch, clip, decord; \
from vbench.utils import load_video, dino_transform; \
print('vbench:', sys.version.split()[0], 'torch', torch.__version__)" >> $I; \
    /opt/envs/anonnet/bin/python -c "import sys, deepface, tensorflow as tf; \
print('anonnet:', sys.version.split()[0], 'deepface', deepface.__version__, 'tensorflow', tf.__version__)" >> $I; \
    echo "ffmpeg: $(ffmpeg -version | head -1)" >> $I; \
    echo "scripts (sha256):" >> $I; cd /opt/veilbench/code && find . -type f | sort | xargs sha256sum >> $I; \
    rm -rf /tmp/check; cat $I

WORKDIR /tmp
ENTRYPOINT ["/opt/veilbench/image/veilbench"]
CMD ["help"]
