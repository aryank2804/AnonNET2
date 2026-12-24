# AnonNET2 video anonymization: input video (one person, at most 81 frames) -> same video with a synthetic face.
# Build:  docker build -t anonnet2 .        (about 17 GB; models are not inside, see README.md)
# Same code, versions and settings as the cluster's v3 pipeline (anon2v3 + dvx), reproduced here:
#   envs/*.lock   the three Python environments, versions taken from the cluster's pip freeze
#   pipeline/     the cluster scripts, unchanged
#   image/        new: the command that runs them, input checks, model download, report
FROM ubuntu:22.04

ARG DREAMIDV_COMMIT=9b589940577559c91481fb3a13bae000a55f97a1
ARG ANIPORTRAIT_COMMIT=7f6593fd971c95b65f603c15ef8ce2c3fc7f5404
ARG FACEXFORMER_COMMIT=10fe8291f8a64e2ca1daf938e3e0007bd860303b

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
# libGL/glib for opencv-python, EGL/GLES for mediapipe, gomp for onnxruntime
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl libgl1 libglib2.0-0 libegl1 libgles2 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# ---- Python 3.10.20 (as on the cluster) and 3.11.15 (cluster: 3.11.18, which uv cannot download), three environments ----
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_PREFERENCE=only-managed UV_NO_CACHE=1 UV_LINK_MODE=copy
RUN uv python install 3.10.20 3.11.15 \
 && uv venv --python 3.10.20 /opt/envs/flux \
 && uv venv --python 3.10.20 /opt/envs/facex \
 && uv venv --python 3.11.15 /opt/envs/swap
COPY envs/ /opt/anonnet2/envs/
# --no-deps: install exactly the listed versions, nothing resolved anew
RUN uv pip install --python /opt/envs/swap/bin/python --no-deps -r /opt/anonnet2/envs/swap.lock
RUN uv pip install --python /opt/envs/facex/bin/python --no-deps --index-strategy unsafe-best-match \
      -r /opt/anonnet2/envs/facex.lock
RUN uv pip install --python /opt/envs/flux/bin/python --no-deps --index-strategy unsafe-best-match \
      -r /opt/anonnet2/envs/flux.lock

# ---- third-party code at the commits the cluster uses (same steps as dvx/setup.sh) ----
RUN mkdir -p /opt/anonnet2/DreamID-V /opt/anonnet2/facexformer \
 && curl -fsSL https://github.com/bytedance/DreamID-V/archive/${DREAMIDV_COMMIT}.tar.gz \
      | tar -xz -C /opt/anonnet2/DreamID-V --strip-components=1 \
 && curl -fsSL -o /opt/anonnet2/DreamID-V/express_adaption/media_pipe/face_landmark.py \
      https://raw.githubusercontent.com/Zejun-Yang/AniPortrait/${ANIPORTRAIT_COMMIT}/src/utils/face_landmark.py \
 && echo "cea498588be06aebfa8db90c9f94821b8505b01f78822fda8098d16f19945a2f  /opt/anonnet2/DreamID-V/express_adaption/media_pipe/face_landmark.py" \
      | sha256sum -c - \
 && curl -fsSL https://github.com/Kartik-3004/facexformer/archive/${FACEXFORMER_COMMIT}.tar.gz \
      | tar -xz -C /opt/anonnet2/facexformer --strip-components=1
COPY pipeline/ /opt/anonnet2/pipeline/
# the two DreamID-V patches from dvx/setup.sh: plain PyTorch attention instead of flash-attn, DREAMIDV_RETARGET switch
RUN /opt/envs/swap/bin/python /opt/anonnet2/pipeline/patch_dreamidv.py /opt/anonnet2/DreamID-V

# FaceXFormer builds its backbone with swin_b(weights='IMAGENET1K_V1'), which downloads ImageNet weights:
# fetched once here (they are then replaced by the FaceXFormer checkpoint anyway)
ENV TORCH_HOME=/opt/torch_home
RUN cd /opt/anonnet2/facexformer && /opt/envs/facex/bin/python -c \
      "from network import FaceXFormer; FaceXFormer(); print('FaceXFormer builds')"

COPY image/ /opt/anonnet2/image/
RUN chmod +x /opt/anonnet2/image/anonymize /opt/anonnet2/image/shim/conda \
 && ln -s /opt/anonnet2/image/anonymize /usr/local/bin/anonymize \
 && ls -d /opt/envs/flux/lib/python3.10/site-packages/nvidia/*/lib | paste -sd: > /opt/anonnet2/flux_ldpath \
 && mkdir -p /in /out /weights && chmod 777 /out /weights \
 && chmod -R a+rX /opt/torch_home

# ---- import checks (no GPU needed) and a record of what is inside ----
RUN set -e; I=/opt/anonnet2/BUILD_INFO; \
    echo "anonnet2 inference image, built $(date -u +%Y-%m-%d), DreamID-V ${DREAMIDV_COMMIT}, FaceXFormer ${FACEXFORMER_COMMIT}" > $I; \
    /opt/envs/flux/bin/python -c "import sys, torch, diffusers, transformers, insightface, onnxruntime as o; \
print('flux env: python', sys.version.split()[0], '| torch', torch.__version__, '| diffusers', diffusers.__version__, \
'| transformers', transformers.__version__, '| insightface', insightface.__version__, '| onnxruntime', o.__version__, o.get_available_providers())" >> $I; \
    /opt/envs/facex/bin/python -c "import sys, torch, torchvision; \
print('facex env: python', sys.version.split()[0], '| torch', torch.__version__, '| torchvision', torchvision.__version__)" >> $I; \
    cd /opt/anonnet2/DreamID-V && /opt/envs/swap/bin/python -c "import sys, torch, mediapipe, decord, diffusers; \
from express_adaption.media_pipe import FaceMeshDetector, FaceMeshAlign_dreamidv; import express_adaption.get_video_npy; \
assert 'SDPA override' in open('dreamidv_wan/modules/attention.py').read(); \
print('swap env: python', sys.version.split()[0], '| torch', torch.__version__, '| mediapipe', mediapipe.__version__, \
'| diffusers', diffusers.__version__)" >> $I; \
    echo "pipeline scripts (sha256):" >> $I; cd /opt/anonnet2/pipeline && sha256sum * >> $I; cat $I

WORKDIR /tmp
ENTRYPOINT ["/opt/anonnet2/image/anonymize"]
CMD ["help"]
