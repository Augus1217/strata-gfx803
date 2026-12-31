#!/bin/sh
# Strata v0.2.47 + the gfx803 patches for that version (patches/strata-v0.2.47-*), built inside the rocBLAS image from step 1.
# Optional env: STRATA_TAG (default v0.2.47), WORK (default $PWD/work), MODELS (default $WORK/models),
# IMAGE, CONTAINER (default strata803), DOCKER (default docker), JOBS (default 3).
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
STRATA_TAG=${STRATA_TAG:-v0.2.47}
DOCKER=${DOCKER:-docker}
CONTAINER=${CONTAINER:-strata803}
JOBS=${JOBS:-3}
IMAGE=${IMAGE:-ghcr.io/schaka/rocm-rocblas-builder:gfx803-rocm10.1}
WORK=${WORK:-$PWD/work}
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
MODELS=${MODELS:-$WORK/models}
mkdir -p "$MODELS"
MODELS=$(cd "$MODELS" && pwd)

cd "$WORK"
[ -d strata ] || git clone --depth 1 --branch "$STRATA_TAG" https://github.com/Niko1221/Strata.git strata
cd strata
case "$STRATA_TAG" in
  v0.2.30|v0.2.31) PATCH="$REPO/patches/strata-v0.2.30-gfx803.patch"; KPATCH="" ;;
  v0.2.32) PATCH="$REPO/patches/strata-v0.2.32-gfx803.patch"; KPATCH="" ;;
  v0.2.35|v0.2.36) PATCH="$REPO/patches/strata-v0.2.35-gfx803.patch"; KPATCH="" ;;
  v0.2.37) PATCH="$REPO/patches/strata-v0.2.37-gfx803.patch"; KPATCH="" ;;
  v0.2.42) PATCH="$REPO/patches/strata-v0.2.42-gfx803.patch"; KPATCH="$REPO/patches/strata-v0.2.42-gfx803-kernels.patch" ;;
  v0.2.45|v0.2.46) PATCH="$REPO/patches/strata-v0.2.45-gfx803.patch"; KPATCH="$REPO/patches/strata-v0.2.45-gfx803-kernels.patch" ;;
  *) PATCH="$REPO/patches/strata-v0.2.47-gfx803.patch"; KPATCH="$REPO/patches/strata-v0.2.47-gfx803-kernels.patch" ;;
esac
# Apply the gfx803 compatibility patch (and Polaris kernels patch on v0.2.42+).
for P in "$PATCH" "$KPATCH"; do
  [ -n "$P" ] || continue
  if git apply --check "$P" 2>/dev/null; then
    git apply "$P"
  elif git apply --reverse --check "$P" 2>/dev/null; then
    echo "patch already applied: $P"
  else
    echo "the patch $P does not apply to this Strata tree ($STRATA_TAG)" >&2
    exit 1
  fi
done

cp "$REPO/patches/kq803.cl" "$WORK/kq803.cl"

V=$(getent group video | cut -d: -f3)
R=$(getent group render | cut -d: -f3)
$DOCKER rm -f "$CONTAINER" >/dev/null 2>&1 || true
$DOCKER run -d --name "$CONTAINER" --device=/dev/kfd --device=/dev/dri --group-add "$V" --group-add "$R" \
  --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1 \
  -v "$WORK":/w -v "$MODELS":/models:ro "$IMAGE" sleep infinity
$DOCKER exec "$CONTAINER" sh -eu -c \
  'DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ninja-build libdrm2 libdrm-amdgpu1 >/dev/null && pip3 install -q numpy regex'
$DOCKER exec "$CONTAINER" sh -eu -c '
  cd /w/strata
  cmake -S engine -B build-803-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF -DCMAKE_HIP_ARCHITECTURES=gfx803 \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF \
    -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
  ninja -C build-803-q4 -j "$1" strata
  # Q4_K / Q5_K writing kernels by Max-Korinek: keep kq803.co beside run-strata.sh
  if [ -f /w/kq803.cl ]; then
    /opt/rocm/llvm/bin/clang -x cl -cl-std=CL2.0 -target amdgcn-amd-amdhsa -mcpu=gfx803 -O3 -mcode-object-version=5 \
      -Xclang -finclude-default-header /w/kq803.cl -o /w/strata/build-803-q4/kq803.co
  fi
' _ "$JOBS"
