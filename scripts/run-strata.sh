#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LP="$DIR/lib/sdma:$DIR/lib/sys:$DIR/lib:$DIR/lib/llvm/lib:$DIR/lib/rocm_sysdeps/lib"
export ROCBLAS_TENSILE_LIBPATH="$DIR/lib/rocblas/library/gfx803"
export STRATA_PIN_GUARD="${STRATA_PIN_GUARD:-0}"
export STRATA_ARENA_PIN_GIB="${STRATA_ARENA_PIN_GIB:-none}"
export STRATA_VERIFY_TIMEOUT_S="${STRATA_VERIFY_TIMEOUT_S:-90}"
export HSA_ENABLE_SDMA="${HSA_ENABLE_SDMA:-1}"
export ROC_CPU_WAIT_FOR_SIGNAL="${ROC_CPU_WAIT_FOR_SIGNAL:-1}"
export STRATA_RESIDENT_HEADROOM_GIB="${STRATA_RESIDENT_HEADROOM_GIB:-1.5}"
export STRATA_ARENA_LOCK="${STRATA_ARENA_LOCK:-0}"
export STRATA_VERIFY_ASYNC_LAUNCH="${STRATA_VERIFY_ASYNC_LAUNCH:-1}"
# Prevent Linux 7.0+ KFD userptr eviction GPU hangs on pageable H2D copies (issue #6)
export GPU_PINNED_MIN_XFER_SIZE="${GPU_PINNED_MIN_XFER_SIZE:-4096}"
# speed mode: performance (verified Polaris kernels and Strata GPU fusions, the default) or normal (stock Strata 0.2.47);
# set in the interface, by STRATA_GFX803_MODE, or in the file "speed-mode"
MODE="${STRATA_GFX803_MODE:-}"
[ -n "$MODE" ] || { [ -r "$DIR/../speed-mode" ] && read -r MODE < "$DIR/../speed-mode"; } || MODE=performance
if [ "$MODE" = normal ]; then
  export STRATA_GFX803_GEMM="${STRATA_GFX803_GEMM:-0}"
  export STRATA_GFX803_I8="${STRATA_GFX803_I8:-0}"
  export STRATA_GFX803_EXPERT="${STRATA_GFX803_EXPERT:-0}"
  export STRATA_GFX803_ATTN="${STRATA_GFX803_ATTN:-0}"
  export STRATA_HC_Q8="${STRATA_HC_Q8:-0}"
  export STRATA_GFX803_DENSE8="${STRATA_GFX803_DENSE8:-0}"
  export STRATA_GFX803_FEW="${STRATA_GFX803_FEW:-0}"
  export STRATA_GFX803_PROD="${STRATA_GFX803_PROD:-0}"
  export STRATA_GFX803_DOWN="${STRATA_GFX803_DOWN:-0}"
  export STRATA_GFX803_UPMIX="${STRATA_GFX803_UPMIX:-0}"
  export STRATA_HC_UPMIX="${STRATA_HC_UPMIX:-0}"
  export STRATA_GFX803_HCPAD="${STRATA_GFX803_HCPAD:-0}"
  export STRATA_GFX803_SCORES="${STRATA_GFX803_SCORES:-0}"
  export STRATA_GFX803_HC="${STRATA_GFX803_HC:-0}"
  export STRATA_GFX803_MMVQ="${STRATA_GFX803_MMVQ:-0}"
  export STRATA_GFX803_PROD8="${STRATA_GFX803_PROD8:-0}"
  export STRATA_GFX803_PROD32="${STRATA_GFX803_PROD32:-0}"
  export STRATA_GFX803_UPMIX88="${STRATA_GFX803_UPMIX88:-0}"
  export STRATA_GFX803_EXPERT_KQ="${STRATA_GFX803_EXPERT_KQ:-0}"
  export STRATA_GFX803_EXPERT_XXS="${STRATA_GFX803_EXPERT_XXS:-0}"
  export STRATA_GFX803_KQ="${STRATA_GFX803_KQ:-0}"
  export STRATA_SPEC_FIXED="${STRATA_SPEC_FIXED:-0}"
  export STRATA_SPEC_COST="${STRATA_SPEC_COST:-0}"
else
  # Verified Polaris kernels (ours and Max-Korinek's, see THIRD-PARTY-LICENSES.txt)
  export STRATA_GFX803_GEMM="${STRATA_GFX803_GEMM:-1}"
  export STRATA_GFX803_I8="${STRATA_GFX803_I8:-1}"
  export STRATA_GFX803_EXPERT="${STRATA_GFX803_EXPERT:-1}"
  export STRATA_GFX803_ATTN="${STRATA_GFX803_ATTN:-1}"
  export STRATA_HC_Q8="${STRATA_HC_Q8:-1}"
  export STRATA_GDN_PP="${STRATA_GDN_PP:-3}"
  export STRATA_GFX803_DENSE8="${STRATA_GFX803_DENSE8:-1}"
  export STRATA_GFX803_FEW="${STRATA_GFX803_FEW:-1}"
  export STRATA_GFX803_PROD="${STRATA_GFX803_PROD:-1}"
  export STRATA_GFX803_DOWN="${STRATA_GFX803_DOWN:-1}"
  export STRATA_GFX803_UPMIX="${STRATA_GFX803_UPMIX:-1}"
  export STRATA_HC_UPMIX="${STRATA_HC_UPMIX:-1}"
  export STRATA_GFX803_HCPAD="${STRATA_GFX803_HCPAD:-1}"
  export STRATA_GFX803_SCORES="${STRATA_GFX803_SCORES:-1}"
  export STRATA_GFX803_HC="${STRATA_GFX803_HC:-1}"
  export STRATA_GFX803_MMVQ="${STRATA_GFX803_MMVQ:-1}"
  # Verified upstream Strata prefill and decode GPU fusions (48/48 quality gate)
  export STRATA_GDN_HEAD="${STRATA_GDN_HEAD:-1}"
  export STRATA_LFUSE="${STRATA_LFUSE:-1}"
  export STRATA_QFUSE="${STRATA_QFUSE:-1}"
  export STRATA_GU_SWIGLU="${STRATA_GU_SWIGLU:-1}"
  export STRATA_SMALL_UNR="${STRATA_SMALL_UNR:-3}"
  export STRATA_GR_UP75="${STRATA_GR_UP75:-1}"
  export STRATA_QSA_ROWS="${STRATA_QSA_ROWS:-1}"
  export STRATA_ATTN_DAILY="${STRATA_ATTN_DAILY:-1}"
  export STRATA_B6_MMVQ_ROWS="${STRATA_B6_MMVQ_ROWS:-1}"
  export STRATA_Q80_ROWS1="${STRATA_Q80_ROWS1:-1}"
  export STRATA_EXP_MODE="${STRATA_EXP_MODE:-8}"
  export STRATA_SIDE_MIXER="${STRATA_SIDE_MIXER:-2}"
  # Cost-aware draft length, both settings together (measured by kaimrdzt, issue #8)
  export STRATA_SPEC_FIXED="${STRATA_SPEC_FIXED:-1}"
  export STRATA_SPEC_COST="${STRATA_SPEC_COST:-1}"
  # Prompt experts in 4-bit and IQ3 formats, two rows an item: our kernels
  export STRATA_GFX803_EXPERT_KQ="${STRATA_GFX803_EXPERT_KQ:-1}"
  export STRATA_GFX803_EXPERT_XXS="${STRATA_GFX803_EXPERT_XXS:-1}"
  # Prompt matrix products, 8 x 8 an item: kernels by Max-Korinek
  export STRATA_GFX803_PROD8="${STRATA_GFX803_PROD8:-1}"
  export STRATA_GFX803_PROD32="${STRATA_GFX803_PROD32:-1}"
  export STRATA_GFX803_UPMIX88="${STRATA_GFX803_UPMIX88:-1}"
  # Q4_K and Q5_K matrices while writing: OpenCL kernels by Max-Korinek (source: kq803.cl)
  if [ -f "$DIR/kq803.co" ]; then export STRATA_GFX803_CL="${STRATA_GFX803_CL:-$DIR/kq803.co}" STRATA_GFX803_KQ="${STRATA_GFX803_KQ:-1}"; fi
fi
# DFlash2 on two Polaris cards crashes on the first request: say so instead (STRATA_GFX803_DF2_SPLIT=1 tries it anyway)
A=" $* "
case "$A" in *" --layer-split "*) case "$A" in *" --draft dflash2 "*)
  N=$(cat /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | grep -c "^gfx_target_version 80003$" || true)
  if [ "${N:-0}" -ge 2 ] && [ "${STRATA_GFX803_DF2_SPLIT:-0}" != 1 ]; then
    echo "strata-gfx803: DFlash2 does not work on two Polaris cards yet. Choose MTP drafting, or run on one card without --layer-split." >&2
    exit 2
  fi ;; esac ;; esac
exec "$DIR/lib/sys/ld-linux-x86-64.so.2" --inhibit-cache --library-path "$LP" "$DIR/bin/strata" "$@"
