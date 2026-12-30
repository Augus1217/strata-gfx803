# Strata `v0.2.45` (`engine 0.1.97`) on RX 580 8 GB (`strata-gfx803 v0.7.0`)

All measurements taken on the reference RX 580 box:
- **GPU:** Sapphire Nitro+ RX 580 8 GB (`gfx803`, GDDR5, PCIe 3.0 x16 locked at `8.0 GT/s` via `pcie-link-lock.sh`)
- **CPU / RAM:** Intel Core i5-6600 (4C/4T), 16 GB DDR4-2133 (`15.06 GiB` usable)
- **OS / Kernel:** Ubuntu 26.04, Linux `7.0.0-56-generic`
- **Model:** Qwen 4 35B-A3B `GSQ-RCO-IQ3_S` (`trunk40.gguf`, `Qwen4-35B-A3B-ngram-Q8_0.gguf`, `mtp-rt-blk40`, `draft_vocab_en.bin`)
- **Optional drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` packed as `q4_0-selq4.pack` (`222.7 MB`, SHA-256 `af02d7e35c0f6f48124096cd695a823e15ae10e3c3770e63493dc8475ab946c3`)

Fair comparison note: on 14.5 to 16 GB RAM PCs, Strata `0.2.45` spills KV cache earlier at 64K+ than `0.2.42`, so all 98K A/B comparisons pin `--max-context 98304 --kv-resident 16384` on both sides. Sanitized per-run measurement tables are saved in `results/0245-native/ab-runs.txt`.

## 1. Release Package A/B: `v0.6.0` (`0.2.42`) vs `v0.7.0` (`0.2.45`), Equal Settings

| Metric (98K / `--kv-resident 16384`, `GSQ-RCO IQ3_S`) | `v0.6.0` (`0.2.42`) | `v0.7.0` (`0.2.45`) | Gain |
|---|---:|---:|---:|
| **8K prefill (`p8k`, 7,999 tokens, `--prefill 4096`)** | `298.4 tok/s` *(med. of 3: `298.3 / 298.4 / 299.1`)* | **`426.5 tok/s`** *(med. of 7; `433.5` on final pkg)* | **+43%** |
| **Decode (`MTP W=4`, automatic, default launcher)** | `30.1 tok/s` *(5 clean runs: `29.97 / 30.65 / 29.20 / 29.49 / 31.31`)* | **`32.1 tok/s`** *(4 runs on final pkg: `31.28 / 31.92 / 33.96 / 31.09`; head-to-head mean `32.5`)* | **+7%** |
| **Decode (`MTP W=4`, `--pcie-frac 0.50`, manual CLI flag)** | `29.8 tok/s` *(2 runs: `29.57 / 30.03`)* | **`33.2 tok/s`** *(measured on an earlier build; 2 runs: `33.03 / 33.38`)* | **+11%** *(earlier build)* |
| **Decode (`Q4_0 DFlash2 W=4`, automatic)** | Blocked on Polaris | **`28.8 to 31.9 tok/s`** *(2 runs: `28.84`, `31.95`)* | **Unlocked** |
| **VRAM expert cache (98K, MTP auto)** | `2,897` slots (`3.46 GiB`) | **`3,473` slots (`4.14 GiB`)** | **+576 slots (+0.68 GiB)** |
| **Startup pre-fill / mid-run file reads** | `26.4 s` / `287` blobs (`8.5 GB`) | **`12.7 to 14.5 s` / `0` reads** | **1.82x faster / 0 disk I/O** |
| **Peak VRAM (`p8k`, `--vram-reserve-mib 576`)** | `7,225 MiB` | `7,880 MiB` *(503 MiB free after graph capture)* | +655 MiB used by extra cache slots |

Note on 8K prefill variance on 16 GB RAM: in 3 of 7 interleaved audit runs right after heavy page-cache activity, rocBLAS warmup took `838 to 1,218 ms` (vs `24 to 25 ms` normally) and 8K prefill dipped to `275.6`, `311.7`, and `350.7 tok/s`. In 9 consecutive standalone runs across `--vram-reserve-mib 576`, `768`, and `1024`, all 9 runs warmed in `24 to 25 ms` and ran cleanly at `427.5 to 436.5 tok/s` (`434.4 tok/s` median).

## 2. Prefill Kernel Ladder (`p8k`, 7,999 tokens, single runs per layer)

| Layer Added | `p8k` Prefill | Wall Time |
|---|---:|---:|
| Published `v0.6.0` (`0.2.42` + `polaris_gemm`, `polaris_i8`, `polaris_attn`) | `298.4 tok/s` | `26.8 s` |
| Rebase to `0.2.45` (`STRATA_NATIVE_DENSE_ARENA=1`) + `v0.6.0` kernels (`--prefill 2048`) | `314.5 tok/s` | `25.43 s` |
| `+ gemm803`, `dense803`, `gdnrec803`, `upmix803`, `scores803` (`--prefill 2048`) | `328.3 tok/s` | `24.36 s` |
| `+ exp803` (`STRATA_GFX803_EXPERT=1` + `I8=1`, `--prefill 2048`) | `394.3 tok/s` | `20.29 s` |
| `+ --prefill 4096` (98K / `--kv-resident 16384`) | `415.5 tok/s` | `19.25 s` |
| `+ STRATA_GDN_HEAD=1` + `GPU_PINNED_MIN_XFER_SIZE=4096` (full `v0.7.0` Performance) | **`434.0 tok/s`** | **`18.43 s`** |

## 3. 48-Check Quality Gate (`temperature=0`, no thinking, HTTP server, 98K)

24 short factual/math/code questions + 8 long 6,000-token needle-in-a-haystack prompts (3 lookups each = 24 long lookups):

| Mode (`strata 0.1.97`) | Short | Long 6K Lookups | Mean 6K HTTP TTFT | Notes |
|---|---:|---:|---:|---|
| `Normal` (stock `0.2.45`, all Polaris kernels OFF) | `24 / 24` | `24 / 24` | `27.80 s` | ~216 tok/s end-to-end |
| **`Performance` (`v0.7.0`, MTP `W=4`)** | **`24 / 24`** | **`24 / 24`** | **`13.87 s`** | **2.00x faster than Normal**; minor wording diffs on long prompts, all 48 checks pass |
| **`Performance` (`v0.7.0`, `Q4_0 DFlash2 W=4`)** | **`24 / 24`** | **`24 / 24`** | | All 48 checks pass |

## 4. Switches Tested and Rejected

- `HSA_ENABLE_SDMA=0`: slower on both 8K prefill (`402.3` vs `408.0 tok/s`) and decode (`29.53` vs `32.66 tok/s`). Kept `HSA_ENABLE_SDMA=1`.
- `--pool-workers 2` (3 threads on a 4-core i5-6600): slower (`28.78` vs `32.66 tok/s`). Leave default workers on non-hybrid 4-core CPUs; leaving a core free (`--pool-affinity p-cores`) applies to hybrid P+E CPUs.
- `--pcie-frac 0.75`: slower than `0.50` (`28.16` vs `32.66 tok/s`).
- `STRATA_ADAPT_LAG=2` and `STRATA_PLE_COMPACT=1`: lowered initial cache hit rate (`51.4% -> 45.7%`), slowed PLE on `Q8_0` ngram tables (`526 -> 815 ms`), and regressed request-1 code decode (`36.3 -> 22.2 tok/s`). Left OFF.
- `GPU_PINNED_MIN_XFER_SIZE=4096` (issue `#6`, Linux `7.0.x` KFD userptr eviction hang fix): `417.4` vs `415.0 tok/s` prefill and `32.37` vs `32.29 tok/s` decode (zero speed penalty). Enabled by default in all GPU launchers and UI component wrappers.

## 5. Credits

- Polaris prefill and decode kernels (`gemm803`, `dense803`, `gdnrec803`, `upmix803`, `scores803`, `up803`, `exp803`, `hc803`, `mmvq803`) and Q4_0 DFlash2 Polaris validation: [`@Max-Korinek`](https://github.com/vramcalculator/strata-gfx803/issues/5).
- Linux `7.0.x` KFD hang diagnosis and `GPU_PINNED_MIN_XFER_SIZE=4096` fix: [`@John-Dekka`](https://github.com/vramcalculator/strata-gfx803/issues/6) and [`@dperez-mulet`](https://github.com/vramcalculator/strata-gfx803/issues/6) (upstream analysis in [`Schaka/rocm-gfx803#9`](https://github.com/Schaka/rocm-gfx803/issues/9)).
