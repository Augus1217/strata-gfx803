# Strata `v0.2.47` (`engine 0.1.99`) on RX 580 8 GB (`strata-gfx803 v0.7.1`)

- **Card:** Sapphire Nitro+ RX 580 8 GB (`gfx803`), PCIe 3.0 x16 held at 8.0 GT/s with `pcie-link-lock.sh`
- **PC:** Intel Core i5-6600 (4 cores), 32 GB DDR4-2133, Ubuntu 26.04, Linux 7.0
- **Memory changed:** the `v0.7.0` numbers in `results/0245-native/` were measured with 16 GB. Here both versions ran with 32 GB, so they compare directly.
- **Settings, both versions:** the release package's own launcher and server, `--resident-experts --kv int8 --prefill 4096 --max-context 98304 --kv-resident 16384 --vram-reserve-mib 576 --spec 4 --spec-min-p 0.5`, MTP drafting
- **Correction, prompt blocks:** we passed `--prefill 4096`, but the launchers of both versions change that value to `auto` on Linux with AMD cards, unless it is set in `user_args`. `auto` uses blocks of up to 8,192 tokens. Both versions ran the same way, so the comparison stands, but runs pinned to 4096 do not compare directly with these numbers. Found by [@s-abhinav](https://github.com/s-abhinav) ([#10](https://github.com/vramcalculator/strata-gfx803/issues/10)).
- **Prompts:** [prompts.py](prompts.py) prints every prompt used here.

## Speed, `v0.7.0` against `v0.7.1`

| Qwen 4 35B on an RX 580 8 GB | Prefill `v0.7.0` | Prefill `v0.7.1` | | Decode `v0.7.0` | Decode `v0.7.1` | |
|---|---:|---:|---:|---:|---:|---:|
| **GSQ-RCO Q4_K_S** | 343 | **500** | **+46%** | 37.8 | **41.0** | **+9%** |
| **GSQ-RCO IQ3_S** | 451 | **528** | **+17%** | 37.0 | **45.7** | **+23%** |

Prefill is the median of 10 prompts (two starts, five different prompts of about 8,000 tokens each), as the engine reports it. Decode is 2,400 tokens per start after a warm-up that is not counted, average of two starts. Wait before the first word: 23.3 to 16.0 s (Q4_K_S), 17.7 to 15.1 s (IQ3_S).

Decode by task, tok/s, first / second start:

| Model | Version | Code | Prose | JSON | Web page | All, two starts |
|---|---|---:|---:|---:|---:|---:|
| GSQ-RCO Q4_K_S | `v0.7.0` | 42.7 / 43.7 | 28.9 / 30.7 | 44.3 / 39.3 | 39.7 / 40.1 | 37.8 / 37.8 |
| GSQ-RCO Q4_K_S | `v0.7.1` | 47.8 / 47.6 | 30.5 / 31.7 | 49.5 / 49.1 | 38.9 / 44.2 | 40.2 / 41.9 |
| GSQ-RCO IQ3_S | `v0.7.0` | 38.9 / 40.0 | 29.4 / 31.2 | 42.5 / 41.2 | 38.3 / 39.5 | 36.6 / 37.5 |
| GSQ-RCO IQ3_S | `v0.7.1` | 48.0 / 48.1 | 36.4 / 37.7 | 51.4 / 53.0 | 48.8 / 48.8 | 45.3 / 46.1 |

The two starts of one version can differ by several tok/s, mostly on prose. Read decode gains of a few percent as noise.

DFlash2 on `v0.7.1` with GSQ-RCO IQ3_S, two starts: 39.1 and 40.3 tok/s.

## Answers

Finished `v0.7.1` package, temperature 0, no thinking, 24 short questions and 8 prompts of 6,000 tokens with 3 lookups each:

| Model | Short questions | 6K lookups | Mean wait on the 6K prompts |
|---|---:|---:|---:|
| GSQ-RCO IQ3_S, MTP | 24/24 | 24/24 | 11.87 s |
| UD-Q2_K_XL, MTP | 24/24 | 24/24 | 11.63 s |
| GSQ-RCO Q4_K_S, MTP | 24/24 | 24/24 | 12.46 s |
| GSQ-RCO IQ3_S, DFlash2 | 24/24 | 24/24 | 11.95 s |

Card faults in the kernel log: 0.

The 8,000-token speed prompts ask for three records each. Q4_K_S found 14 of 15 in every start, on both versions. IQ3_S found 14 of 15 in both `v0.7.1` starts and 13 of 15 on `v0.7.0` (its first start was cut off after 24 tokens, so it is not counted).

## Tested and left out

- `STRATA_GFX803_GEMM=2`, the second attention kernel and the Q5 / Q8 kernels: no gain on this PC, so they are off.
- `--kv q4_0`: about 12% slower on a 34,000-token prompt and no faster at writing on one card. `--kv int8` stays the recommendation.
- `STRATA_SPEC_FIXED=1` or `STRATA_SPEC_COST=1` alone: no gain. Together: 40.3 against 36.9 tok/s (three starts each, 16 GB of RAM, a development build).

Every run: [ab-runs.txt](ab-runs.txt).

## Credits

- New writing and prompt kernels (`kq803`, `prod803`, 8 x 8 `upmix803`), on top of the nine from `v0.7.0`: [@Max-Korinek](https://github.com/Max-Korinek) ([#5](https://github.com/vramcalculator/strata-gfx803/issues/5)).
- Draft length settings and the measurements behind them: [@kaimrdzt](https://github.com/kaimrdzt) ([#8](https://github.com/vramcalculator/strata-gfx803/issues/8)).
