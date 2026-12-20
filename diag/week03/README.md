# W3-DIAG: PCIe 4.0 x8 Host-Device Transfer Microbenchmark (`copybw.cu` · RTX 4060 Ti / AD106)

- **Date**: 2026-12-20
- **Hardware**: Intel Core i7-12700K (12 MiB L2 total, 25 MiB L3, NUMA Node 0) + 64 GB DDR5 + NVIDIA GeForce RTX 4060 Ti 16 GB (AD106, SM 8.9, PCI `0000:01:00.0` direct to CPU Root Port, `asyncEngineCount = 2`, GDDR6 `288.0 GB/s` SI peak)
- **PCIe Link Verification (Host Sysfs & `nvidia-smi -q`)**:
  - **Idle (GPU P-state P5, dynamic link speed downshift)**: `5.0 GT/s PCIe x8` (`PCIe Generation Current: 2 / Device Current: 2 / Max: 4 / Host Max: 5`, `Link Width: 8x`, `Replays Since Reset: 0`)
  - **Active (during `copybw` transfer)**: `16.0 GT/s PCIe x8` (`PCIe Generation Current: 4 / Device Current: 4`, `Link Width: 8x`)
  - **Unidirectional Link-Layer Ceiling**: $16.0\text{ GT/s} \times 8 / 8 \times (128/130) \approx 15.754\text{ GB/s}$ (`14.672 GiB/s`)
- **Container Toolchain**: `nvidia/cuda:13.0.2-devel-ubuntu24.04` (`nvcc 13.0.88`, `CUDA Driver/RT 13.0 / 13.0`) with `--gpus all --ulimit memlock=-1:-1 --ulimit stack=67108864` (`ulimit -l: unlimited`)
- **Build Command**: `nvcc -O3 -arch=sm_89 -o /tmp/copybw copybw.cu`
- **Artifacts**:
  - Zero-dependency CUDA microbenchmark source: [`copybw.cu`](./copybw.cu)
  - Unmodified raw benchmark log (`--target-mb 512`, `iters` clamped to `[20, 4000]`): [`copybw_output.txt`](./copybw_output.txt)

---

## 1. Full Transfer-Size Sweep (SI `GB/s`, `1 GB = 10^9 B`)

- **Methodology**: Host buffers (`64 MiB` pageable + `2 x 64 MiB` `cudaHostAlloc` pinned) are first-touched via `std::memset` before timing; a 64 KiB round-trip integrity check and `10 x 16 MiB` bidirectional bursts wake the PCIe link from idle GPU P-state downshift / ASPM low-power state to Gen4 `16 GT/s`.
- **Repeatability**: Two consecutive independent runs agreed within `< 0.1%` on steady-state `64 MiB` unidirectional pinned (`12.25/12.24 GB/s` H2D, `13.51/13.50 GB/s` D2H) and `<= 2.5%` on `64 MiB` bidirectional (`18.83/19.30 GB/s`).

| Size | Bytes | `Iters` | `Page H2D (GB/s)` | `Page D2H (GB/s)` | `Pin H2D (GB/s)` | `Pin D2H (GB/s)` | `Pin Bidir* (GB/s)` | KV-Offload Anchor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `64 KiB` | `65,536` | `4000` | `6.06` | `4.54` | `10.64` | `11.91` | `19.72` | Qwen2.5-7B 64-tok 1-layer 1-side |
| `128 KiB` | `131,072` | `4000` | `7.90` | `6.73` | `11.78` | `12.66` | `22.17` | 1-layer K+V |
| `256 KiB` | `262,144` | `2048` | `8.81` | `7.41` | `12.39` | `13.09` | `21.48` | — |
| `512 KiB` | `524,288` | `1024` | `9.43` | `7.85` | `12.74` | `13.30` | `22.34` | Peak Bidir point |
| `1 MiB` | `1,048,576` | `512` | `9.28` | `7.95` | `12.78` | `13.34` | `19.02` | Peak Pin H2D point |
| `2 MiB` | `2,097,152` | `256` | `10.46` | `9.77` | `12.13` | `13.43` | `18.72` | — |
| `3.5 MiB` | `3,670,016` | `147` | `11.13` | `11.36` | `12.19` | `13.46` | `18.75` | All-28-layer 64-tok KV block |
| `4 MiB` | `4,194,304` | `128` | `11.23` | `11.13` | `12.19` | `13.46` | `18.75` | — |
| `8 MiB` | `8,388,608` | `64` | `11.69` | `11.91` | `12.22` | `13.49` | `18.87` | — |
| `16 MiB` | `16,777,216` | `32` | `11.98` | `12.37` | `12.25` | `13.51` | `18.87` | — |
| `32 MiB` | `33,554,432` | `20` | `12.02` | `12.51` | `12.24` | `13.51` | `18.89` | — |
| `64 MiB` | `67,108,864` | `20` | `12.22` | `12.69` | `12.25` | `13.51` | `18.83` | Steady-state saturation anchor |

> `* Pin Bidir` = aggregate `(2 * bytes * iters) / joint_makespan` across two `cudaStreamNonBlocking` streams fenced via cross-stream `cudaStreamWaitEvent`.

---

## 2. KV-Offload Anchor Summary (Qwen2.5-7B-Instruct-AWQ · 64-Token Block)

| Anchor Size | `Pin H2D (GB/s \| GiB/s)` | `Pin H2D Latency (us)` | `Pin D2H (GB/s \| GiB/s)` | `Pin D2H Latency (us)` | `% of 15.754 GB/s Link` (max unidir) | `Pin / Page` (unrounded raw, H2D \| D2H) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `64 KiB` | `10.64 \| 9.91` | `6.16` | `11.91 \| 11.09` | `5.50` | `75.6%` | `1.76x \| 2.62x` |
| `128 KiB` | `11.78 \| 10.97` | `11.13` | `12.66 \| 11.79` | `10.36` | `80.3%` | `1.49x \| 1.88x` |
| `3.5 MiB` | `12.19 \| 11.35` | `301.14` | `13.46 \| 12.53` | `272.73` | `85.4%` | `1.10x \| 1.18x` |
| `64 MiB` | `12.25 \| 11.41` | `5478.67` | `13.51 \| 12.58` | `4966.24` | `85.8%` | `1.00x \| 1.07x` |

- **Key Ratios (exact `copybw_output.txt` unrounded output)**:
  - **Pipelined Pinned `3.5 MiB / 64 KiB` BW Ratio**: H2D `1.15x` | D2H `1.13x`
  - **1 KV Block (`3.5 MiB`) Pipelined Pinned Time**: H2D `56 x 64 KiB = 344.9 us` vs `1 x 3.5 MiB = 301.1 us` (`+43.8 us`); D2H `56 x 64 KiB = 308.1 us` vs `1 x 3.5 MiB = 272.7 us` (`+35.4 us`)
  - **1 KV Block (`3.5 MiB`) Pageable `56 x 64 KiB` vs Pinned `1 x 3.5 MiB`**: H2D `~605.6 us` vs `301.1 us` (`2.01x`); D2H `~808.4 us` vs `272.7 us` (`2.96x`)

---

## Conclusions (<= 5 Lines)

1. **PCIe 4.0 x8 Ceiling & H2D/D2H Asymmetry**: Active link wakes from idle P-state P5 (`5.0 GT/s x8`) to Gen4 (`16.0 GT/s x8`, `0` replays), saturating `64 MiB` Pinned at **`12.25 GB/s` (`11.41 GiB/s`, `77.8%` link) H2D** and **`13.51 GB/s` (`12.58 GiB/s`, `85.8%` link) D2H** — confirming Gen4 x8 (half of x16) and the `+10.3%` advantage of GPU-initiated posted `MWr` writes (D2H) over non-posted `MRd` + split `CplD` reads (H2D); under 64-bit 4DW TLP framing (`24 B` overhead: `2B STP + 2B Seq + 16B Hdr + 4B LCRC`), `85.8%` exceeds the `MPS = 128 B` raw ceiling (`84.2%`, `13.27 GB/s`), pointing to `MPS = 256 B` (post-hoc hypothesis, verifiable via `sudo lspci -s 0000:01:00.0 -vv`).
2. **Pageable Staging Penalty Is Size- & Overlap-Dependent**: At `64 KiB`, Pageable collapses to `6.06 / 4.54 GB/s` (`1.76x` H2D / `2.62x` D2H slower than Pinned; `2.96x` slower than `3.5 MiB` Pinned D2H), and still trails `1.10x / 1.18x` at `3.5 MiB`. At `64 MiB`, uncontended single-stream Pageable reaches `12.22 / 12.69 GB/s` (`1.00x / 1.07x`) — post-hoc hypothesis: CUDA's chunked double-buffered staging pipeline hides i7-12700K DDR5 CPU `memcpy` behind the narrower `12.25 GB/s` Gen4 x8 link, yet still burns a CPU core, adds `1–2x` extra host staging traffic (depending on L3 residency), and breaks host non-blocking async overlap (falsifiable via `nsys` CPU-thread + concurrent-kernel overlap test).
3. **Pipelined `64 KiB` vs `3.5 MiB` & Real Gather/Scatter Trade-Off**: Back-to-back `cudaMemcpyAsync` on one `cudaStreamNonBlocking` keeps inter-descriptor gap down to `~0.65–0.81 us`, so `56 x 64 KiB` Pinned (`344.9 / 308.1 us`) trails `1 x 3.5 MiB` (`301.1 / 272.7 us`) by only `43.8 us` H2D / `35.4 us` D2H (`1.15x / 1.13x`). Because an extra VRAM Gather/Scatter pass over `2 x 3.67 MB = 7.34 MB` at W2-DIAG's coalesced `242.61 GB/s` already costs `~30.3 us` of Decode GDDR6 bandwidth (leaving only `~5.1–13.5 us` net DMA gain), layer coalescing is decisively worthwhile when removing `56x` host sync/Python dispatch, packing finer pages (e.g., `page_size=1`), or feeding NVMe `O_DIRECT`.
4. **AD106 Dual Copy Engines (`asyncEngineCount = 2`) Deliver True Full-Duplex Overlap**: Contrary to single-engine assumptions for consumer GPUs, AD106 reports `2` async copy engines and hits **`22.34 GB/s`** bidirectional at `512 KiB` (`85.8%` of `H2D + D2H`), settling at **`18.75–18.89 GB/s`** across `3.5–64 MiB` (`18.75 / 18.83 GB/s` at `3.5 / 64 MiB`, `73.1%` of `H2D + D2H`, `1.54x` H2D / `1.39x` D2H). Post-hoc hypothesis: both step-downs (`Pin Bidir` `22.34 -> 19.02 GB/s` at `512 KiB -> 1 MiB` and `Pin H2D` `12.78 -> 12.13 GB/s` at `1 -> 2 MiB`) align at the `1–2 MiB` aggregate host working-set boundary (while `16 -> 32 -> 64 MiB` across `25 MiB` L3 stays flat), suggesting `2 MiB` page/IOTLB boundary, DMA chunking, or Root Complex credit transition (falsifiable via non-repeating streaming buffer offsets, `2 MiB` hugepage pinning, and Intel `uncore_imc_free_running` counters).
5. **Cross-Tier Calibration & Decode Overlap Budget**: Against `64 MiB` steady-state PCIe (`12.25 / 13.51 GB/s`), GDDR6 peak (`288.0 GB/s`) is **`23.5x` Pin H2D / `21.3x` Pin D2H**, and W1-6 Load A effective GDDR6 (`~255 GB/s`) is **`20.8x` H2D / `18.9x` D2H**. Anchored to W1-6 Load A `TPOT P50 = 18.65 ms` (W2-3 SGLang `18.64 ms`), one Decode step can theoretically hide up to **`61` full `3.5 MiB` blocks (`3,904` tok, `223.9 MB` out of `~227.3 MB` raw window)** of H2D prefetch, **`68` blocks (`4,352` tok, `249.6 MB` out of `~251.0 MB`)** of D2H offload, or **`95` blocks (`6,080` tok, `348.7 MB` out of `~349.7 MB`)** aggregate bidirectional KV traffic.
