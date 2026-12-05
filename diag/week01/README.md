# W1-DIAG: Hardware Topology & Profiling Permissions Smoke Test

- **Date**: 2026-11-30
- **Hardware**: Intel i7-12700K + 64 GB DDR5 + NVIDIA GeForce RTX 4060 Ti 16 GB (AD106, CC 8.9, PCI `0000:01:00.0`)
- **Container Toolchain**: `nvidia/cuda:13.0.2-devel-ubuntu24.04` (`nvcc 13.0.88`, `ncu 2025.3.1.0`) with `--gpus all --cap-add=SYS_ADMIN`
- **Artifacts**:
  - Raw PCIe / NUMA / kernel param output: [`topology.txt`](./topology.txt)
  - Minimal CUDA kernel (`N = 1,048,576` floats): [`vector_add.cu`](./vector_add.cu)
  - Container `nvcc` + `ncu -k regex:vec_add` counter log: [`nvcc_ncu_smoke.txt`](./nvcc_ncu_smoke.txt)

## Conclusions (<= 5 Lines)

1. **PCIe Topology Confirmed (`Gen4 x8`, CPU-Direct)**: `LnkCap` is `Speed 16GT/s, Width x8` attached directly to CPU Root Port `00:01.0` (NUMA Node 0, CPUs `0-19`); idle `LnkSta: 2.5GT/s (downgraded), Width x8` is normal ASPM L1 power saving, locking W3 PCIe microbenchmark upper bound to `~12–13 GB/s` unidirectional (not x16).
2. **Storage Topology Bonus (for W10/W12 NVMe KV Tier)**: `lspci -tv` confirms the `ZHITAI TiPlus7100` NVMe (`02:00.0`) is wired directly to CPU lanes (`00:06.0`), whereas the other three DRAM-less NVMe drives sit behind the PCH; Stage 2 NVMe KV offloading should target the CPU-direct `TiPlus7100`.
3. **Host Profiling Permissions Unlocked**: `NVreg_RestrictProfilingToAdminUsers=0` applied via `/etc/modprobe.d/` + `update-initramfs` + reboot, verified by `RmProfilingAdminOnly: 0` in `/proc/driver/nvidia/params`.
4. **Container `ncu` Offline Smoke Test Passed**: Under `--cap-add=SYS_ADMIN` with `-k regex:vec_add`, `ncu` profiled `vec_add` (CC 8.9, 7 passes) cleanly with zero `ERR_NVGPUCTRPERM` errors.
5. **First-Hand Memory-Bound & 32 MB L2 Observation**: `vec_add` (`4 MB × 3 = 12.58 MB`, `32.26 us`) hit `dram__throughput = 93.12%` vs `sm__throughput = 10.43%` (classic memory-bound); apparent `390 GB/s` exceeds `288 GB/s` GDDR6 because the `4 MB` output write is absorbed by the 4060 Ti's `32 MB` L2 cache (`2 × 4.19 MB` DRAM reads alone = `~260 GB/s ≈ 90%`), directly foreshadowing W6-DIAG's `>= 64 MB` L2 flush requirement.
