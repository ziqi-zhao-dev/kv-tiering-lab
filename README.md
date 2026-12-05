# kv-tiering-lab

Reproducible benchmarking, hardware profiling (`nsys` / `ncu`), cross-instance KV Cache transfer, and multi-tier KV offloading (HBM–DRAM–NVMe) laboratory for LLM serving engines (**vLLM V1** & **SGLang** + **Mooncake**).

## Repository Layout

```text
kv-tiering-lab/
  docker/         Parameterized Docker Compose & image tags (cu130 local / cu128 cloud fallback)
  bench/          Deterministic workload generator (loadgen.py), metrics scraper, summarizer & Roofline microbench
  configs/        Pinned engine launch scripts and multi-GPU / NVMe cloud preflight gates
  results/        Reproducible benchmark runs (requests.jsonl, metrics.prom, server.log, env.md)
  docs/           Capacity verification, engine source maps & cross-engine architecture comparisons
  diag/           CUDA / PCIe / nsys / ncu / Direct-IO hardware diagnostic microbenchmarks
  reports/        Quantitative technical reports (R1: Roofline & nsys; R2: PD Disaggregation & Multi-Tier KV)
```

## Core Experimental Disciplines

1. **Pinned Container Images**: All engine runs execute inside version-pinned Docker images (recorded with immutable digest in `results/env.md`).
2. **Equal-Token KV Pool Alignment**: Cross-engine comparisons (e.g., vLLM V1 `block_size=64` vs SGLang) explicitly pin identical KV token capacities (e.g., `32,768 tokens`) rather than relying on percentage heuristics.
3. **Statistical Rigor**: Every configuration runs `>= 3` trials with cold cache reset, reporting median and min/max along with exact hardware, topology, and transfer path metadata.
4. **Public Corpus Only**: All prompt workloads are constructed strictly from publicly disclosed corporate annual reports with fixed random seeds for deterministic prompt-hash reproducibility.

## Quick Start

See [docker/README.md](docker/README.md) for container setup (`cu130` local baseline and `cu128` cloud compatibility switching).

## License

Apache License 2.0. See [LICENSE](LICENSE).
