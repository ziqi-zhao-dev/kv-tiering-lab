| Workload & Engine | `output_tok/s` | `TTFT P50 / P99 (ms)` | `TPOT P50 / P99 (ms)` | `kv_peak` | `prefix_hit` | `preemptions / retractions` | Evidence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Load A (B=4) · vLLM V1 | `171.49` | `149.36 / 1614.78` | `18.65 / 27.33` | `0.1761` | `63.87%` | `0` | `results/week01/vllm-load-a/aggregate.json` |
| Load B (B=20) · vLLM V1 | `171.95` | `3108.22 / 10451.48` | `88.81 / 119.87` | `0.9980` | `0.00%` | `7` | `results/week01/vllm-load-b/aggregate.json` |
| Load B (B=20) · SGLang | `174.40` | `6251.40 / 14471.17` | `56.45 / 96.93` | `0.9900` | `0.00%` | `0` | `results/week03/radix-off/sglang-load-b/aggregate.json` |
