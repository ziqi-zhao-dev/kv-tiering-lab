| Workload & Engine | `output_tok/s` | `TTFT P50 / P99 (ms)` | `TPOT P50 / P99 (ms)` | `kv_peak` | `prefix_hit` | `preemptions / retractions` | Evidence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Load B (B=20) · SGLang Radix ON | `175.01` | `6247.97 / 14831.73` | `54.08 / 96.23` | `0.9800` | `0.53%` | `0` | `results/week02/sglang-baseline/sglang-load-b/aggregate.json` |
| Load B (B=20) · SGLang Radix OFF | `174.40` | `6251.40 / 14471.17` | `56.45 / 96.93` | `0.9900` | `0.00%` | `0` | `results/week03/radix-off/sglang-load-b/aggregate.json` |
| Load B (B=20) · vLLM V1 | `171.95` | `3108.22 / 10451.48` | `88.81 / 119.87` | `0.9980` | `0.00%` | `7` | `results/week01/vllm-load-b/aggregate.json` |
