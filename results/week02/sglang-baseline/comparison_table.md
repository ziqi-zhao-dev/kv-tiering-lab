| Workload & Engine | `output_tok/s` | `TTFT P50 / P99 (ms)` | `TPOT P50 / P99 (ms)` | `kv_peak` | `prefix_hit` | `preemptions / retractions` | Evidence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Load A (B=4) · vLLM V1 | `171.49` | `149.36 / 1614.78` | `18.65 / 27.33` | `0.1761` | `63.87%` | `0` | `results/week01/vllm-load-a/aggregate.json` |
| Load A (B=4) · SGLang | `170.63` | `94.63 / 1796.38` | `18.64 / 28.62` | `0.1700` | `65.40%` | `0` | `results/week02/sglang-baseline/sglang-load-a/aggregate.json` |
| Load B (B=20) · vLLM V1 | `171.95` | `3108.22 / 10451.48` | `88.81 / 119.87` | `0.9980` | `0.00%` | `7` | `results/week01/vllm-load-b/aggregate.json` |
| Load B (B=20) · SGLang | `175.01` | `6247.97 / 14831.73` | `54.08 / 96.23` | `0.9800` | `0.53%` | `0` | `results/week02/sglang-baseline/sglang-load-b/aggregate.json` |
