# Benchmarking Tools (`bench/`)

## 1. Public Annual Report Corpus Policy

All real benchmark runs (W1-6+) must use **publicly disclosed listed-company annual reports** (e.g., SEC EDGAR 10-K filings or CNINFO public annual reports converted to UTF-8 `.txt`), stored locally under `data/raw/` (gitignored to avoid committing large raw documents).

- **English 10-K `.txt`**: use default `--chars-per-token 3.8`.
- **Chinese annual report `.txt`**: pass `--chars-per-token 1.4` and verify actual `prompt_tokens` in `requests.jsonl` against `block_size=64` alignment (`~1,536` for Load A, `~2,048` for Load B).

## 2. Deterministic Hash Verification (`--dry-run`)

Verify that two consecutive runs with identical parameters and seed yield the exact same `prompt_manifest_sha256`:

```bash
python3 bench/loadgen.py --workload A --seed 42 --allow-synthetic-corpus --dry-run
python3 bench/loadgen.py --workload B --seed 42 --allow-synthetic-corpus --dry-run
```

## 3. Live Workload Execution (vLLM V1 / SGLang)

```bash
# Workload A (<= 50% of 32,768-token KV pool, concurrency=4)
python3 bench/loadgen.py \
    --workload A \
    --base-url http://localhost:8000 \
    --corpus data/raw/public_annual_report.txt \
    --seed 42 \
    --output results/week01/vllm-load-a/run1/requests.jsonl

# Workload B (>= 300% of 32,768-token KV pool, round-robin, concurrency=20)
python3 bench/loadgen.py \
    --workload B \
    --base-url http://localhost:8000 \
    --corpus data/raw/public_annual_report.txt \
    --seed 42 \
    --output results/week01/vllm-load-b/run1/requests.jsonl
```
