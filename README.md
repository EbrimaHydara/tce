# TCE — Temporal Context Evaluation

TCE evaluates whether vision-language models use temporally relevant surveillance context when identifying a short target event. The repository contains a frozen 469-target multiple-choice exam with three controlled conditions:

- **TO** — 16 target frames only.
- **RTC** — 8 relevant before + 16 target + 8 relevant after frames.
- **ITC** — 8 irrelevant donor-before + 16 target + 8 irrelevant donor-after frames.

RTC and ITC contain the same 32-frame budget; only contextual relevance differs. The target frames, prompt, answer options, and answer order remain identical across conditions.

## Evaluators

The evaluator cohort is exactly:

- **Qwen3-VL-4B-Instruct** — `Qwen/Qwen3-VL-4B-Instruct`, pinned to `ebb281ec70b05090aa6165b016eac8ec08e71b17`, BF16, FlashAttention2.
- **InternVL3.5-8B** — `OpenGVLab/InternVL3_5-8B`, pinned to `9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79`, BitsAndBytes 8-bit weights with BF16 compute, one 448×448 visual patch per canonical frame.

Every canonical frame is retained. No evaluator may reduce the 16/32-frame contract to fit memory.

## Runtime

Validated target runtime:

- Python 3.10
- PyTorch 2.5.1+cu121
- CUDA 12.1
- Transformers 4.57.4
- Accelerate 1.1.1
- BitsAndBytes 0.50.2
- FlashAttention 2.7.4.post1
- qwen-vl-utils 0.0.14
- NVIDIA RTX 4080 SUPER (16 GB class)

## Setup

```bash
conda create --name tce_env --clone <compatible-python310-cuda121-env>
conda activate tce_env
python -m pip install -e .
python scripts/download_evaluators.py --model all
python -m pip check
```

Model weights are intentionally excluded from repository archives. `checkpoint.json` records the exact revisions, and the downloader fetches only those revisions.

## Dataset

The repository carries the small UCA annotation/split files but not the large video tree. Place or symlink the videos at:

```text
data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos
```

Derived clips under `data/clips/` are also excluded from Git archives; preserve or regenerate them locally as required by the metadata paths.

## Experiment workflow

The included metadata already defines 469 approved targets and 1,407 frozen TO/RTC/ITC trials. Run the model feasibility benchmark first:

```bash
tce experiments benchmark --samples 20
```

The deterministic 20-target benchmark ID is `bench_fb262b2a92a0`. A valid benchmark contains 120 rows: 20 targets × 3 conditions × 2 evaluators.

Create the scientific freeze only after that benchmark succeeds with valid parses and no runtime failures:

```bash
python -m data.processes.freeze
python -m data.processes.freeze --verify
```

Then run the full 469-target experiment:

```bash
tce experiments run
```

This produces 2,814 evaluator trials: 469 targets × 3 conditions × 2 evaluators. The runner persists every raw response atomically, supports resume, and generates scoring/statistics/tables/reports after the full cohort is complete. To run one evaluator at a time:

```bash
tce experiments run --model qwen
tce experiments run --model internvl
```

## Results

Fresh outputs are written under `experiments/results/`:

```text
benchmarks/
raw/
scored/
statistics/
tables/
reports/
```

The distributed repository intentionally starts with these directories empty.

## Scientific controls

- Prompt version: `tce_exam_v2`.
- Deterministic generation: `do_sample=false`.
- Conservative A/B/C parsing only; no semantic answer repair.
- Same target frames and answer ordering across TO/RTC/ITC.
- RTC/ITC: exactly 8 + 16 + 8 canonical frames.
- ITC donor source must differ from the target source.
- Primary comparison: RTC vs ITC.
- Secondary comparison: RTC vs TO.
- Cochran Q, exact McNemar tests with Holm adjustment, and source-video bootstrap intervals are generated from persisted outputs.

See `docs/TCE-System.md` for implementation details and `docs/TCE-Research.md` for the scientific design.
