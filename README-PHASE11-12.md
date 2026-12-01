# TCE Phases 11–12 — Evaluators and Benchmark

This batch implements the three frozen evaluator adapters and the deterministic runtime/VRAM benchmark layer.

## Complete replacement files

- `README.md`
- `docs/TCE-System.md`
- `configs/tce.yaml`
- `pyproject.toml`
- `models/evaluators/base.py`
- `models/evaluators/qwen/model.py`
- `models/evaluators/internvl/model.py`
- `models/evaluators/llava/model.py`
- `models/evaluators/qwen/checkpoint.json`
- `models/evaluators/internvl/checkpoint.json`
- `models/evaluators/llava/checkpoint.json`
- `models/registry.py`
- `experiments/benchmark.py`
- `cli/experiments.py`

## Scientific behavior

- consumes the frozen Phase-9 canonical frames without changing frame selection;
- one independent A/B/C question per trial;
- exact `tce_exam_v2` prompt wording;
- conservative response parsing: bare A/B/C, an explicit `Answer: B`/`Option B` form, or a leading punctuated choice such as `B. ...` is valid; arbitrary prose is never searched for a choice letter;
- preserves genuinely ambiguous/invalid parse failures as benchmark failures rather than semantically repairing them;
- `--samples N` samples N targets and benchmarks all TO/RTC/ITC trials for each selected target;
- evaluator models are loaded one at a time and unloaded between models;
- benchmark rows are persisted after every trial and safely resumable;
- `--force` replaces only the selected model rows for the same benchmark definition;
- runtime projections are calculated from measured TO+RTC+ITC means for 100, 300, and all currently frozen targets.

## Backend notes

- Qwen uses `Qwen/Qwen2.5-VL-7B-Instruct-AWQ` through Transformers and requires a compatible AWQ runtime. Every canonical frame is retained, but the adapter bounds model-specific pixel resolution to 64–128 visual-token-equivalent pixel units (`50176..100352` pixels/frame) so 32-frame RTC/ITC trials fit the 16 GB GPU.
- InternVL uses `OpenGVLab/InternVL2_5-2B` through its Transformers remote-code interface and canonical 448×448 per-frame preprocessing. The 32-frame RTC/ITC workload requires FlashAttention2 on the 16 GB TCE GPU; eager attention is not accepted as the benchmark candidate because the smoke test OOMed.
- LLaVA preserves the selected `lmms-lab/LLaVA-NeXT-Video-7B-32K` checkpoint and therefore uses the native LLaVA-NeXT Python package. The adapter selects `LlavaLlamaForCausalLM` explicitly through the native `llava_mistral` loader selector, supplies one explicit NF4 bitsandbytes `quantization_config` compatible with Transformers 4.49, enables FlashAttention2, and uses direct video-frame processor preprocessing. It is not silently replaced with a Hugging Face-converted LLaVA checkpoint.

Evaluator `checkpoint.json` files intentionally remain `downloaded=false` and `revision=null` until the local checkpoint download script records the exact Hugging Face commit SHA.

## Benchmark outputs

- `experiments/results/benchmarks/benchmark.csv`
- `experiments/results/benchmarks/benchmark_summary.csv`

A 20-target benchmark across all three evaluators contains 20 × 3 conditions × 3 models = 180 raw benchmark rows and 9 model-condition summary rows.

## 16 GB smoke-test dependency

InternVL's official code uses FlashAttention2 for efficient long video attention. Install it inside `tce_env` after PyTorch is already present:

```bash
python -m pip install -U packaging ninja
ninja --version
nvcc --version
MAX_JOBS=4 python -m pip install "flash-attn==2.8.3" --no-build-isolation
```

Then verify `python -c "import flash_attn; print(flash_attn.__version__)"` before rerunning the one-target smoke tests.

### Phase-12 feasibility correction (v4)

The original `lmms-lab/LLaVA-NeXT-Video-7B` 4K checkpoint was empirically rejected before the full benchmark. Its configuration exposes a 4096-token window, while TCE RTC/ITC uses 32 canonical frames and the checkpoint's 336/14 vision grid with stride-2 pooling yields about 144 visual tokens per frame (~4608 visual tokens before prompt text). The selected replacement is `lmms-lab/LLaVA-NeXT-Video-7B-32K`, the same LLaVA-NeXT-Video 7B family with a 32768-token context window. The feasibility candidate is pinned to revision `c57a4c3d929968c32e0883cbfece239bdd0246bc` and can be installed with `python scripts/switch_llava_32k.py`. This is a documented pre-freeze feasibility substitution, not a silent model change.

Qwen remains the exact AWQ checkpoint; v4 enables `flash_attention_2`, recommended by Qwen for memory saving in multi-image/video workloads, while retaining all canonical frames and the same fixed per-frame pixel bounds across TO/RTC/ITC.

Benchmark CSV rows now persist `prediction`, `parse_status`, and `raw_response`; legacy Phase-12 benchmark CSVs are migrated in memory and rewritten in the new schema on the next run.

## Phase 11 runtime compatibility (v5)

- The frozen PyTorch runtime remains `torch 2.5.1+cu121`. Qwen FlashAttention2 is pinned to `flash-attn 2.7.4.post1`; FlashAttention 2.8.3 uses `torch.library.wrap_triton`, which is unavailable in PyTorch 2.5.1.
- LLaVA-NeXT-Video-7B-32K remains the selected LLaVA family checkpoint. Its pinned native Mistral `generate()` path does not propagate the video modality into multimodal preparation, so TCE explicitly prepares the canonical frames with `modalities=["video"]` and then runs the parent Mistral generator on the resulting embeddings. No frames are removed or substituted.
- InternVL is unchanged. Because FlashAttention is an environment-wide dependency, rerun the 1-target InternVL smoke test after the FlashAttention pin before declaring the three-model runtime gate complete.
\n\n### LLaVA generation hardening\n\nFor the frozen single-example, unpadded benchmark path, the adapter supplies an explicit all-ones 2D attention mask whenever native multimodal preparation returns `None`, and passes an explicit pad token ID (dedicated pad token when available, otherwise EOS). This removes GenerationMixin ambiguity without changing the canonical frames or prompt.\n