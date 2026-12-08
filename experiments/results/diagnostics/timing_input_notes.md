# Timing / input-semantics audit

- **Qwen3-VL, frozen main study:** the evaluator receives the ordered canonical video frames with `sample_fps=4` and `raw_fps=4`. No explicit per-frame timestamps are supplied. The text prompt supplies only the target interval in input-relative seconds.
- **InternVL3.5, frozen main study:** the evaluator receives one image patch per canonical frame as ordered labels `Frame1`, `Frame2`, … followed by the same text prompt. The adapter does not pass FPS or per-frame timestamps to `model.chat`; its `sampling_fps` argument is not used to construct model input.
- **Qwen3-VL, frame-matched control:** the canonical target-only density is `matched_CTX1_count / target_duration`. Because Qwen temporal patching duplicates the final frame when the canonical count is odd, the control passes `qwen_processor_frame_count / target_duration` as the video FPS so the processor-level frame sequence still spans the target duration rather than an artificially longer clip. No per-frame timestamps are supplied. Recorded model-input FPS range: 5.9459–10.0000 fps across completed targets.
- **InternVL3.5, frame-matched control:** it receives only the denser ordered target-only numbered frames. The control does not add FPS, timestamps, or other timing metadata that InternVL did not receive in the main study.
- **Text-only control:** neither evaluator receives image/video content or timing metadata.

These statements describe the implemented adapter/control paths and do not alter the frozen main-study input semantics.
