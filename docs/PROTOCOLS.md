# Technology-specific experiment protocols

## GPU Optimizer
Compare native model vs one explicit optimization mode. Exact fusion and approximate/reuse modes are separate experiments. Keep all other inputs fixed. Capture output hashes and aligned tensor/media deviation (decoded SDR SSIM/PSNR is only a proxy, not exact tensor equivalence). Use existing `tests/gpu_optimizer/benchmark_gpu_optimizer_fusion.py` in comfyui-solricks for kernel microbenchmarks, separately labeled. Do not equate kernel speedup with end-to-end inference.

## TrueHDR
Use the same source and matched encode settings where possible. Measure node processing separately from codec effects with separate workflows. Bypass SDR vs HDR encode is a pipeline comparison, not a same-color-space fidelity test. For quality, record FFprobe stream metadata (color primaries, transfer, matrix, pixel format and mastering/CLL side data where present), verify HDR10/PQ behavior against known luminance ramps, and inspect on a calibrated HDR display. Metadata alone does not prove HDR fidelity. No automatic HDR score in v0.1.0.

## Video TAA + DLAA
Compare bypass vs one preset/intensity at a time. Include static, slow pan, rapid motion, fine textures, high contrast edges and scene cuts. Prefer lossless aligned source/reference; use synthetic high-resolution downsampled reference and natural video. Inspect ghost trails, detail retention and edge stability; use motion residual only alongside coverage and detail fidelity. Existing `tests/taa_dlaa/benchmark_taadlaa.py` is a complementary node-level test.

## Shot Repair
Create annotated damaged frames from a clean source with known frame indices. Compare detection precision/recall and repair metrics on damaged ranges; score unchanged regions separately. Check cuts, occlusions and no-defect negative examples. Run scan and repair separately if assessing their costs individually. Manual annotations and external detection evaluation are required in v0.1.0.

## Natural Facial Motion MiniMax H3
Use same checkpoint, workflow, seed, prompt, LoRA loader placement and fixed strength for each paired prompt. Include frontal/three-quarter/profile views, head turn, blinks and subtle expressions. Repeat across prompts/seeds, T2V and I2V separately. Blind randomized reviews: expression naturalness, blink plausibility, motion diversity, identity stability, and artifacts (1–5 anchored scale, 1=poor, 3=acceptable, 5=excellent). Record reviewer count, disagreement and failures. Automated face/landmark evaluation is future work.

## Silent Acting MiniMax H3
Use same H3 checkpoint and fixed seed/prompt/strength. Explicitly request silent acting with natural non-speaking expressions; include negative controls that should allow ordinary non-speech mouth motion. Review speech-like mouth movement (count intervals/seconds), expression/head/body motion preservation, identity and artifacts. Do not reward frozen faces or closed mouths as sufficient. Blind A/B review with predefined annotations; audio absence is not evidence that the mouth did not move. Automated mouth-landmark evaluation is future work.
