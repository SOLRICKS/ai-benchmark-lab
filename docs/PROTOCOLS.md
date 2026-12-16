# Experiment protocols

## Inference optimization

Compare the same model with and without one optimization. Separate exact operations from approximate or reuse-based methods. Keep all other inputs fixed. Record output hashes and numerical or aligned media deviations; SDR SSIM/PSNR is not proof of tensor equivalence. Report kernel microbenchmarks separately from end-to-end inference.

## HDR processing

Use the same source and matched encode settings where possible. Measure processing separately from codec effects. SDR bypass versus HDR encoding is a pipeline comparison, not a same-color-space fidelity test. Record FFprobe stream metadata (color primaries, transfer, matrix, pixel format and mastering/CLL side data where present), inspect known luminance ramps and use a calibrated HDR display. Metadata alone does not prove HDR fidelity. Automatic HDR quality scoring is not implemented.

## Temporal filtering

Compare bypass against one filter or strength at a time. Include static scenes, slow pans, rapid motion, fine textures, high-contrast edges and cuts. Use aligned references where possible. Inspect ghosting, detail retention and edge stability; motion residuals alone are not proof of improved quality.

## Video restoration

Use annotated damaged frames with known frame indices and a clean reference. Measure detection precision/recall and repair quality on damaged ranges; score unchanged regions separately. Check cuts, occlusions and no-defect negative examples. Report detection and repair timing separately when assessing their costs individually.

## Generative video conditioning

Use the same checkpoint, workflow, seeds, prompts and controlled settings for each comparison. Change only the intended conditioning or model component. Repeat across prompts and seeds, and separate text-to-video from image-to-video. Select evaluation criteria before generation, such as motion plausibility, identity stability, detail retention and artifacts. For silent performance, review speech-like mouth motion separately from ordinary expression and body movement; absence of audio does not establish visual silence. Use blinded randomized reviews with defined rating criteria and record reviewer agreement and failures.
