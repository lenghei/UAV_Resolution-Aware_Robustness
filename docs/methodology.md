# Methodology

Freeze native data identities, exposure history and image/group partitions before
generating variants. Keep training size and runtime size in separate fields.
Compute effective object scale from actual resize/padding geometry. Fit relative
size bins only on eligible train annotations; preserve continuous scales.

FM_ENV describes the verified historical S/T choices. FM_DET currently describes
family and inference size at FP32/batch1. It is an abstract logical model, not a
registry admission result. The executable model must bind checkpoint identities,
class protocol, degradation implementation/hash and measured resource support.
Validate the joint configuration model before measuring cross-factor coverage.

Use native ten-class evaluation for finetuned YOLO checkpoints. Pretrained COCO
weights need a distinct common-class protocol; external LEAF is a separate track.
Validate channel order, resize gain, inverse boxes, class mapping and ignored
regions with independent fixtures. Legacy COCO-style ignore-union code is not an
official VisDrone evaluator. Do not use its fixed size bins in the new analysis.

Save raw scored predictions, source/label/weight hashes, actual command/config,
precision, backend, tensor shape, runtime versions and failure state per run.
Measure synchronized CUDA forward separately from in-memory preprocessing+NMS
and decode/I/O. Preserve warmup policy, power/thermal state and allocated/reserved
memory. Two-image smoke timing is not a stable deployment latency estimate.

Pair conditions within the same images/groups. Bootstrap clusters, replicating
image IDs when rebuilding GT/prediction collections, and recompute dataset AP.
Hold all variants of an image out together. Use nested grouped calibration and
condition holdouts as secondary stress tests. Account for multiplicity and report
negative effects, sparse strata and uncertainty rather than selecting successes.

Compare random, t-wise and active selection with identical measured-cell budgets
and development pools. Active queries cannot access held-out outcomes. Fit simple
surrogates only from measured data, compare noninteraction baselines, and report
error/calibration. Freeze task thresholds before confirmatory boundary analysis.
Configuration recommendations must include policy overhead and abstain in
unsupported regions. GT-dependent selection is an oracle analysis.
