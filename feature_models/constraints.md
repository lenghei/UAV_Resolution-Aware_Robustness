# Feature-model contract

FM_ENV has nine S/T combinations from the original `run_data_pipeline.py`.
S2 brightness=80/255, contrast=0.3; S3 brightness=-50/255, contrast=-0.2.
T2 uses MotionBlur(7,7); T3 MotionBlur(21,21), then Gaussian sigma=5.477226.
These are historical software parameters, not physical altitude/speed models.
Albumentations kernel randomness and the source script's global RNG/file ordering
prevent an unqualified bitwise reproducibility claim. Existing transformed images
must be hashed; S1T1 may differ from CLEAN due to JPEG re-encoding.

FM_DET is an abstract family × inference-size model: 12 logical settings.
FP32 and batch-one are mandatory pilot settings. Training resolution belongs to
the checkpoint registry, not the inference-size feature. The model does not imply
that all families/weights are admitted or supported. LEAF remains external.

The logical joint design has 9×12=108 family-level settings, NOT the requested
117 checkpoint-level core. The old 13 weight identities × 9 S/T conditions could
explain 117 at one inference size; expanding all three sizes gives 351.
That interpretation requires confirmation before generating an executable matrix.
No memory/accuracy constraint is inferred from the feature hierarchy.

FlamaPy handles parsing, satisfiability, configuration enumeration and SAT-based
t-wise samples. Coverage is independently checked against all legal positive AND
negative feature pairs. Independent ENV/DET samples do not guarantee cross-model
pair coverage; a joint model/sampler is required before the sampling experiment.
No AP predictor is encoded in either model.
