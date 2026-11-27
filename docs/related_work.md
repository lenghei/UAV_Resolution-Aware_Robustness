# Related work: initial source map

This is an initial map, not a systematic novelty review or evidence of priority.

| Primary source | Relevance and remaining distinction |
| --- | --- |
| [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset) | Primary task, native labels and split identity. Local release/exposure still need audit. |
| [Official DET toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit) | Official ignore and AP/AR semantics; distinguish legacy COCO metrics. |
| [LEAF-YOLO authors](https://github.com/highquanglity/LEAF-YOLO) | External small-object model and weight sources; published timing is not local timing. |
| [FlamaPy](https://docs.flamapy.org/) | Feature-model analysis and configuration sampling, not AP prediction. Installed plugin source is the authority for API compatibility. |
| [UVL](https://github.com/Universal-Variability-Language) | Variability model syntax and tooling. |
| [On the Robustness of Object Detection Models on Aerial Images](https://arxiv.org/abs/2308.15378) | Aerial corruption evaluation. Read full methods before claiming a gap in compound conditions. |
| [Adaptive dynamic networks for object detection in aerial images](https://www.sciencedirect.com/science/article/abs/pii/S0167865522003907) | Existing resolution adaptation direction; compare against configuration selection rather than claim first adaptive resolution. |

Before submission, read full papers and add exact datasets, perturbations,
training requirements, runtime accounting and selection/validation protocols to
the comparison. UAV-Res has no novel detector training method; the proposed
contribution must be supported by configuration-space, sampling and boundary
evidence beyond a routine resolution benchmark.
