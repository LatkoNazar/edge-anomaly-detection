# Migration map

These Git tags preserve all source branch tips and their original commit ancestry. Use a shallow clone for everyday work. The historical anomaly branch includes large Lightning checkpoints. Inspect old files as data and avoid loading untrusted serialized objects.

Training refers to `Edge-Optimized-Quality-Inspection-System-Model-Training`. Inspection refers to `Edge-Optimized-Quality-Inspection-System`. The snapshot links open the original branches in this repository.

| Source | Branch | Snapshot | Contents |
|---|---|---|---|
| MVTech-Edge-Optimization | master | [legacy/onnx](https://github.com/LatkoNazar/edge-anomaly-detection/tree/legacy/onnx) | Initial ONNX scripts, notebook, benchmark |
| Training | main | [legacy/training](https://github.com/LatkoNazar/edge-anomaly-detection/tree/legacy/training) | Anomalib training and device comparisons |
| Inspection | main | [legacy/inspection](https://github.com/LatkoNazar/edge-anomaly-detection/tree/legacy/inspection) | Earlier UI, backend and experiments |
| Inspection | anomaly_detection | [legacy/anomaly](https://github.com/LatkoNazar/edge-anomaly-detection/tree/legacy/anomaly) | Training artifacts and predictions |
| Inspection | efficientnet_b0_supervised_classification | [legacy/supervised](https://github.com/LatkoNazar/edge-anomaly-detection/tree/legacy/supervised) | Supervised baseline |

Ivan Kharkivskyi ([@johnkharkivskyi](https://github.com/johnkharkivskyi)) authored the original web app and GPU/UI updates in a8ede22 and 583fc77. The current Flask application is a separate implementation. Nazar Latko authored the earlier model work. Historical scores used other protocols and are excluded from the new tables.

```bash
git fetch origin tag legacy/training
git show legacy/training:benchmark_final_report.csv
```
