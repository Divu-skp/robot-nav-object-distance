| Variant | Device | Precision | Size (MB) | Inference (ms) | End-to-end FPS | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|
| YOLO26s (PyTorch) | GPU | FP32 | 20.3 | 7.8 | 111.2 | 0.538 | 0.326 |
| YOLO26n (PyTorch) | GPU | FP32 | 5.4 | 8.3 | 106.4 | 0.432 | 0.258 |
| YOLO26n FP16 (PyTorch) | GPU | FP16 | 5.4 | 8.9 | 99.4 | 0.432 | 0.259 |
| YOLO26s FP16 (PyTorch) | GPU | FP16 | 20.3 | 9.1 | 97.4 | 0.538 | 0.326 |
| YOLO26s (PyTorch) | CPU | FP32 | 20.3 | 92.0 | 10.7 | 0.538 | 0.326 |
| YOLO26n (PyTorch) | CPU | FP32 | 5.4 | 49.9 | 19.6 | 0.432 | 0.258 |
| YOLO26n ONNX Runtime | CPU | FP32 | 9.8 | 23.0 | 39.1 | 0.419 | 0.249 |
| YOLO26n OpenVINO | CPU | FP32 | 10.0 | 35.6 | 26.2 | 0.419 | 0.248 |
| YOLO26n OpenVINO INT8 | CPU | INT8 | 3.3 | 23.2 | 39.1 | 0.407 | 0.234 |
| YOLO26n pruned 40% (PyTorch) | GPU | FP32 | 5.4 | 7.9 | 106.1 | 0.413 | 0.248 |
| YOLO26n pruned 40% (PyTorch) | CPU | FP32 | 5.4 | 49.9 | 19.4 | 0.413 | 0.248 |
