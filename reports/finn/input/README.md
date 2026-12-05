# Исходные модели

| Модель | Файл и интерфейс ONNX | SHA-256 |
| --- | --- | --- |
| CNV 2W2A | cnv-2w2a-baseline.onnx, [1,3,32,32] → [1,10] | 2b02a18b7a74181f31365c7c7f24e0ad101793bd8abf949ae9c29405cac64564 |
| ResNet‑18 W4A4 a2q 16b | resnet18-w4a4-a2q-16b-baseline.onnx, [1,3,32,32] → [1,10] | a55b059bb59807ce8f29ad32f781f3eb5e389765b068a14c448e01c18241c71c |
| YOLOv8n | COCO, [1,3,640,640]. Хеши партиции и входа указаны в манифесте | [Манифест проверки](../results/yolov8n/software_verification.json) |

Устройство xcu250-figd2104-2-e, такт 10 нс, Vivado/Vitis 2026.1. Конфигурации выбранного folding: [CNV](cnv-folding.json) и [ResNet‑18](resnet18-folding.json).
