# Face AI Lab

Training, evaluation, and tooling for face detection (RetinaFace) and recognition (FaceNet) models used by [face-ai-service](https://github.com/mario-noobs/face-ai-service).

This is a standalone development/research repository — it is **not** a submodule of the main project.

## Repository Structure

```
face-ai-lab/
├── training/
│   ├── facenet/          # FaceNet training scripts
│   └── retinaface/       # RetinaFace training scripts
├── scripts/
│   ├── predict.py        # Single image / video / directory prediction
│   ├── encode.py         # Encode a face dataset into embeddings
│   ├── redis_import.py   # (Legacy) Import encodings to Redis
│   └── upload_models_to_s3.py  # Upload trained weights to S3/MinIO
├── model_architectures/
│   ├── facenet/          # FaceNet network definitions
│   └── retinaface/       # RetinaFace network definitions
├── utils/
│   └── box_utils.py      # Bounding box utilities for training
├── data/                  # .gitignore'd — datasets go here
│   └── lfw_pair.txt      # LFW evaluation pairs
├── model_weights/         # .gitignore'd — weights go here
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Model Weights

Download pre-trained weights and place them in `model_weights/`:

| Model | Backbone | File |
|-------|----------|------|
| RetinaFace | MobileNet 0.25 | `Retinaface_mobilenet0.25.pth` |
| RetinaFace | ResNet50 | `Retinaface_resnet50.pth` |
| FaceNet | MobileNet | `facenet_mobilenet.pth` |
| FaceNet | Inception-ResNet-v1 | `facenet_inception_resnetv1.pth` |

Or use the upload script to push weights to S3/MinIO:
```bash
python scripts/upload_models_to_s3.py \
    --endpoint http://localhost:9000 \
    --access-key admin \
    --secret-key 123456789 \
    --bucket face-models \
    --weights-dir model_weights/
```

## Prediction

```bash
# Single image prediction
python scripts/predict.py --mode predict

# Video detection
python scripts/predict.py --mode video --video-path input.mp4

# FPS benchmark
python scripts/predict.py --mode fps

# Directory batch prediction
python scripts/predict.py --mode dir_predict --input-dir img/ --output-dir img_out/
```

## Encoding a Face Dataset

Place images in `data/face_dataset/` with naming convention `Name_1.jpg`, `Name_2.jpg`, etc.

```bash
python scripts/encode.py --dataset-dir data/face_dataset/ --output-dir model_weights/
```

## Uploading Weights to S3/MinIO

After training or downloading weights:

```bash
python scripts/upload_models_to_s3.py \
    --endpoint http://localhost:9000 \
    --access-key admin \
    --secret-key 123456789 \
    --bucket face-models \
    --weights-dir model_weights/
```

## Related Repositories

- [face-ai-service](https://github.com/mario-noobs/face-ai-service) — Stateless inference microservice (production)
- [face-microservice](https://github.com/mario-noobs/face-microservice) — Parent orchestration repo

## References

- [Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface)
- [facenet-pytorch](https://github.com/bubbliiiing/facenet-pytorch)
- [retinaface-pytorch](https://github.com/bubbliiiing/retinaface-pytorch)
