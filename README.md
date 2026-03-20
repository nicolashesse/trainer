# AI Personal Trainer

Real-time exercise form analysis and coaching using pose estimation and machine learning.

## Vision
Film yourself in the gym and receive live feedback on form, rep counting, and coaching cues.

## Stack
- **Pose estimation**: MediaPipe Pose / YOLOv8-pose
- **Video processing**: OpenCV
- **ML framework**: PyTorch
- **Inference export**: ONNX

## Setup

```bash
conda create -n trainer python=3.11
conda activate trainer
pip install -r requirements.txt
```

## Project Structure

```
data/           Raw and processed video/label data (gitignored)
notebooks/      Exploration and prototyping
src/
  data/         Pose extraction, dataset classes
  models/       Model architecture definitions
  training/     Training loops and loss functions
  inference/    Real-time inference pipeline
configs/        YAML hyperparameter configs
outputs/        Checkpoints and logs (gitignored)
```

## Quick Start

Run live webcam pose detection:

```bash
python -m src.inference.live_inference
```

## Roadmap
- [ ] Data collection pipeline (record + label exercises)
- [ ] Pose keypoint extraction from video
- [ ] Exercise classification model (squat, deadlift, bench, etc.)
- [ ] Rep counter
- [ ] Form scoring / feedback generation
- [ ] Real-time overlay on live feed
- [ ] Mobile / edge deployment (ONNX)
