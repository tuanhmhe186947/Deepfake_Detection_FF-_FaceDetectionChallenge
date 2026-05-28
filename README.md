# Deepfake Lip Detection

Deepfake lip-region classification pipeline extracted from the original Colab notebook into reusable Python scripts. The default model is a compact CNN-GRU baseline, with an optional ResNet+Transformer experiment matching the stronger notebook variant.

## Project Structure

```text
.
|-- dataset.py          # Dataset wrapper for lip frame sequences
|-- model.py            # CNN-GRU classifier
|-- preprocess.py       # Extract lip-frame sequences from videos
|-- train.py            # Training entry point
|-- evaluate.py         # Evaluation entry point
|-- requirements.txt
|-- requirements-preprocess.txt
|-- data/               # Local datasets, ignored by git
|-- models/             # Local checkpoints, ignored by git
`-- outputs/            # Training/evaluation reports, ignored by git
```

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- NumPy
- scikit-learn
- Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

Install preprocessing dependencies only when you need to build the `.npz` dataset from videos:

```bash
pip install -r requirements-preprocess.txt
```

## Build Dataset From Videos

Expected raw video layout:

```text
raw_videos/
|-- fake/
|   `-- *.mp4
`-- real/
    `-- *.mp4
```

Extract lip-region sequences:

```bash
python preprocess.py \
  --dataset-dir raw_videos \
  --predictor-path models/shape_predictor_68_face_landmarks.dat \
  --output data/lip_data_checkpoint.npz
```

Defaults follow the original notebook labels: `fake=0`, `real=1`.

## Data Format

Place the dataset at:

```text
data/lip_data_checkpoint.npz
```

The `.npz` file must contain:

- `lip_frames`: array with shape `(N, T, H, W, 3)`
- `labels`: array with shape `(N,)`

The current model expects RGB lip frames. Pixel values may be in `[0, 255]` or `[0, 1]`; the dataset loader normalizes values above `1.0`.

## Training

```bash
python train.py --data-path data/lip_data_checkpoint.npz --epochs 40 --batch-size 16
```

Useful options:

```bash
python train.py \
  --model-name cnn_gru \
  --max-frames 10 \
  --learning-rate 0.0002 \
  --patience 5 \
  --seed 42
```

Optional ResNet+Transformer experiment:

```bash
python train.py \
  --model-name resnet_transformer \
  --pretrained-backbone \
  --learning-rate 0.00005 \
  --weight-decay 0.001
```

Training saves:

- best checkpoint to `models/<model-name>_10_frames.pth`
- training history to `outputs/training_history.json`
- accuracy curve to `outputs/accuracy_curve.png`

## Evaluation

```bash
python evaluate.py --checkpoint models/cnn_gru_10_frames.pth
```

Evaluation prints accuracy, precision, recall, F1-score, and the confusion matrix. It also saves structured metrics to:

```text
outputs/evaluation_metrics.json
```

## Reproducibility Notes

- The original notebook is used as a source reference only; Colab upload, Kaggle download, unzip, and visualization-only cells were not kept in the library code.
- Train/validation split is controlled by `--seed`.
- Split uses stratification when more than one label is available.
- Data augmentation is applied only to the training split.
- Checkpoints store model and training configuration metadata.
- Raw videos, generated `.npz` datasets, checkpoints, outputs, and notebooks are excluded from git by default.

## Limitations

This is a compact baseline, not a production detector. Report dataset source, preprocessing steps, class balance, and external validation results before using the model for research claims.
