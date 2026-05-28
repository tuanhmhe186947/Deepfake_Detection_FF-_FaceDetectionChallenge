import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from dataset import LipFrameDataset
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained deepfake lip detector.")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pth checkpoint.")
    parser.add_argument("--data-path", default="data/lip_data_checkpoint.npz")
    parser.add_argument("--reports-dir", default="outputs")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def resolve_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(device_name)


def load_checkpoint(checkpoint_path, device):
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def load_npz_dataset(data_path):
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    data = np.load(data_path)
    if "lip_frames" not in data or "labels" not in data:
        raise KeyError("NPZ file must contain 'lip_frames' and 'labels' arrays.")

    lip_frames = data["lip_frames"]
    labels = data["labels"].astype(np.int64)
    if len(labels) == 0:
        raise ValueError("Dataset is empty.")
    return lip_frames, labels


def get_stratify_labels(labels):
    unique_labels, counts = np.unique(labels, return_counts=True)
    if len(unique_labels) > 1 and counts.min() >= 2:
        return labels
    return None


def build_test_loader(args, device, max_frames):
    lip_frames, labels = load_npz_dataset(args.data_path)
    stratify = get_stratify_labels(labels)

    _, test_frames, _, test_labels = train_test_split(
        lip_frames,
        labels,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=stratify,
    )

    test_dataset = LipFrameDataset(
        test_frames,
        test_labels,
        max_frames=max_frames,
        image_size=args.image_size,
        augment=False,
    )
    return DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def build_model_from_checkpoint(checkpoint):
    config = {}
    if isinstance(checkpoint, dict):
        config = checkpoint.get("model_config", {})
    config = {"model_name": "cnn_gru", "max_frames": 10, "num_classes": 2, **config}
    return build_model(**config)


def evaluate(model, loader, device):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for lip_frames, labels in loader:
            lip_frames = lip_frames.to(device, non_blocking=True)
            logits = model(lip_frames)
            batch_predictions = torch.argmax(logits, dim=1).cpu().numpy()

            predictions.extend(batch_predictions.tolist())
            targets.extend(labels.numpy().tolist())

    return np.asarray(targets), np.asarray(predictions)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    checkpoint_config = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
    max_frames = args.max_frames or int(checkpoint_config.get("max_frames", 10))

    model = build_model_from_checkpoint(checkpoint).to(device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)

    test_loader = build_test_loader(args, device, max_frames)
    targets, predictions = evaluate(model, test_loader, device)

    labels = sorted(np.unique(np.concatenate([targets, predictions])).tolist())
    report_dict = classification_report(
        targets,
        predictions,
        labels=labels,
        zero_division=0,
        output_dict=True,
    )
    report_text = classification_report(
        targets,
        predictions,
        labels=labels,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=labels)

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "evaluation_metrics.json"
    metrics = {
        "checkpoint": str(args.checkpoint),
        "accuracy": report_dict["accuracy"],
        "labels": labels,
        "classification_report": report_dict,
        "confusion_matrix": matrix.tolist(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Accuracy: {report_dict['accuracy']:.4f}")
    print(report_text)
    print("Confusion matrix:")
    print(matrix)
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
