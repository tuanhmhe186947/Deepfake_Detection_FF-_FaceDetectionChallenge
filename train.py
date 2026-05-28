import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from dataset import LipFrameDataset
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train a deepfake lip detector.")
    parser.add_argument("--data-path", default="data/lip_data_checkpoint.npz")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--reports-dir", default="outputs")
    parser.add_argument("--checkpoint-name", default=None)
    parser.add_argument("--model-name", choices=["cnn_gru", "resnet_transformer"], default="cnn_gru")
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--gru-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--classifier-dropout", type=float, default=None)
    parser.add_argument("--pretrained-backbone", action="store_true")
    parser.add_argument("--freeze-backbone-layer4", action="store_true")
    parser.add_argument("--transformer-layers", type=int, default=1)
    parser.add_argument("--transformer-heads", type=int, default=8)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-augment", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(device_name)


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
    if labels.min() < 0:
        raise ValueError("Labels must be non-negative integers for CrossEntropyLoss.")
    return lip_frames, labels


def get_stratify_labels(labels):
    unique_labels, counts = np.unique(labels, return_counts=True)
    if len(unique_labels) > 1 and counts.min() >= 2:
        return labels
    return None


def build_loaders(args, device):
    lip_frames, labels = load_npz_dataset(args.data_path)
    stratify = get_stratify_labels(labels)

    train_frames, val_frames, train_labels, val_labels = train_test_split(
        lip_frames,
        labels,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=stratify,
    )

    train_dataset = LipFrameDataset(
        train_frames,
        train_labels,
        max_frames=args.max_frames,
        image_size=args.image_size,
        augment=not args.no_augment,
    )
    val_dataset = LipFrameDataset(
        val_frames,
        val_labels,
        max_frames=args.max_frames,
        image_size=args.image_size,
        augment=False,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, int(labels.max()) + 1


def build_model_config(args, num_classes):
    if args.model_name == "cnn_gru":
        return {
            "model_name": args.model_name,
            "max_frames": args.max_frames,
            "hidden_size": args.hidden_size,
            "gru_layers": args.gru_layers,
            "dropout": 0.3 if args.dropout is None else args.dropout,
            "classifier_dropout": 0.5
            if args.classifier_dropout is None
            else args.classifier_dropout,
            "num_classes": num_classes,
        }

    return {
        "model_name": args.model_name,
        "max_frames": args.max_frames,
        "num_classes": num_classes,
        "pretrained_backbone": args.pretrained_backbone,
        "train_backbone_layer4": not args.freeze_backbone_layer4,
        "transformer_layers": args.transformer_layers,
        "transformer_heads": args.transformer_heads,
        "dropout": 0.4 if args.dropout is None else args.dropout,
        "classifier_dropout": 0.6 if args.classifier_dropout is None else args.classifier_dropout,
    }


def accuracy_from_logits(logits, labels):
    predictions = torch.argmax(logits, dim=1)
    return (predictions == labels).sum().item(), labels.size(0)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for lip_frames, labels in loader:
        lip_frames = lip_frames.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(lip_frames)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct, samples = accuracy_from_logits(logits, labels)
        total_correct += correct
        total_samples += samples

    return total_loss / total_samples, total_correct / total_samples


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for lip_frames, labels in loader:
            lip_frames = lip_frames.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(lip_frames)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            correct, samples = accuracy_from_logits(logits, labels)
            total_correct += correct
            total_samples += samples

    return total_loss / total_samples, total_correct / total_samples


def save_accuracy_plot(history, output_path):
    epochs = range(1, len(history["train_accuracy"]) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_accuracy"], label="Train accuracy", marker="o")
    plt.plot(epochs, history["val_accuracy"], label="Validation accuracy", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN-GRU Deepfake Lip Detection Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    reports_dir = Path(args.reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_name = args.checkpoint_name or f"{args.model_name}_{args.max_frames}_frames.pth"
    checkpoint_path = output_dir / checkpoint_name

    train_loader, val_loader, num_classes = build_loaders(args, device)
    model_config = build_model_config(args, num_classes)
    model = build_model(**model_config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(1, args.patience // 2),
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    best_accuracy = -1.0
    best_epoch = 0
    early_stop_counter = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"| train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"| val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            early_stop_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_accuracy,
                    "val_loss": val_loss,
                    "model_config": model_config,
                    "training_config": vars(args),
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint: {checkpoint_path}")
        else:
            early_stop_counter += 1
            if early_stop_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    history_path = reports_dir / "training_history.json"
    plot_path = reports_dir / "accuracy_curve.png"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_accuracy_plot(history, plot_path)

    print(
        f"Training completed. Best validation accuracy={best_accuracy:.4f} "
        f"at epoch {best_epoch}."
    )
    print(f"History: {history_path}")
    print(f"Accuracy plot: {plot_path}")


if __name__ == "__main__":
    main()
