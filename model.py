import torch
import torch.nn as nn


class LipDeepfakeDetector(nn.Module):
    """CNN-GRU classifier for lip-region frame sequences."""

    def __init__(
        self,
        max_frames=10,
        hidden_size=256,
        gru_layers=2,
        dropout=0.3,
        classifier_dropout=0.5,
        num_classes=2,
    ):
        super().__init__()
        self.max_frames = max_frames
        self.hidden_size = hidden_size
        self.gru_layers = gru_layers
        self.dropout_rate = dropout
        self.classifier_dropout = classifier_dropout
        self.num_classes = num_classes

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.gru = nn.GRU(
            input_size=512 * 4 * 4,
            hidden_size=hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, lip_frames):
        if lip_frames.ndim != 5:
            raise ValueError("lip_frames must have shape (batch, frames, channels, height, width).")

        batch_size, sequence_length, channels, height, width = lip_frames.shape
        if channels != 3:
            raise ValueError("lip_frames must have 3 channels.")

        cnn_in = lip_frames.reshape(batch_size * sequence_length, channels, height, width)
        cnn_out = self.cnn(cnn_in)
        cnn_out = cnn_out.flatten(start_dim=1).view(batch_size, sequence_length, -1)

        gru_out, _ = self.gru(cnn_out)
        gru_out = gru_out[:, -1, :]
        gru_out = self.dropout(gru_out)
        return self.fc(gru_out)


class ResNetTransformerDeepfakeDetector(nn.Module):
    """ResNet frame encoder with a lightweight temporal Transformer head.

    This mirrors the stronger experiment from the original notebook while keeping
    torchvision optional for users who only need the CNN-GRU baseline.
    """

    def __init__(
        self,
        max_frames=10,
        num_classes=2,
        pretrained_backbone=False,
        train_backbone_layer4=True,
        transformer_layers=1,
        transformer_heads=8,
        dropout=0.4,
        classifier_dropout=0.6,
    ):
        super().__init__()
        try:
            import torchvision.models as models
        except ImportError as exc:
            raise ImportError(
                "ResNetTransformerDeepfakeDetector requires torchvision. "
                "Install it with `pip install torchvision`."
            ) from exc

        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        self.backbone = models.resnet50(weights=weights)
        self.backbone.fc = nn.Identity()

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        if train_backbone_layer4:
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True

        self.max_frames = max_frames
        self.num_classes = num_classes
        self.pretrained_backbone = pretrained_backbone
        self.train_backbone_layer4 = train_backbone_layer4
        self.transformer_layers = transformer_layers
        self.transformer_heads = transformer_heads
        self.dropout_rate = dropout
        self.classifier_dropout = classifier_dropout

        feature_dim = 2048
        self.pos_embedding = nn.Parameter(torch.randn(1, max_frames, feature_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=transformer_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.dropout = nn.Dropout(classifier_dropout)
        self.fc = nn.Linear(feature_dim, num_classes)
        self.register_buffer(
            "input_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "input_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1),
            persistent=False,
        )

    def forward(self, lip_frames):
        if lip_frames.ndim != 5:
            raise ValueError("lip_frames must have shape (batch, frames, channels, height, width).")

        batch_size, sequence_length, channels, height, width = lip_frames.shape
        if channels != 3:
            raise ValueError("lip_frames must have 3 channels.")
        if sequence_length > self.max_frames:
            raise ValueError(
                f"sequence_length={sequence_length} exceeds model max_frames={self.max_frames}."
            )

        if self.pretrained_backbone:
            lip_frames = (lip_frames - self.input_mean) / self.input_std

        frames_flat = lip_frames.reshape(batch_size * sequence_length, channels, height, width)
        features = self.backbone(frames_flat)
        features = features.view(batch_size, sequence_length, -1)
        features = features + self.pos_embedding[:, :sequence_length, :]

        encoded = self.transformer(features)
        encoded = encoded[:, -1, :]
        encoded = self.dropout(encoded)
        return self.fc(encoded)


def build_model(model_name="cnn_gru", **kwargs):
    if model_name == "cnn_gru":
        allowed = {
            "max_frames",
            "hidden_size",
            "gru_layers",
            "dropout",
            "classifier_dropout",
            "num_classes",
        }
        return LipDeepfakeDetector(**{key: value for key, value in kwargs.items() if key in allowed})

    if model_name == "resnet_transformer":
        allowed = {
            "max_frames",
            "num_classes",
            "pretrained_backbone",
            "train_backbone_layer4",
            "transformer_layers",
            "transformer_heads",
            "dropout",
            "classifier_dropout",
        }
        return ResNetTransformerDeepfakeDetector(
            **{key: value for key, value in kwargs.items() if key in allowed}
        )

    raise ValueError(f"Unsupported model_name: {model_name}")
