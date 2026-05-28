import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class LipFrameDataset(Dataset):
    """Dataset for pre-extracted lip-frame sequences.

    Expected lip frame shape is (num_samples, num_frames, height, width, 3).
    Samples are returned as float tensors in (num_frames, 3, height, width).
    """

    def __init__(
        self,
        lip_frames,
        labels,
        max_frames=None,
        image_size=64,
        augment=False,
        normalize=True,
    ):
        if len(lip_frames) != len(labels):
            raise ValueError("lip_frames and labels must have the same length.")
        if getattr(lip_frames, "ndim", None) != 5:
            raise ValueError("lip_frames must have shape (N, T, H, W, C).")
        if lip_frames.shape[1] == 0:
            raise ValueError("lip_frames must contain at least one frame per sample.")
        if lip_frames.shape[-1] != 3:
            raise ValueError("lip_frames must use RGB channels in the last dimension.")
        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be positive.")
        if image_size <= 0:
            raise ValueError("image_size must be positive.")

        self.lip_frames = lip_frames
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.max_frames = max_frames
        self.image_size = image_size
        self.augment = augment
        self.normalize = normalize

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        lip_tensor = torch.as_tensor(self.lip_frames[idx], dtype=torch.float32)

        if self.normalize and lip_tensor.max() > 1.0:
            lip_tensor = lip_tensor / 255.0

        lip_tensor = lip_tensor.permute(0, 3, 1, 2).contiguous()
        lip_tensor = self._resize_if_needed(lip_tensor)
        lip_tensor = self._fit_sequence_length(lip_tensor)

        if self.augment:
            lip_tensor = self._augment(lip_tensor)

        return lip_tensor, self.labels[idx]

    def _resize_if_needed(self, lip_tensor):
        if lip_tensor.shape[-2:] == (self.image_size, self.image_size):
            return lip_tensor
        return F.interpolate(
            lip_tensor,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

    def _fit_sequence_length(self, lip_tensor):
        if self.max_frames is None:
            return lip_tensor

        num_frames = lip_tensor.shape[0]
        if num_frames == self.max_frames:
            return lip_tensor
        if num_frames > self.max_frames:
            return lip_tensor[: self.max_frames]

        pad_shape = (self.max_frames - num_frames, *lip_tensor.shape[1:])
        padding = lip_tensor.new_zeros(pad_shape)
        return torch.cat([lip_tensor, padding], dim=0)

    def _augment(self, lip_tensor):
        if torch.rand(()) < 0.5:
            lip_tensor = torch.flip(lip_tensor, dims=[3])

        if torch.rand(()) < 0.35:
            lip_tensor = self._random_crop_resize(lip_tensor)

        if torch.rand(()) < 0.35:
            brightness = torch.empty((), dtype=lip_tensor.dtype).uniform_(0.85, 1.15)
            lip_tensor = torch.clamp(lip_tensor * brightness, 0.0, 1.0)

        if torch.rand(()) < 0.25:
            contrast = torch.empty((), dtype=lip_tensor.dtype).uniform_(0.85, 1.15)
            mean = lip_tensor.mean(dim=(2, 3), keepdim=True)
            lip_tensor = torch.clamp((lip_tensor - mean) * contrast + mean, 0.0, 1.0)

        if torch.rand(()) < 0.20:
            noise = torch.randn_like(lip_tensor) * 0.02
            lip_tensor = torch.clamp(lip_tensor + noise, 0.0, 1.0)

        return lip_tensor

    def _random_crop_resize(self, lip_tensor):
        _, _, height, width = lip_tensor.shape
        crop_size = int(min(height, width) * 0.88)
        if crop_size <= 0:
            return lip_tensor

        max_top = height - crop_size
        max_left = width - crop_size
        top = torch.randint(0, max_top + 1, ()).item() if max_top > 0 else 0
        left = torch.randint(0, max_left + 1, ()).item() if max_left > 0 else 0

        cropped = lip_tensor[:, :, top : top + crop_size, left : left + crop_size]
        return F.interpolate(
            cropped,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
