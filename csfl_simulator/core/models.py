from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def _replace_bn_with_gn(module: nn.Module, num_groups: int = 8) -> None:
    """Recursively replace BatchNorm{1,2}d with GroupNorm in-place.

    BN running stats get contaminated when training alternates between private
    (post-norm mean ~ 0) and public (CIFAR-normalized STL-10, mean ~ -0.18)
    distributions, costing ~10-15 pp on the eval set. GN has no running stats.
    """
    for name, child in module.named_children():
        if isinstance(child, (nn.BatchNorm2d, nn.BatchNorm1d)):
            ng = min(num_groups, child.num_features)
            while ng > 1 and child.num_features % ng != 0:
                ng -= 1
            gn = nn.GroupNorm(num_groups=ng, num_channels=child.num_features, affine=child.affine)
            if child.affine:
                gn.weight.data.copy_(child.weight.data)
                gn.bias.data.copy_(child.bias.data)
            setattr(module, name, gn)
        else:
            _replace_bn_with_gn(child, num_groups)


def _match_channels(x: torch.Tensor, expected: int) -> torch.Tensor:
    c = x.shape[1]
    if c == expected:
        return x
    if expected == 1 and c >= 3:
        # Simple luminance; fall back to mean if fewer than 3 channels
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
        return gray
    if expected == 3 and c == 1:
        return x.repeat(1, 3, 1, 1)
    # General fallback: trim or repeat to match expected channels
    if c > expected:
        return x[:, :expected]
    rep = (expected + c - 1) // c
    x_rep = x.repeat(1, rep, 1, 1)
    return x_rep[:, :expected]


class CNNMnist(nn.Module):
    def __init__(self, num_classes: int = 10, in_channels: int = 1, image_size: int = 28):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        # Determine flattened size dynamically for given input spatial size
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            h = F.max_pool2d(self.conv1(dummy), 2)
            h = F.max_pool2d(self.conv2(h), 2)
            flat_dim = int(h.numel() // h.shape[0])
        self.fc1 = nn.Linear(flat_dim, 50)
        self.fc2 = nn.Linear(50, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, self.conv1.in_channels)
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CNNMnistFedAvg(nn.Module):
    def __init__(self, num_classes: int = 10, in_channels: int = 1, image_size: int = 28):
        super().__init__()
        # Two 5x5 conv layers with padding=2 to preserve spatial dims before pooling
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        # Determine flattened size dynamically for given input spatial size
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            h = self.pool(F.relu(self.conv1(dummy)))
            h = self.pool(F.relu(self.conv2(h)))
            flat_dim = int(h.numel() // h.shape[0])
        # 512-unit FC with bias disabled to match 1,663,370 params for 28x28 MNIST
        self.fc1 = nn.Linear(flat_dim, 512, bias=False)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, self.conv1.in_channels)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

class LightCIFAR(nn.Module):
    def __init__(self, num_classes: int = 10, in_channels: int = 3, image_size: int = 32):
        super().__init__()
        # First conv block: 5x5 conv (64 filters) + 2x2 max pool
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=5)
        # Second conv block: 5x5 conv (64 filters) + 2x2 max pool
        self.conv2 = nn.Conv2d(64, 64, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        # Determine flattened size dynamically based on input size and channels
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            h = self.pool(F.relu(self.conv1(dummy)))
            h = self.pool(F.relu(self.conv2(h)))
            flat_dim = int(h.numel() // h.shape[0])
        # Two FC layers: hidden -> logits
        self.fc1 = nn.Linear(flat_dim, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, self.conv1.in_channels)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ---------------------------------------------------------------------------
# FD-specific CNN architectures (Mu et al., IEEE TCCN 2024, Table III)
# Three heterogeneous architectures for federated distillation experiments.
# All use 3x3 kernels, ReLU, MaxPool(2), Dropout before final FC.
# ---------------------------------------------------------------------------

class FDCNN1(nn.Module):
    """Large FD model (~1.2M params). Paper Table III: CNN_1.
    Conv 1-32, MaxPool, Conv 32-64, MaxPool, FC-128, Dropout, FC-C."""
    def __init__(self, num_classes: int = 10, in_channels: int = 1, image_size: int = 28):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            h = self.pool(F.relu(self.conv1(dummy)))
            h = self.pool(F.relu(self.conv2(h)))
            flat_dim = int(h.numel() // h.shape[0])
        self.fc1 = nn.Linear(flat_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, self.conv1.in_channels)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


class FDCNN2(nn.Module):
    """Medium FD model (~79K params). Paper Table III: CNN_2.
    Conv 1-12, MaxPool, Conv 12-24, MaxPool, FC-64, Dropout, FC-C."""
    def __init__(self, num_classes: int = 10, in_channels: int = 1, image_size: int = 28):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 12, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(12, 24, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            h = self.pool(F.relu(self.conv1(dummy)))
            h = self.pool(F.relu(self.conv2(h)))
            flat_dim = int(h.numel() // h.shape[0])
        self.fc1 = nn.Linear(flat_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, self.conv1.in_channels)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


class FDCNN3(nn.Module):
    """Small FD model (~25K params). Paper Table III: CNN_3.
    Conv 1-8, MaxPool, Conv 8-16, MaxPool, FC-64, Dropout, FC-C."""
    def __init__(self, num_classes: int = 10, in_channels: int = 1, image_size: int = 28):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            h = self.pool(F.relu(self.conv1(dummy)))
            h = self.pool(F.relu(self.conv2(h)))
            flat_dim = int(h.numel() // h.shape[0])
        self.fc1 = nn.Linear(flat_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, self.conv1.in_channels)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


COMPACT_FD_WIDTHS = {"compact-fd24": 24, "compact-fd32": 32, "compact-fd48": 48}


class CompactImageFD(nn.Module):
    """Small RGB backbone for width-heterogeneous federated distillation."""

    def __init__(self, num_classes: int, in_channels: int, width: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 2 * width),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * width, 3 * width, 3, padding=1, bias=False),
            nn.GroupNorm(8, 3 * width),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(2),
        )
        self.fc = nn.Linear(12 * width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x).flatten(1))


def _mixer_conv(in_channels, out_channels, kernel_size, *, stride=1, padding=0, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                  groups=groups, bias=False),
        nn.GELU(),
        nn.BatchNorm2d(out_channels),
    )


class PatchMixerBlock(nn.Module):
    def __init__(self, width, split_spatial, kernel=5):
        super().__init__()
        if split_spatial:
            self.spatial = nn.Sequential(
                _mixer_conv(width, width, (1, 5), padding=(0, 2), groups=width),
                _mixer_conv(width, width, (5, 1), padding=(2, 0), groups=width),
            )
        else:
            self.spatial = _mixer_conv(width, width, kernel, padding=kernel // 2, groups=width)
        self.channel = _mixer_conv(width, width, 1)

    def forward(self, x):
        return self.channel(x + self.spatial(x))


class PatchMixerFD(nn.Module):
    """Tiny ConvMixer or SplitMixer with patch size two and global average pooling."""

    def __init__(self, num_classes, in_channels, width, depth, *, split_spatial):
        super().__init__()
        self.features = nn.Sequential(
            _mixer_conv(in_channels, width, 2, stride=2),
            *(PatchMixerBlock(width, split_spatial) for _ in range(depth)),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


class PyramidConvMixerFD(nn.Module):
    def __init__(self, in_channels, num_classes, stem, width, depth, kernel):
        super().__init__()

        self.features = nn.Sequential(
            _mixer_conv(in_channels, stem, 2, stride=2),
            PatchMixerBlock(stem, False, kernel), PatchMixerBlock(stem, False, kernel),
            _mixer_conv(stem, stem, 2, stride=2, groups=stem),
            _mixer_conv(stem, width, 1),
            *(PatchMixerBlock(width, False, kernel) for _ in range(depth)),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


class TinyMLPMixerFD(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.stem = nn.Sequential(
            _mixer_conv(in_channels, 96, 2, stride=2),
            _mixer_conv(96, 96, 3, padding=1, groups=2),
            _mixer_conv(96, 160, 2, stride=2, groups=4),
        )
        self.token_norm = nn.LayerNorm(160)
        self.channel_norm = nn.LayerNorm(160)
        self.token_mlp = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.channel_mlp = nn.Sequential(nn.Linear(160, 320), nn.GELU(), nn.Linear(320, 160))
        self.norm = nn.LayerNorm(160)
        self.fc = nn.Linear(160, num_classes)

    def forward(self, x):
        x = self.stem(x).flatten(2).transpose(1, 2)
        # Share weights across the four passes to fit the parameter budget.
        for _ in range(4):
            x = x + self.token_mlp(self.token_norm(x).transpose(1, 2)).transpose(1, 2)
            x = x + self.channel_mlp(self.channel_norm(x))
        return self.fc(self.norm(x).mean(dim=1))


def _tiny_shufflenet_v2(num_classes, in_channels):
    from torchvision.models.shufflenetv2 import ShuffleNetV2

    # Keep the 0.5x stage widths and repeats, with a 192-channel head.
    model = ShuffleNetV2([4, 8, 4], [24, 48, 96, 192, 192], num_classes=num_classes)
    model.conv1[0] = nn.Conv2d(in_channels, 24, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


class MobileNetV2FD(nn.Module):
    """MobileNetV2 variant for FD experiments (~2.2M params for CIFAR-10).
    Uses torchvision MobileNetV2 backbone with adapted first conv and classifier."""
    def __init__(self, num_classes: int = 10, in_channels: int = 3, image_size: int = 32):
        super().__init__()
        from torchvision.models import mobilenet_v2
        base = mobilenet_v2(weights=None)
        # Adapt first conv for smaller images / different channels
        base.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        base.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(base.last_channel, num_classes),
        )
        self.model = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, 3) if x.shape[1] != 3 else x
        return self.model(x)


class ShuffleNetV2FD(nn.Module):
    """ShuffleNetV2 x0.5 variant for FD experiments (~350K params for CIFAR-10).
    Uses torchvision ShuffleNetV2 backbone with adapted first conv and classifier."""
    def __init__(self, num_classes: int = 10, in_channels: int = 3, image_size: int = 32):
        super().__init__()
        from torchvision.models import shufflenet_v2_x0_5
        base = shufflenet_v2_x0_5(weights=None)
        # Adapt first conv for smaller images
        base.conv1[0] = nn.Conv2d(in_channels, 24, kernel_size=3, stride=1, padding=1, bias=False)
        base.fc = nn.Linear(base.fc.in_features, num_classes)
        self.model = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, 3) if x.shape[1] != 3 else x
        return self.model(x)


class AudioCNN(nn.Module):
    """Compact CNN for 64x64 FSDD log-spectrograms."""

    def __init__(self, num_classes: int = 10, in_channels: int = 1, image_size: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _match_channels(x, self.features[0].in_channels)
        return self.classifier(self.features(x))
def _dataset_image_spec(dataset: str) -> tuple[int, int]:
    d = (dataset or "").lower()
    if d in ("mnist", "fashion-mnist", "fashionmnist", "kmnist", "emnist"):
        return 1, 28
    if d in ("fsdd", "free-spoken-digit", "free-spoken-digit-dataset", "audio-fsdd", "audio_fsdd"):
        return 1, 64
    if d in ("cifar10", "cifar-10", "cifar100", "cifar-100"):
        return 3, 32
    if d in ("stl-10", "stl10"):
        return 3, 32  # Resized from 96x96 to match training dataset
    # Fallback to common 3x32
    return 3, 32


def get_model(name: str, dataset: str, num_classes: int, device: str = "cpu", pretrained: bool = False):
    name_l = name.lower()
    in_ch, img_sz = _dataset_image_spec(dataset)
    if name_l in ("cnn-mnist", "cnn_mnist"):
        model = CNNMnist(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    elif name_l in ("cnn-mnist (fedavg)", "cnn_mnist_fedavg", "cnn-mnist-fedavg"):
        model = CNNMnistFedAvg(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    elif name_l in ("lightcnn", "light-cifar"):
        model = LightCIFAR(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    elif name_l in ("audiocnn", "audio-cnn", "tiny-audio-cnn", "tiny_audiocnn"):
        model = AudioCNN(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    elif name_l in ("fd-cnn1", "fd_cnn1", "fdcnn1"):
        model = FDCNN1(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    elif name_l in ("fd-cnn2", "fd_cnn2", "fdcnn2"):
        model = FDCNN2(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    elif name_l in ("fd-cnn3", "fd_cnn3", "fdcnn3"):
        model = FDCNN3(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    elif name_l in COMPACT_FD_WIDTHS:
        model = CompactImageFD(num_classes=num_classes, in_channels=in_ch, width=COMPACT_FD_WIDTHS[name_l])
    elif name_l == "convmixer-tiny-fd":
        model = PatchMixerFD(num_classes, in_ch, width=128, depth=5, split_spatial=False)
    elif name_l == "splitmixer-tiny-fd":
        model = PatchMixerFD(num_classes, in_ch, width=160, depth=6, split_spatial=True)
    elif name_l == "shufflenetv2-tiny-fd":
        model = _tiny_shufflenet_v2(num_classes, in_ch)
    elif name_l == "convmixer-p2-fd":
        model = PyramidConvMixerFD(in_ch, num_classes, 128, 184, 4, 5)
    elif name_l == "mlpmixer-tiny-fd":
        model = TinyMLPMixerFD(in_ch, num_classes)
    elif name_l == "convmixer-lite-fd":
        model = PyramidConvMixerFD(in_ch, num_classes, 96, 144, 3, 3)
    elif name_l in ("resnet18", "resnet18-fd"):
        m = resnet18(weights=None)
        # Adapt first conv for small images (CIFAR 32x32) and different channels
        m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()  # Remove maxpool for 32x32 inputs
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        model = m
    elif name_l in ("mobilenetv2-fd", "mobilenetv2_fd", "mobilenet_v2_fd"):
        model = MobileNetV2FD(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    elif name_l in ("shufflenetv2-fd", "shufflenetv2_fd", "shufflenet_v2_fd"):
        model = ShuffleNetV2FD(num_classes=num_classes, in_channels=in_ch, image_size=img_sz)
    else:
        raise ValueError(f"Unknown model: {name}")
    # Swap BN -> GN to avoid running-stat drift across mixed private/public batches.
    # CSFL_KEEP_BN=1 preserves legacy BN for paper-literal reproductions.
    import os
    if not os.environ.get("CSFL_KEEP_BN") and not isinstance(model, (PyramidConvMixerFD, TinyMLPMixerFD)):
        _replace_bn_with_gn(model, num_groups=8)
    model = model.to(device)
    return model


def maybe_load_pretrained(model: nn.Module, name: str, dataset: str):
    # Placeholder: implement loading from artifacts/checkpoints/pretrained if present
    return model
