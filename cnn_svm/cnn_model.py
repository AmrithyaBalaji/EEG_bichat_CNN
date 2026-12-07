"""
CNN feature extractors for the CNN -> {SVM, Random Forest, 1-layer NN} pipeline.

Both CNNs take a window shaped (N, 1, window_samples, n_channels) and give
128-dim features from forward_features(); forward() adds a 1-logit head that
is only used to train the CNN (BCEWithLogitsLoss).

  "cnn2d" : EEG_CNN   - 2D convs over (time, channel).
  "cnn3d" : EEG_CNN3D - each time step is placed on a 16x16 scalp grid
                        (MONTAGE), then 3D convs over (time, grid row, grid col).

OneLayerNN is the "1-layer NN" classifier trained on the CNN features.
"""

import torch
import torch.nn as nn

FEATURE_DIM = 128

# Grid position (row, col) of each electrode on a 16x16 scalp grid (cnn3d only).
MONTAGE = {
    "Fp1": (2, 6), "Fp2": (2, 8),
    "F7": (4, 3), "F8": (4, 11),
    "C3": (6, 5), "Cz": (6, 7), "C4": (6, 9),
    "T3": (7, 5), "T5": (7, 4), "T4": (7, 9), "T6": (7, 10),
    "P3": (8, 5), "Pz": (8, 7), "P4": (8, 9),
    "O1": (10, 7), "O2": (10, 8),
}


def _fc_head(in_dim):
    return nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.6),
        nn.Linear(256, FEATURE_DIM),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
    )


class ConvBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.2),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        return self.block(x)


class EEG_CNN(nn.Module):
    """2D CNN. With 256-sample windows and 16 channels: (1,256,16) -> (64,32,2) -> 128."""

    def __init__(self, window, n_channels):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock2D(1, 32),
            ConvBlock2D(32, 64),
            ConvBlock2D(64, 64),
        )
        with torch.no_grad():
            flat_dim = self.features(torch.zeros(1, 1, window, n_channels)).numel()
        self.fc = _fc_head(flat_dim)
        self.head = nn.Linear(FEATURE_DIM, 1)

    def forward_features(self, x):
        return self.fc(self.features(x).flatten(1))

    def forward(self, x):
        return self.head(self.forward_features(x))


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout3d(0.2),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.block(x)


class EEG_CNN3D(nn.Module):
    """3D CNN on a scalp grid. Channels are placed with MONTAGE, so their names must be in it."""

    def __init__(self, channel_names, grid_size=16):
        super().__init__()
        missing = [c for c in channel_names if c not in MONTAGE]
        if missing:
            raise ValueError(f"No MONTAGE position for channels: {missing}")
        scatter = torch.zeros(len(channel_names), grid_size, grid_size)
        for i, ch in enumerate(channel_names):
            r, c = MONTAGE[ch]
            scatter[i, r, c] = 1.0
        self.register_buffer("scatter", scatter)

        self.features = nn.Sequential(
            ConvBlock3D(1, 32),
            ConvBlock3D(32, 64),
            ConvBlock3D(64, 64),
        )
        self.pool = nn.AdaptiveAvgPool3d((4, 2, 2))
        self.fc = _fc_head(64 * 4 * 2 * 2)
        self.head = nn.Linear(FEATURE_DIM, 1)

    def forward_features(self, x):
        # (N, 1, T, C) -> (N, 1, T, H, W): each channel's value goes to its grid cell
        grid = torch.einsum("ntc,chw->nthw", x[:, 0], self.scatter).unsqueeze(1)
        return self.fc(self.pool(self.features(grid)).flatten(1))

    def forward(self, x):
        return self.head(self.forward_features(x))


class OneLayerNN(nn.Module):
    """Single linear layer -> 1 logit (logistic regression as a 1-layer net)."""

    def __init__(self, in_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.linear(x)


def build_cnn(arch, window, channel_names):
    if arch == "cnn2d":
        return EEG_CNN(window, len(channel_names))
    if arch == "cnn3d":
        return EEG_CNN3D(channel_names)
    raise ValueError(f"arch must be 'cnn2d' or 'cnn3d', got {arch!r}")
