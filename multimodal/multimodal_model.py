"""
Multimodal EEGNet: EEGNet feature extractor + clinical MLP, fused by a small classifier.

    EEG (N, 1, Chans, Samples) --> EEGNet blocks 1-2 --> flatten ----\
                                                                      concat --> FC(32) --> FC(nb_classes)
    clinical (N, n_features) ----> FC(32) --> FC(16) ----------------/

Call model.apply_constraints() after every optimizer.step() to apply the
max-norm constraints (depthwise conv <= 1.0, final dense <= norm_rate).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxNormConstraint:
    """Rescales a layer's weights so their L2 norm is at most max_val (Keras max_norm)."""

    def __init__(self, max_val, dim=0):
        self.max_val = max_val
        self.dim = dim

    def __call__(self, module):
        with torch.no_grad():
            w = module.weight
            norm = w.norm(2, dim=self.dim, keepdim=True).clamp(min=1e-8)
            desired = torch.clamp(norm, max=self.max_val)
            w *= desired / norm


class DepthwiseConv2d(nn.Module):
    """Depthwise conv: each input channel gets `depth_multiplier` filters."""

    def __init__(self, in_channels, depth_multiplier, kernel_size, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * depth_multiplier,
                              kernel_size=kernel_size, groups=in_channels, bias=bias)

    def forward(self, x):
        return self.conv(x)


class SeparableConv2d(nn.Module):
    """Depthwise conv followed by a 1x1 pointwise conv (Keras SeparableConv2D)."""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                   padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class EEGNetFeatureExtractor(nn.Module):
    """EEGNet without its classifier: returns the flattened block-2 features."""

    def __init__(self, Chans=16, Samples=15360, dropoutRate=0.5, kernLength=64,
                 F1=8, D=2, F2=16, dropoutType="Dropout"):
        super().__init__()

        if dropoutType == "SpatialDropout2D":
            dropout_cls = nn.Dropout2d
        elif dropoutType == "Dropout":
            dropout_cls = nn.Dropout
        else:
            raise ValueError("dropoutType must be 'SpatialDropout2D' or 'Dropout'")

        # Block 1: temporal conv -> depthwise spatial conv
        self.conv1 = nn.Conv2d(1, F1, kernel_size=(1, kernLength),
                               padding=(0, kernLength // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)

        self.depthwise = DepthwiseConv2d(F1, D, kernel_size=(Chans, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = dropout_cls(dropoutRate)

        # Block 2: separable conv
        self.separable = SeparableConv2d(F1 * D, F2, kernel_size=(1, 16),
                                         padding=(0, 8), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = dropout_cls(dropoutRate)

        self._depthwise_constraint = MaxNormConstraint(1.0, dim=(1, 2, 3))

        with torch.no_grad():
            self.out_dim = self.forward(torch.zeros(1, 1, Chans, Samples)).shape[1]

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.separable(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return x.flatten(1)

    def apply_constraints(self):
        self._depthwise_constraint(self.depthwise.conv)


class ClinicalMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=32, out_dim=16, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class MultiModalEEGNet(nn.Module):
    def __init__(self, nb_classes, n_clinical_features, Chans=16, Samples=15360,
                 kernLength=128, F1=8, D=2, F2=16, dropoutRate=0.5,
                 dropoutType="Dropout", clinical_hidden=32, clinical_out=16,
                 fusion_hidden=32, norm_rate=0.25):
        super().__init__()
        self.eeg_branch = EEGNetFeatureExtractor(
            Chans=Chans, Samples=Samples, dropoutRate=dropoutRate,
            kernLength=kernLength, F1=F1, D=D, F2=F2, dropoutType=dropoutType,
        )
        self.clinical_branch = ClinicalMLP(n_clinical_features, clinical_hidden, clinical_out)

        self.classifier = nn.Sequential(
            nn.Linear(self.eeg_branch.out_dim + clinical_out, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropoutRate),
            nn.Linear(fusion_hidden, nb_classes),
        )
        self._dense_constraint = MaxNormConstraint(norm_rate, dim=1)

    def forward(self, x_eeg, x_clin):
        fused = torch.cat([self.eeg_branch(x_eeg), self.clinical_branch(x_clin)], dim=1)
        return self.classifier(fused)

    def apply_constraints(self):
        self.eeg_branch.apply_constraints()
        self._dense_constraint(self.classifier[-1])


def build_multimodal(nb_classes, n_clinical_features, chans, samples, fs):
    """EEGNet-8,2 branch (kernel = half a second) + clinical MLP, as used in this project."""
    return MultiModalEEGNet(nb_classes=nb_classes, n_clinical_features=n_clinical_features,
                            Chans=chans, Samples=samples, kernLength=fs // 2,
                            F1=8, D=2, F2=16, dropoutRate=0.5, dropoutType="Dropout")
