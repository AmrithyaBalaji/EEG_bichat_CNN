import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data
from scipy.signal import butter, filtfilt, welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import optim
from torch.utils.tensorboard import SummaryWriter

N_CHANNELS = 16
LABEL_DIRS = ("0", "1")

CONFIG = {
    "data_dir": r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20",
    "model_dir": r"C:\abalaji\bichat\vae_runs",
    "z_dim": 32,
    "clip_len": 256,
    "fs": 256.0,
    "cutoff": 40.0,
    "filter_order": 4,
    "label_col": "label",
    "val_frac": 0.2,
    "seed": 42,
    "batch_size": 64,
    "n_epoch": 50,
    "lr": 1e-3,
    "betas": [1.0, 4.0, 16.0],
    "n_print": 50,
    "ckpt_file": None,
    "negative_slope": 0.2,
    "decoder_last_lstm": True,
    "eval_latents": True,
    "welch_nperseg": 512,
    "n_permutations": 200,
}


class Conv1dLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 dilation=1, bias=True):
        super(Conv1dLayer, self).__init__()

        total_p = kernel_size + (kernel_size - 1) * (dilation - 1) - 1
        left_p = total_p // 2
        right_p = total_p - left_p

        self.conv = nn.Sequential(nn.ConstantPad1d((left_p, right_p), 0),
                                  nn.Conv1d(in_channels=in_channels,
                                            out_channels=out_channels,
                                            kernel_size=kernel_size,
                                            stride=stride, dilation=dilation,
                                            bias=bias))

    def forward(self, x):
        return self.conv(x)


class FConv1dLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 dilation=1, bias=True):
        super(FConv1dLayer, self).__init__()

        p = (dilation * (kernel_size - 1)) // 2
        op = stride - 1

        self.fconv = nn.ConvTranspose1d(in_channels=in_channels,
                                        out_channels=out_channels,
                                        kernel_size=kernel_size,
                                        stride=stride,
                                        padding=p,
                                        output_padding=op,
                                        dilation=dilation, bias=bias)

    def forward(self, x):
        return self.fconv(x)


class LSTMLayer(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers,
                 dropout=0.0, bidirectional=False):
        super(LSTMLayer, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            dropout=dropout, bidirectional=bidirectional)

    def forward(self, x):
        outputs, _ = self.lstm(x)
        return outputs


class HeadLayer(nn.Module):
    def __init__(self, in_channels, out_channels, negative_slope=0.2):
        super(HeadLayer, self).__init__()

        if out_channels % 4 != 0:
            raise ValueError("out_channels must be divisible by 4, but got: %d" % out_channels)

        unit = out_channels // 4

        self.conv1 = nn.Sequential(Conv1dLayer(in_channels=in_channels, out_channels=unit,
                                               kernel_size=11, stride=1, bias=False),
                                   nn.BatchNorm1d(unit),
                                   nn.LeakyReLU(negative_slope))

        self.conv2 = nn.Sequential(Conv1dLayer(in_channels=in_channels, out_channels=unit,
                                               kernel_size=9, stride=1, bias=False),
                                   nn.BatchNorm1d(unit),
                                   nn.LeakyReLU(negative_slope))

        self.conv3 = nn.Sequential(Conv1dLayer(in_channels=in_channels, out_channels=unit,
                                               kernel_size=7, stride=1, bias=False),
                                   nn.BatchNorm1d(unit),
                                   nn.LeakyReLU(negative_slope))

        self.conv4 = nn.Sequential(Conv1dLayer(in_channels=in_channels, out_channels=unit,
                                               kernel_size=5, stride=1, bias=False),
                                   nn.BatchNorm1d(unit),
                                   nn.LeakyReLU(negative_slope))

        self.conv5 = nn.Sequential(Conv1dLayer(in_channels=out_channels, out_channels=out_channels,
                                               kernel_size=3, stride=2, bias=False),
                                   nn.BatchNorm1d(out_channels),
                                   nn.LeakyReLU(negative_slope))

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)
        out = torch.cat([x1, x2, x3, x4], dim=1)
        out = self.conv5(out)
        return out


class ResBlockV1(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, negative_slope=0.2):
        super(ResBlockV1, self).__init__()

        if stride == 1 and in_channels == out_channels:
            self.projection = None
        else:
            self.projection = nn.Sequential(Conv1dLayer(in_channels, out_channels, 1, stride, bias=False),
                                            nn.BatchNorm1d(out_channels))

        self.conv1 = nn.Sequential(Conv1dLayer(in_channels, out_channels, kernel_size, stride, bias=False),
                                   nn.BatchNorm1d(out_channels),
                                   nn.LeakyReLU(negative_slope))

        self.conv2 = nn.Sequential(Conv1dLayer(out_channels, out_channels, kernel_size, 1, bias=False),
                                   nn.BatchNorm1d(out_channels))

        self.act = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        if self.projection:
            res = self.projection(x)
        else:
            res = x

        out = self.conv1(x)
        out = self.conv2(out)
        out = out + res
        out = self.act(out)
        return out


def re_parameterize(mu, log_var):
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std


class Encoder(nn.Module):
    def __init__(self, in_channels, z_dim, negative_slope=0.2):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList([HeadLayer(in_channels=in_channels,
                                               out_channels=16,
                                               negative_slope=negative_slope)])

        in_features = [16, 16, 24, 32]
        out_features = [16, 24, 32, 32]
        n_blocks = [2, 2, 2, 2]

        for in_chan, out_chan, n_block in zip(in_features, out_features, n_blocks):
            self.layers.append(nn.Sequential(Conv1dLayer(in_chan, out_chan, 3, 2, bias=False),
                                             nn.BatchNorm1d(out_chan),
                                             nn.LeakyReLU(negative_slope)))
            for _ in range(n_block):
                self.layers.append(ResBlockV1(out_chan, out_chan, 3, 1, negative_slope))

        self.layers.append(nn.Sequential(nn.Flatten(1),
                                         nn.Linear(256, 32),
                                         nn.BatchNorm1d(32),
                                         nn.LeakyReLU(negative_slope)))

        self.mu = nn.Linear(32, z_dim)
        self.log_var = nn.Linear(32, z_dim)

    def forward(self, x):
        for m in self.layers:
            x = m(x)

        mu = self.mu(x)
        log_var = self.log_var(x)
        return mu, log_var


class Decoder(nn.Module):
    def __init__(self, z_dim, negative_slope=0.2, last_lstm=True):
        super(Decoder, self).__init__()
        self.fc = nn.Sequential(nn.Linear(z_dim, 256),
                                nn.BatchNorm1d(256),
                                nn.LeakyReLU(negative_slope))

        in_features = [32, 32, 24, 16, 16]
        out_features = [32, 24, 16, 16, 8]
        n_blocks = [2, 2, 2, 2, 2]

        self.layers = nn.ModuleList()

        for in_chan, out_chan, n_block in zip(in_features, out_features, n_blocks):
            self.layers.append(nn.Sequential(FConv1dLayer(in_chan, out_chan, 3, 2, bias=False),
                                             nn.BatchNorm1d(out_chan),
                                             nn.LeakyReLU(negative_slope)))
            for _ in range(n_block):
                self.layers.append(ResBlockV1(out_chan, out_chan, 3, 1, negative_slope))

        self.layers.append(nn.Sequential(Conv1dLayer(out_features[-1], out_features[-1], 3, 1, bias=False),
                                         nn.BatchNorm1d(out_features[-1]),
                                         nn.LeakyReLU(negative_slope)))
        if last_lstm:
            self.tail = LSTMLayer(out_features[-1], 1, 2)
        else:
            self.tail = nn.Sequential(Conv1dLayer(out_features[-1], out_features[-1] // 2, 5, 1, bias=True),
                                      nn.BatchNorm1d(out_features[-1] // 2),
                                      nn.LeakyReLU(negative_slope),
                                      Conv1dLayer(out_features[-1] // 2, 1, 3, 1, bias=True))

        self.last_lstm = last_lstm

    def forward(self, x):
        x = self.fc(x)

        n_batch, nf = x.shape
        x = x.view(n_batch, 32, 8)

        for m in self.layers:
            x = m(x)

        if self.last_lstm:
            x = torch.permute(x, (2, 0, 1))
            x = self.tail(x)
            x = torch.permute(x, (1, 2, 0))
        else:
            x = self.tail(x)
        return x


class VAEEG(nn.Module):
    def __init__(self, in_channels, z_dim, negative_slope=0.2, decoder_last_lstm=True):
        super(VAEEG, self).__init__()
        self.encoder = Encoder(in_channels=in_channels, z_dim=z_dim, negative_slope=negative_slope)
        self.decoder = Decoder(z_dim=z_dim, negative_slope=negative_slope, last_lstm=decoder_last_lstm)

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = re_parameterize(mu, log_var)
        xbar = self.decoder(z)

        return mu, log_var, xbar


def recon_loss(x, x_bar):
    return torch.nn.functional.mse_loss(x, x_bar, reduction="mean")


def kl_loss(mu, log_var):
    return torch.mean(-0.5 * (1 + log_var - torch.exp(log_var) - mu ** 2))


def init_model(net, ckpt_file=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aux = {}
    if ckpt_file:
        state = torch.load(ckpt_file, map_location=device)
        net.load_state_dict(state["model"])
        aux = state.get("aux", {})
    return net.to(device), aux, device


def save_model(model, out_file, auxiliary):
    torch.save({"model": model.state_dict(), "aux": auxiliary}, out_file)


def batch_imgs(x, xbar, length, rows, cols, fig_size=(8, 5)):
    fig, axes = plt.subplots(rows, cols, figsize=fig_size, squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < len(x):
            ax.plot(x[i, :length], lw=0.8, label="input")
            ax.plot(xbar[i, :length], lw=0.8, label="recon")
        ax.axis("off")
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def list_chunks(data_dir):
    records = []
    for label_dir in LABEL_DIRS:
        folder = os.path.join(data_dir, label_dir)
        for name in sorted(os.listdir(folder)):
            if name.endswith(".csv"):
                patient = name.split("_chunk_")[0]
                records.append((os.path.join(folder, name), patient))
    return records


def chunk_to_clips(path, args):
    df = pd.read_csv(path)
    if args.label_col in df.columns:
        df = df.drop(columns=[args.label_col])
    signal = df.select_dtypes(include="number").to_numpy(dtype=np.float64).T
    assert signal.shape[0] == N_CHANNELS, f"{path}: found {signal.shape[0]} channels"

    b, a = butter(args.filter_order, args.cutoff / (args.fs / 2), btype="low")
    signal = filtfilt(b, a, signal, axis=1)
    signal = (signal - signal.mean(axis=1, keepdims=True)) / (signal.std(axis=1, keepdims=True) + 1e-8)

    n_clips = signal.shape[1] // args.clip_len
    signal = signal[:, : n_clips * args.clip_len]
    clips = signal.reshape(N_CHANNELS, n_clips, args.clip_len).transpose(1, 0, 2)
    return clips.astype(np.float32)


def build_dataset(records, args):
    clips, groups = [], []
    for path, patient in records:
        chunk = chunk_to_clips(path, args)
        clips.append(chunk)
        groups.extend([patient] * len(chunk))
    return np.concatenate(clips), np.array(groups)


class ClipArray(torch.utils.data.Dataset):
    def __init__(self, clips):
        self.clips = torch.from_numpy(clips)

    def __len__(self):
        return self.clips.shape[0]

    def __getitem__(self, idx):
        return self.clips[idx]


def patient_split(groups, val_frac, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(groups)), groups=groups))
    assert set(groups[train_idx]).isdisjoint(groups[val_idx]), "patient overlap between splits"
    return train_idx, val_idx


def pearson_index(x, y, dim=-1):
    mx, my = x.mean(dim), y.mean(dim)
    mxx, myy, mxy = (x * x).mean(dim), (y * y).mean(dim), (x * y).mean(dim)
    return (mxy - mx * my) / torch.sqrt((mxx - mx ** 2) * (myy - my ** 2))


def append_csv(path, header, row):
    is_new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(header)
        writer.writerow(row)


def evaluate(model, loader, device, beta):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x in loader:
            x = x.to(device)
            mu, log_var, xbar = model(x)
            loss = beta * kl_loss(mu, log_var) + recon_loss(x, xbar)
            total += loss.item() * x.shape[0]
            count += x.shape[0]
    return total / count


def train(model, aux, device, train_loader, val_loader, model_dir, args):
    summary_dir = os.path.join(model_dir, "save")
    os.makedirs(summary_dir, exist_ok=True)
    loss_file = os.path.join(model_dir, "train_loss.csv")
    val_file = os.path.join(model_dir, "val_loss.csv")
    writer = SummaryWriter(summary_dir)

    optimizer = optim.RMSprop(model.parameters(), lr=args.lr)
    current_epoch = aux.get("current_epoch", 0)
    current_step = aux.get("current_step", 0)
    best_val = float("inf")
    header = ["epoch", "step", "sec_per_cycle", "loss", "kld_loss", "rec_loss", "mae", "pearsonr"]
    start_time = time.time()

    for _ in range(args.n_epoch):
        current_epoch += 1
        model.train()
        for x in train_loader:
            current_step += 1
            x = x.to(device)
            mu, log_var, xbar = model(x)
            kld = kl_loss(mu, log_var)
            rec = recon_loss(x, xbar)
            loss = args.beta * kld + rec

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if current_step % args.n_print == 0:
                with torch.no_grad():
                    mae = (x - xbar).abs().mean().item()
                    pr = pearson_index(x, xbar).mean().item()
                cycle_time = (time.time() - start_time) / args.n_print
                start_time = time.time()

                values = [current_epoch, current_step, round(cycle_time, 3), loss.item(),
                          kld.item(), rec.item(), mae, pr]
                for name, value in zip(header[3:], values[3:]):
                    writer.add_scalar(name, value, current_step)

                img = batch_imgs(x[:, 0, :].detach().cpu().numpy(),
                                 xbar[:, 0, :].detach().cpu().numpy(),
                                 args.clip_len, 4, 2, fig_size=(8, 5))
                writer.add_image("signal", img, current_step, dataformats="HWC")

                print(f"[Epoch {current_epoch}, Step {current_step}] ({cycle_time:.3f} s / cycle)\n"
                      f"  loss: {values[3]:.3f}; kld_loss: {values[4]:.3f}; rec: {values[5]:.3f};\n"
                      f"  mae: {mae:.3f}; pr: {pr:.3f}.")
                append_csv(loss_file, header, values)

        val_loss = evaluate(model, val_loader, device, args.beta)
        writer.add_scalar("val_loss", val_loss, current_epoch)
        append_csv(val_file, ["epoch", "val_loss"], [current_epoch, val_loss])
        print(f"[Epoch {current_epoch}] val_loss: {val_loss:.4f}")

        ckpt_aux = dict(current_step=current_step, current_epoch=current_epoch)
        save_model(model, out_file=os.path.join(model_dir, "ckpt_epoch_%d.ckpt" % current_epoch),
                   auxiliary=ckpt_aux)
        if val_loss < best_val:
            best_val = val_loss
            save_model(model, out_file=os.path.join(model_dir, "best.ckpt"), auxiliary=ckpt_aux)

    writer.close()


def patient_labels(records):
    labels = {}
    for path, patient in records:
        label = int(os.path.basename(os.path.dirname(path)))
        assert labels.setdefault(patient, label) == label, f"{patient}: chunks in both label folders"
    return labels


@torch.no_grad()
def extract_latents(model, clips, device, batch_size):
    model.eval()
    loader = torch.utils.data.DataLoader(ClipArray(clips), batch_size=batch_size, shuffle=False)
    mus = [model.encoder(x.to(device))[0].cpu().numpy() for x in loader]
    return np.concatenate(mus)


def patient_features(latents, groups):
    patients = np.unique(groups)
    feats = np.stack([latents[groups == p].mean(axis=0) for p in patients])
    return patients, feats


BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}


def chunk_band_power(path, args):
    df = pd.read_csv(path)
    if args.label_col in df.columns:
        df = df.drop(columns=[args.label_col])
    signal = df.select_dtypes(include="number").to_numpy(dtype=np.float64).T
    b, a = butter(args.filter_order, args.cutoff / (args.fs / 2), btype="low")
    signal = filtfilt(b, a, signal, axis=1)
    freqs, psd = welch(signal, fs=args.fs, nperseg=args.welch_nperseg, axis=1)
    bands = [np.log10(psd[:, (freqs >= lo) & (freqs < hi)].mean(axis=1) + 1e-12)
             for lo, hi in BANDS.values()]
    return np.concatenate(bands)


def welch_patient_features(records, args):
    per_patient = {}
    for path, patient in records:
        per_patient.setdefault(patient, []).append(chunk_band_power(path, args))
    patients = np.array(sorted(per_patient))
    feats = np.stack([np.mean(per_patient[p], axis=0) for p in patients])
    return patients, feats


def leave_one_patient_out(feats, y):
    prob = np.zeros(len(y))
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
        clf.fit(feats[train], y[train])
        prob[i] = clf.predict_proba(feats[i:i + 1])[0, 1]
    return prob


def permutation_null(feats, y, n_perm, seed):
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        y_perm = rng.permutation(y)
        null[k] = roc_auc_score(y_perm, leave_one_patient_out(feats, y_perm))
    return null


def report(name, feats, y, args):
    prob = leave_one_patient_out(feats, y)
    pred = (prob > 0.5).astype(int)
    auc = roc_auc_score(y, prob)
    print(f"\n{name}: patient-level accuracy {(y == pred).mean():.4f}, ROC-AUC {auc:.4f}")
    print(classification_report(y, pred, target_names=["0", "1"], zero_division=0))
    print(confusion_matrix(y, pred))
    null = permutation_null(feats, y, args.n_permutations, args.seed)
    p = (np.sum(null >= auc) + 1) / (len(null) + 1)
    print(f"permutation null AUC: mean {null.mean():.3f}, 95th percentile {np.percentile(null, 95):.3f}, "
          f"p = {p:.4f}")
    return auc


def evaluate_latents(model, clips, groups, records, device, args, model_dir):
    latents = extract_latents(model, clips, device, args.batch_size)
    patients, feats = patient_features(latents, groups)
    labels = patient_labels(records)
    y = np.array([labels[p] for p in patients])
    np.savez(os.path.join(model_dir, "patient_latents.npz"), patients=patients, feats=feats, y=y)
    return report(f"VAE latents (beta {args.beta:g})", feats, y, args)


def main():
    args = argparse.Namespace(**CONFIG)

    records = list_chunks(args.data_dir)
    labels = patient_labels(records)

    w_patients, w_feats = welch_patient_features(records, args)
    w_y = np.array([labels[p] for p in w_patients])
    welch_auc = report("Welch band power", w_feats, w_y, args)

    clips, groups = build_dataset(records, args)
    train_idx, val_idx = patient_split(groups, args.val_frac, args.seed)
    print(f"patients: {len(set(groups))}, clips: {len(clips)}, "
          f"train clips: {len(train_idx)}, val clips: {len(val_idx)}")

    dataset = ClipArray(clips)
    train_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, train_idx),
                                               batch_size=args.batch_size, shuffle=True,
                                               drop_last=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, val_idx),
                                             batch_size=args.batch_size, shuffle=False,
                                             num_workers=0)

    summary = {}
    for beta in args.betas:
        args.beta = beta
        model_dir = os.path.join(args.model_dir, f"eeg_vae_z{args.z_dim}_beta{beta:g}")
        os.makedirs(model_dir, exist_ok=True)
        torch.manual_seed(args.seed)

        net = VAEEG(in_channels=N_CHANNELS, z_dim=args.z_dim,
                    negative_slope=args.negative_slope, decoder_last_lstm=args.decoder_last_lstm)
        model, aux, device = init_model(net, ckpt_file=args.ckpt_file)
        train(model, aux, device, train_loader, val_loader, model_dir, args)

        if args.eval_latents:
            best_net = VAEEG(in_channels=N_CHANNELS, z_dim=args.z_dim,
                             negative_slope=args.negative_slope, decoder_last_lstm=args.decoder_last_lstm)
            best_model, _, device = init_model(best_net, ckpt_file=os.path.join(model_dir, "best.ckpt"))
            summary[beta] = evaluate_latents(best_model, clips, groups, records, device, args, model_dir)

    print("\nSummary (patient-level ROC-AUC, leave-one-patient-out)")
    print(f"  Welch band power: {welch_auc:.4f}")
    for beta, auc in summary.items():
        print(f"  VAE latents, beta {beta:g}: {auc:.4f}")


if __name__ == "__main__":
    main()