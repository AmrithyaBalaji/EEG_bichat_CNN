import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from scipy.signal import butter, filtfilt, welch
from scipy.stats import kurtosis
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)

ROOT = sys.argv[1]
MODEL = "Qwen/Qwen2.5-0.5B"
OUT = "lora_out"
FS = 256
CHUNK = 15360
EPOCH = 20 * FS
CHANNELS = ["Fp1", "C3", "P3", "O1", "F7", "T3", "T5", "Cz", "Pz", "Fp2", "C4", "P4", "O2", "F8", "T4", "T6"]
LABEL_NAMES = {0: "survived", 1: "died"}
POS = " died"
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13)}
B, A = butter(4, 40, btype="low", fs=FS)


def band_power(f, psd, lo, hi):
    return psd[(f >= lo) & (f < hi)].mean(axis=0)


def epoch_features(seg):
    f, psd = welch(seg, FS, nperseg=2 * FS, axis=0)
    bp = {k: band_power(f, psd, lo, hi) for k, (lo, hi) in BANDS.items()}
    eps = 1e-12
    return {
        "p90": np.percentile(np.abs(seg), 90, axis=0),
        "std": seg.std(axis=0),
        "kurt": kurtosis(seg, axis=0),
        "ad": bp["alpha"] / (bp["delta"] + eps),
        "ta": bp["theta"] / (bp["alpha"] + eps),
        "dt": bp["delta"] / (bp["theta"] + eps),
    }


def verbalize(feat):
    parts = []
    for i, ch in enumerate(CHANNELS):
        parts.append(
            f"at channel {ch}: the 90th percentile of voltage amplitudes = {feat['p90'][i]:.2f} microvolts, "
            f"standard deviation = {feat['std'][i]:.2f}, kurtosis = {feat['kurt'][i]:.2f}, "
            f"alpha:delta power ratio = {feat['ad'][i]:.2f}, theta:alpha power ratio = {feat['ta'][i]:.2f}, "
            f"delta:theta power ratio = {feat['dt'][i]:.2f};"
        )
    return "Quantitative EEG: In a 20 second period, " + " ".join(parts)


def build_rows(root):
    rows = []
    skipped = 0
    for label_dir in sorted(Path(root).iterdir()):
        if not label_dir.is_dir():
            continue
        label = int(label_dir.name)
        for path in sorted(label_dir.glob("*_chunk_*.csv")):
            patient = path.name.split("_chunk_")[0]
            x = pd.read_csv(path)[CHANNELS].to_numpy(float)
            if len(x) != CHUNK:
                skipped += 1
                continue
            x = filtfilt(B, A, x, axis=0)
            for e in range(CHUNK // EPOCH):
                feat = epoch_features(x[e * EPOCH:(e + 1) * EPOCH])
                rows.append({
                    "patient": patient,
                    "prompt": verbalize(feat),
                    "completion": f" {LABEL_NAMES[label]}",
                })
    print("skipped chunks:", skipped)
    return rows


def main():
    rows = build_rows(ROOT)
    with open("epochs.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print("epochs:", len(rows), "patients:", len({r["patient"] for r in rows}))

    tr, te = next(GroupShuffleSplit(test_size=0.2, n_splits=1, random_state=42)
                  .split(rows, groups=[r["patient"] for r in rows]))
    train_rows = [rows[i] for i in tr]
    test_rows = [rows[i] for i in te]

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token

    def encode(r):
        p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(r["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = p + c
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p) + c}

    train_ds = Dataset.from_list([encode(r) for r in train_rows])

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))

    args = TrainingArguments(
        output_dir=OUT, per_device_train_batch_size=4, gradient_accumulation_steps=4,
        num_train_epochs=2, learning_rate=2e-4, logging_steps=50, save_strategy="no",
        report_to="none", bf16=torch.cuda.is_available(), seed=42,
    )
    Trainer(model=model, args=args, train_dataset=train_ds,
            data_collator=DataCollatorForSeq2Seq(tok, padding=True)).train()
    model.save_pretrained(OUT)
    model.eval()

    def score(prompt, cand):
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        c = tok(cand, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = torch.tensor([p + c], device=model.device)
        with torch.no_grad():
            logp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
        tgt = ids[0, 1:]
        start = len(p) - 1
        return logp[start:].gather(1, tgt[start:, None]).sum().item()

    cands = sorted({r["completion"] for r in rows})
    by_patient = defaultdict(list)
    label = {}
    for r in test_rows:
        s = np.array([score(r["prompt"], c) for c in cands])
        prob = np.exp(s - s.max())
        prob /= prob.sum()
        by_patient[r["patient"]].append(prob[cands.index(POS)])
        label[r["patient"]] = int(r["completion"] == POS)

    ids = list(by_patient)
    y = np.array([label[i] for i in ids])
    score_p = np.array([np.mean(by_patient[i]) for i in ids])
    pred = (score_p >= 0.5).astype(int)
    print("held-out patients:", len(ids))
    print("patient-level AUC:", round(roc_auc_score(y, score_p), 3))
    print("patient-level balanced accuracy:", round(balanced_accuracy_score(y, pred), 3))


if __name__ == "__main__":
    main()