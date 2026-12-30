"""CPU verification of the two surviving checkpoints. No training, no file writes."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

IDS = Path("val/out/IDS-2018/attention_lstm/dual_class")
NS = Path("ns3/results/MSADM/final_result")
NAMES = ("normal", "obstacle", "out", "nodedown", "congest", "malicious", "appdown")


def restore(model, file, expected):
    buf = file.read_bytes()
    if hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError(f"Unrecognized checkpoint: {file}")
    weights = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.eval()


def mlp(a, b, c, last=False):
    layers = [nn.Linear(a, b), nn.ReLU(), nn.Identity(), nn.Linear(b, c)]
    if last:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class HistoricalIDS(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(79, 128, 2, batch_first=True)
        self.attention = nn.Module()
        self.attention.attention_weight = nn.Parameter(torch.empty(128, 1))
        self.shared_fc = mlp(128, 64, 32, True)
        self.binary_classifier = mlp(32, 32, 1)
        self.multiclass_classifier = mlp(32, 64, 14)

    def forward(self, x):
        h, _ = self.lstm(x[:, None, :])
        w = (h @ self.attention.attention_weight).softmax(dim=1)
        z = self.shared_fc((h * w).sum(1))
        return self.binary_classifier(z).flatten(), self.multiclass_classifier(z)


class HistoricalNS(nn.Module):
    """Retain zero-width channel layers and unused time weights for strict loading."""
    def __init__(self):
        super().__init__()
        for i, size in enumerate((5, 6, 6, 5), 1):
            block = nn.Module()
            block.mlp = nn.Sequential(nn.Linear(size, 0), nn.ReLU(),
                                      nn.Linear(0, size), nn.Sigmoid())
            setattr(self, f"channel_att{i}", block)
        self.time_att = nn.Module()
        self.time_att.att = nn.Sequential(nn.Linear(22, 128), nn.Tanh(), nn.Linear(128, 1))
        self.bn = nn.BatchNorm1d(22, affine=False)
        self.lstm = nn.LSTM(22, 256, 3, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(nn.Linear(512, 128), nn.Tanh(), nn.Linear(128, 1))
        self.ruler_fc = mlp(36, 128, 64, True)
        self.fusion = mlp(576, 256, 128, True)
        self.multiclass_fc = mlp(128, 64, 7)

    def forward(self, x, rules):
        x = self.bn(x.transpose(1, 2)).transpose(1, 2)
        parts = []
        for i, g in enumerate(x.split([5, 6, 6, 5], dim=2), 1):
            gate = getattr(self, f"channel_att{i}").mlp
            a = torch.sigmoid(gate(g.mean(1)) + gate(g.amax(1)))
            parts.append(g * a[:, None, :])
        h, _ = self.lstm(torch.cat(parts, dim=2))
        pooled = (self.attention(h).softmax(dim=1) * h).sum(1)
        return self.multiclass_fc(self.fusion(torch.cat((pooled, self.ruler_fc(rules)), 1)))


def compare(name, y, pred, saved, binary=False):
    diff = np.count_nonzero(pred != saved)
    print(name, "n", len(y), "changed predictions", diff,
          "acc", round(accuracy_score(y, pred), 7),
          "recall", round(recall_score(y, pred, average="binary" if binary else "macro"), 7),
          "macro_f1", round(f1_score(y, pred, average="macro"), 7), flush=True)
    return int(diff)


def ids(root):
    folder = root / IDS
    net = restore(HistoricalIDS(), folder / "best_model.pkl",
                  "bf0cdba968f8e49a37158a4dd32eee657b101b214543e834d1e3c14094004f36")
    with np.load(root / "IDS-2018/test_dataset.npz", allow_pickle=False) as data:
        x = torch.from_numpy(data["data"].astype(np.float32))
        y = data["attack_cat_label"]
        print("IDS inconsistent stored binary labels:", np.count_nonzero(data["label"] != (y != 0)))
    with (folder / "test_results.txt").open(encoding="utf-8-sig") as stream:
        saved = np.array([[int(r[i]) for i in (0, 1, 2, 4, 5)]
                          for r in csv.reader(stream) if r and r[0].isdigit()])
    np.testing.assert_array_equal(saved[:, 0], np.arange(len(y)))
    np.testing.assert_array_equal(saved[:, 1], y != 0)
    np.testing.assert_array_equal(saved[:, 3], y)
    det, cls = zip(*(net(batch) for batch in x.split(64)))
    diff = compare("IDS binary", y != 0, (torch.cat(det).sigmoid() > .5).numpy(), saved[:, 2], True)
    diff += compare("IDS 14-class", y, torch.cat(cls).argmax(1).numpy(), saved[:, 4])
    return diff


def read_pair(split, relative):
    x = np.loadtxt(split / "math" / relative, delimiter=",", dtype=np.float32)
    r = np.loadtxt(split / "ruler" / relative, delimiter=",", dtype=np.float32)
    if x.shape != (96, 22) or r.shape != (36,):
        raise ValueError(f"Bad input dimensions for {relative}")
    return x, r


def ns3(root):
    folder = root / NS
    net = restore(HistoricalNS(), folder / "best_model.pth",
                  "22bab7caaeeadf779368e55f82cf6b11d27d8a5b55ad564e94bda4c51b5074e9")
    train = root / "ns3/temp/train_data"
    test = root / "ns3/temp/test_data"
    base = train / "math"
    paths = sorted(p.relative_to(base) for p in base.glob("*/*.csv"))
    sx, sr = StandardScaler(), StandardScaler()
    print("Fitting historical scalers on", len(paths), "training files", flush=True)
    for i in range(0, len(paths), 256):
        a, b = zip(*(read_pair(train, p) for p in paths[i:i+256]))
        sx.partial_fit(np.vstack(a))
        sr.partial_fit(np.stack(b))
    with (folder / "detailed_predictions.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keys = [Path(NAMES[int(r["label"])]) / Path(r["filename"]).name for r in rows]
    files = {p.relative_to(test / "math") for p in (test / "math").glob("*/*.csv")}
    if set(keys) != files or len(keys) != len(files):
        raise ValueError("Test manifest differs from historical predictions")
    preds = []
    print("Predicting on", len(keys), "test files", flush=True)
    for i in range(0, len(keys), 64):
        a, b = zip(*(read_pair(test, p) for p in keys[i:i+64]))
        x = torch.from_numpy(sx.transform(np.vstack(a)).reshape(-1, 96, 22))
        r = torch.from_numpy(sr.transform(np.stack(b)))
        logits = net(x, r)
        batch = logits.argmax(1).tolist()
        for j, label in enumerate(batch):
            if label != int(rows[i+j]["prediction"]):
                gap = logits[j].topk(2).values.diff().abs().item()
                print("Mismatch", keys[i+j], "archive", rows[i+j]["prediction"],
                      "CPU", label, "top-two gap", gap)
        preds.extend(batch)
    y = np.array([int(r["label"]) for r in rows])
    saved = np.array([int(r["prediction"]) for r in rows])
    pred = np.array(preds)
    compare("NS3 derived binary", y != 0, pred != 0, saved != 0, True)
    return compare("NS3 7-class", y, pred, saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--task", choices=("ids", "ns3", "both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(2)
    changes = 0
    with torch.inference_mode():
        if args.task in ("ids", "both"):
            changes += ids(args.root)
        if args.task in ("ns3", "both"):
            changes += ns3(args.root)
    if changes:
        raise SystemExit(f"{changes} predictions disagree with the archive")
