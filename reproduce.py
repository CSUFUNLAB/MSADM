"""MSADM reconstruction. See README.md for experimental assumptions and limitations."""
import argparse
import copy
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

FAULTS = ["normal", "obstacle", "out", "nodedown", "congest", "malicious", "appdown"]
NODE = ["PLR", "BEN", "ANN", "RN", "CS"]
LINK = ["PLR", "BRN", "delay", "LT", "aux1", "aux2"]
NS_FEATURES = NODE + [f"link_{j}_{k}" for j in range(1, 4) for k in LINK[:5 if j == 3 else 6]]
IDS_FILES = "IDS-2018/all_dataset.npz"


def ns_features(raw):
    """Recover the 22 numerical channels previously cached in *_data/math."""
    if raw.ndim != 2 or raw.shape[0] != 96 or raw.shape[1] < 40:
        raise ValueError(f"Expected 96 time steps and >=40 columns, got {raw.shape}")
    z = raw[:, :40].astype(np.float64, copy=True)
    for dst, src in [(0, 8), (1, 7)]:
        accepted = z[:, [src, src+12, src+24]].sum(1)
        z[:, dst] = np.round(100 * (z[:, dst] / (z[:, dst] + accepted + 1e-10))) / 100
    for col in [5, 6, 17, 18, 29, 30]:
        sent = z[:, col] + z[:, col + 6]
        recv = z[:, col + 2] + z[:, col + 8]
        frac = np.abs(sent - recv) / (np.maximum(sent, recv) + 1e-10)
        z[:, col] = np.round(100 * frac) / 100
    remove = [base + i for base in (0, 12, 24) for i in (7, 8, 11, 12, 13, 14)]
    return np.delete(z, remove, axis=1).astype(np.float32)


def ns_data(root, seed, smoke):
    """Hold out the original validation set. Split remaining simulation groups by class."""
    base = root / "ns3/temp"
    rng = random.Random(seed)
    paths = [[], [], []]
    for cls, name in enumerate(FAULTS):
        def collect(split):
            groups = {}
            for p in sorted((base / split / name).glob("*.csv")):
                groups.setdefault(p.stem.rsplit("_", 1)[0], []).append(p)
            if not groups:
                raise FileNotFoundError(base / split / name)
            return groups

        train, test = collect("train9to12"), collect("val9to12")
        keys = sorted(train.keys() - test.keys())
        rng.shuffle(keys)
        cut = max(1, round(len(keys) * .15))
        if len(keys) <= cut:
            raise ValueError(f"Too few independent groups for {name}")
        holdout = sorted(test)
        rng.shuffle(holdout)
        for i, (groups, ids) in enumerate([(train, keys[cut:]), (train, keys[:cut]), (test, holdout)]):
            selected = [p for key in ids for p in groups[key]]
            if smoke:
                selected = selected[:(32 if i == 0 else 10)]
            paths[i].extend((p, cls) for p in selected)
    parts = []
    for batch in paths:
        data, labels, ids = [], [], []
        for p, cls in batch:
            x = ns_features(np.loadtxt(p, delimiter=","))
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite input in {p}")
            data.append(x)
            labels.append(cls)
            ids.append(p.relative_to(root).as_posix())
        parts.append((np.stack(data), np.array(labels), ids))
    return parts, FAULTS, NS_FEATURES, [5, 6, 6, 5]


def ids_data(root, seed, smoke):
    """Start before class-dependent normalization or SMOTE. Deduplicate exact rows."""
    with np.load(root / IDS_FILES, allow_pickle=False) as f:
        # The original encoder fit a sorted vocabulary, not the examples' storage order.
        classes = sorted(f["attack_cat_examples"].tolist())
        x, y = f["data"], f["label"].astype(np.int64)
    if classes[0] != "Benign" or len(classes) != 14 or x.shape != (len(y), 79):
        raise ValueError("Unexpected IDS vocabulary or dimensions")
    if not np.isfinite(x).all() or set(y) != set(range(len(classes))):
        raise ValueError("Invalid IDS features or labels")
    header_path = root / "IDS-2018/dataset.csv"
    with header_path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    names = [v for v in header if v != "Label"]
    if len(names) != x.shape[1]:
        raise ValueError("Unexpected feature names")
    unique, ambiguous = {}, set()
    for i, row in enumerate(x):
        key = hashlib.sha256(row.tobytes()).digest()
        first = unique.setdefault(key, i)
        if y[first] != y[i]:
            ambiguous.add(key)
    keep = np.array([idx for key, idx in unique.items() if key not in ambiguous])
    print(f"IDS retained {len(keep)}/{len(x)} distinct unambiguous rows", flush=True)
    train, test = train_test_split(keep, test_size=.2, random_state=seed, stratify=y[keep])
    train, val = train_test_split(train, test_size=.15, random_state=seed, stratify=y[train])
    parts = []
    for i, idx in enumerate((train, val, test)):
        if smoke:
            idx = np.concatenate([idx[y[idx] == v][:(32 if i == 0 else 10)] for v in range(len(classes))])
        parts.append((x[idx, None, :], y[idx], [str(j) for j in idx]))
    # Single flow, coarse groups from the CICFlowMeter column order.
    return parts, classes, names, [4, 12, 14, 16, 16, 17]


def verify_splits(parts):
    seen = set()
    for split, (x, y, ids) in zip(("train", "val", "test"), parts):
        hashes = {hashlib.sha256(np.ascontiguousarray(row)).digest() for row in x}
        if hashes & seen:
            raise ValueError(f"{split} has {len(hashes & seen)} feature vectors in earlier splits")
        seen.update(hashes)
        print(split, x.shape, "counts", np.bincount(y).tolist(), flush=True)


def describe(x, noise):
    """Equation 1. Count significant extrema across four overlapping windows."""
    mean = x.mean(1, dtype=np.float64)
    var = x.var(1, dtype=np.float64)
    trend = np.zeros_like(mean)
    if x.shape[1] >= 3:
        width = max(3, x.shape[1] // 2)
        for start in np.unique(np.linspace(0, x.shape[1] - width, 4, dtype=int)):
            diff = np.diff(x[:, start:start + width], axis=1)
            a, b = diff[:, :-1], diff[:, 1:]
            trend += (((a > noise) & (b < -noise)) | ((a < -noise) & (b > noise))).sum(1)
    return np.stack([mean, var, np.sqrt(var), trend], axis=-1)


def fit_rules(x, y, seed, max_k):
    """Train-only per-KPI scaling and clustering; choose the elbow by chord distance."""
    noise = x[y == 0].var(axis=1, dtype=np.float64).mean(axis=0)
    summary = describe(x, noise)
    rules = []
    for j in range(x.shape[2]):
        z = summary[:, j]
        scaler = StandardScaler().fit(z)
        z = scaler.transform(z)
        limit = min(max_k, len(np.unique(z, axis=0)))
        models = []
        for k in range(1, limit + 1):
            model = KMeans(n_clusters=k, random_state=seed, n_init=3).fit(z)
            if len(np.unique(model.labels_)) != k:
                break
            models.append(model)
        limit = len(models)
        if limit <= 2:
            best = models[-1]
        else:
            inertia = np.array([m.inertia_ for m in models])
            gain = (inertia[0] - inertia) / max(inertia[0] - inertia[-1], 1e-20)
            best = models[1 + np.argmax((gain - np.linspace(0, 1, limit))[1:-1])]
        centers = best.cluster_centers_
        normal = np.bincount(best.labels_).argmax()
        severity = np.linalg.norm(centers - centers[normal], axis=1)
        order = np.argsort(severity, kind="stable")
        bounds = [np.quantile(x[best.labels_ == k, :, j], [.05, .95]) for k in order]
        rules.append(dict(mu=scaler.mean_.tolist(), sd=scaler.scale_.tolist(),
                          centers=centers[order].tolist(), bounds=np.array(bounds).tolist()))
    return dict(noise=noise.tolist(), channels=rules)


def encode(x, rules):
    """State 1 denotes the largest cluster. State times within-band intensity, eqs. 2–4."""
    summary = describe(x, np.array(rules["noise"]))
    code = np.empty((x.shape[0], x.shape[2]), dtype=np.int64)
    weights = np.empty_like(x, dtype=np.float32)
    for j, rule in enumerate(rules["channels"]):
        z = (summary[:, j] - rule["mu"]) / rule["sd"]
        nearest = ((z[:, None, :] - rule["centers"]) ** 2).sum(2).argmin(1)
        code[:, j] = nearest + 1
        lo, hi = np.array(rule["bounds"])[nearest].T
        span = (hi - lo)[:, None]
        v = x[:, :, j]
        relative = np.divide(v - lo[:, None], span, out=np.full(v.shape, .5), where=span > 0)
        weights[:, :, j] = code[:, j, None] * relative.clip(0, 1)
    return weights, code, summary[:, :, 0]

class MSADM(nn.Module):
    """Parallel channel, entity and temporal attention; eqs. 5–9."""
    def __init__(self, groups, classes, hidden=64):
        super().__init__()
        f = sum(groups)
        self.groups = groups
        self.channel = nn.Sequential(nn.Linear(f, hidden), nn.ReLU(), nn.Linear(hidden, f),
                                     nn.Sigmoid())
        self.entities = nn.ModuleList(nn.Linear(n, hidden) for n in groups)
        self.spatial = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.temporal = nn.Sequential(nn.Linear(f, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.w_chan = nn.Linear(f, hidden)
        self.w_spat = nn.Linear(hidden, hidden)
        self.w_temp = nn.Linear(f, hidden)
        self.gate = nn.Linear(hidden, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.shared = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.ReLU())
        self.detector = nn.Linear(hidden, 1)
        self.classifier = nn.Linear(hidden, classes)

    def forward(self, x):
        b, steps, _ = x.shape
        channel = self.channel(x.mean(1))[:, None, :] * x
        tokens = torch.stack([proj(v) for proj, v in
                              zip(self.entities, x.split(self.groups, dim=-1))], dim=2)
        tokens = tokens.flatten(0, 1)
        spatial, _ = self.spatial(tokens, tokens, tokens, need_weights=False)
        spatial = spatial.mean(1).reshape(b, steps, -1)
        temporal = self.temporal(x).softmax(1) * x * steps
        total = self.w_temp(temporal) + self.w_spat(spatial) + self.w_chan(channel)
        fused = self.gate(total).sigmoid() * total
        _, (hidden, _) = self.lstm(fused)
        shared = self.shared(hidden[-1])
        return self.detector(shared).squeeze(-1), self.classifier(shared)


def loss_fn(logits, y, kappa):
    binary, multi = logits
    det = nn.functional.binary_cross_entropy_with_logits(binary, (y != 0).float())
    cls = nn.functional.cross_entropy(multi, y)
    return kappa * det + (1 - kappa) * cls


def semantic_prompt(names, classes, rules, states, means, fault, anomaly):
    """Prune normal states; emit values only above 1.15 times the upper bound."""
    labels = ["normal", "slight", "moderate", "high", "extreme", "critical"]
    lines = []
    for j, state in enumerate(states):
        if state == 1:
            continue
        upper = rules["channels"][j]["bounds"][state - 1][1]
        sentence = f"{names[j]} has {labels[state-1]} deviation"
        if means[j] > upper * 1.15:
            sentence += f" (mean {means[j]:.5g})"
        lines.append(sentence + ".")
    return {"prediction": classes[int(fault)], "anomaly_probability": float(anomaly),
            "evidence": lines, "options": classes + ["unclassified"],
            "task": ("Confirm or revise the prediction using only the supplied evidence and "
                     "options. State contradictory evidence and uncertainty. If evidence is "
                     "insufficient, say unclassified. Suggest checks and reversible mitigation "
                     "for a human operator. Do not execute any action.")}


def evaluate(model, data, device, kappa):
    model.eval()
    total, probabilities, predicted = 0., [], []
    with torch.inference_mode():
        for x, y in data:
            logits = model(x.to(device))
            total += len(y) * loss_fn(logits, y.to(device), kappa).item()
            probabilities.append(logits[0].sigmoid().cpu().numpy())
            predicted.append(logits[1].argmax(1).cpu().numpy())
    return total / len(data.dataset), np.concatenate(probabilities), np.concatenate(predicted)


def metrics(y, prob, pred, classes):
    truth = y != 0
    det = prob > .5
    tn, fp, fn, tp = confusion_matrix(truth, det, labels=[False, True]).ravel()
    cm = confusion_matrix(y, pred, labels=np.arange(len(classes)))
    rest = cm.sum() - cm.sum(1)
    rec = recall_score(y, pred, average="macro", zero_division=0)
    return dict(n=len(y), detection=dict(accuracy=float(np.mean(truth == det)),
                recall=float(tp / (tp + fn)), fnr=float(fn / (tp + fn)), fpr=float(fp / (tn + fp)),
                f1=float(f1_score(truth, det, zero_division=0))),
                classification=dict(accuracy=float(np.mean(y == pred)), macro_recall=float(rec),
                macro_fnr=float(1-rec), macro_fpr=float(np.mean((cm.sum(0) - cm.diagonal()) / rest)),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0))),
                confusion=cm.tolist())


def prepare(parts, args):
    train, labels, _ = parts[0]
    scaler = StandardScaler().fit(train.reshape(-1, train.shape[2]))
    rules = fit_rules(train, labels, args.seed, args.max_k)
    inputs = []
    for i, (x, y, _) in enumerate(parts):
        weights, states, values = encode(x, rules)
        z = scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)
        if not args.no_scaling:
            z *= weights
        if i == 0 and args.task == "ids" and not args.no_smote:
            from imblearn.over_sampling import SMOTE
            k = min(2, int(np.bincount(y).min()) - 1)
            if k < 1:
                raise ValueError("SMOTE needs at least two training rows per class")
            z, y = SMOTE(random_state=args.seed, k_neighbors=k).fit_resample(z[:, 0], y)
            z = z[:, None, :]
        ds = TensorDataset(torch.as_tensor(z, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
        inputs.append(DataLoader(ds, batch_size=args.batch_size, shuffle=(i == 0)))
    rules.update(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    return inputs, rules, states, values


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.output is not None and args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    source = ns_data if args.task == "ns3" else ids_data
    parts, classes, names, groups = source(args.root, args.seed, args.smoke)
    verify_splits(parts)
    if args.check_data:
        return
    loaders, rules, states, values = prepare(parts, args)
    train, val, test = loaders
    model = MSADM(groups, len(classes), args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    best_loss, best_epoch = float("inf"), -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = loss_fn(logits, y.to(device), args.kappa)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(y)
        val_loss = evaluate(model, val, device, args.kappa)[0]
        history.append(dict(epoch=epoch, loss=total / len(train.dataset), val_loss=val_loss))
        print(json.dumps(history[-1]), flush=True)
        if not np.isfinite(val_loss):
            raise FloatingPointError("Non-finite validation loss")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best)
    _, prob, pred = evaluate(model, test, device, args.kappa)
    _, truth, ids = parts[2]
    results = metrics(truth, prob, pred, classes)
    results.update(best_epoch=best_epoch, smoke=args.smoke, task=args.task)
    print(json.dumps({k: v for k, v in results.items() if k != "confusion"}), flush=True)
    prompt = semantic_prompt(names, classes, rules, states[0], values[0], pred[0], prob[0])
    print("Prompt evidence count:", len(prompt["evidence"]), flush=True)
    if args.output is not None:
        out = args.output
        out.mkdir(parents=True, exist_ok=False)
        def save(name, obj):
            (out / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                              allow_nan=False) + "\n", encoding="utf-8")
        save("config.json", dict(**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                 groups=groups, classes=classes, features=names,
                                 numpy=np.__version__, torch=torch.__version__))
        save("rules.json", rules)
        save("history.json", history)
        save("metrics.json", results)
        save("splits.json", dict(zip(("train", "val", "test"), [a[2] for a in parts])))
        torch.save({k: v.cpu() for k, v in best.items()}, out / "best.pt")
        with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            w = csv.writer(stream)
            w.writerow(["id", "class", "prediction", "p_anomaly"])
            w.writerows(zip(ids, truth, pred, prob))
        with (out / "prompts.jsonl").open("w", encoding="utf-8") as stream:
            for i in range(len(ids)):
                item = semantic_prompt(names, classes, rules, states[i], values[i], pred[i], prob[i])
                stream.write(json.dumps(item, allow_nan=False) + "\n")
        print("Saved", out)


@torch.inference_mode()
def predict(folder, sample):
    """Load a new run on CPU. No fitting or label lookup is performed."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    rules = json.loads((folder / "rules.json").read_text(encoding="utf-8"))
    names, classes = config["features"], config["classes"]
    raw = np.loadtxt(sample, delimiter=",", ndmin=2)
    if config["task"] == "ns3":
        x = ns_features(raw)
    else:
        if raw.shape != (1, len(names)):
            raise ValueError("Expected one numeric 79-feature row without header or label")
        x = raw
    if not np.isfinite(x).all():
        raise ValueError("Input contains non-finite numbers")
    weights, states, values = encode(x[None], rules)
    z = ((x - rules["mean"]) / rules["scale"]).astype(np.float32)[None]
    if not config["no_scaling"]:
        z *= weights
    model = MSADM(config["groups"], len(classes), config["hidden"])
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    logits, scores = model(torch.from_numpy(z))
    return semantic_prompt(names, classes, rules, states[0], values[0],
                           scores.argmax(1).item(), logits.sigmoid().item())


def local_report(prompt, model):
    """Explicit opt-in to a loopback Ollama server. The result is only printed."""
    from http.client import HTTPConnection
    client = HTTPConnection("127.0.0.1", 11434, timeout=180)
    try:
        payload = json.dumps(dict(model=model, stream=False, prompt=json.dumps(prompt),
                                  options={"temperature": 0}))
        client.request("POST", "/api/generate", payload, {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama returned HTTP {response.status}")
        return json.loads(response.read())["response"]
    finally:
        client.close()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", choices=["ns3", "ids"])
    mode.add_argument("--predict", type=Path, metavar="CSV", help="Predict one unlabeled sample.")
    p.add_argument("--checkpoint", type=Path, help="Run directory produced by --output.")
    p.add_argument("--ollama", metavar="MODEL", help="Request a report on localhost only.")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, help="Fresh directory. Omit for in-memory validation.")
    p.add_argument("--smoke", action="store_true", help="Small balanced subset and one epoch.")
    p.add_argument("--check-data", action="store_true", help="Only validate input and splits.")
    p.add_argument("--no-scaling", action="store_true", help="Disable LSS mask only.")
    p.add_argument("--no-smote", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--max-k", type=int, choices=range(2, 7), default=6)
    p.add_argument("--kappa", type=float, default=.5)
    args = p.parse_args()
    if bool(args.predict) != bool(args.checkpoint):
        p.error("--predict and --checkpoint must be used together")
    if args.ollama and not args.predict:
        p.error("--ollama requires --predict")
    if args.check_data and (args.smoke or args.output):
        p.error("--check-data does not train or save results")
    if min(args.batch_size, args.epochs, args.hidden, args.patience, args.lr) <= 0:
        p.error("Positive training parameters required")
    if args.hidden % 4 or not 0 <= args.kappa <= 1:
        p.error("hidden must be divisible by 4 and kappa must be in [0,1]")
    if args.smoke:
        args.epochs = 1
    return args


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        options = arguments()
        if options.predict:
            prompt = predict(options.checkpoint, options.predict)
            print(json.dumps(prompt, indent=2))
            if options.ollama:
                print(local_report(prompt, options.ollama))
        else:
            run(options)
