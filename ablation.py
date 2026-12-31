"""Paired MSADM experiments for the three components in Figure 9."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate import evaluate, tokenize, write_csv
from generate import generate, render_sample


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scaling(args):
    script = Path(__file__).with_name("reproduce.py")
    results = []
    for variant in ("full", "no_scaling"):
        folder = args.output / variant
        cmd = [sys.executable, str(script), "--task", args.task, "--root", str(args.root),
               "--seed", str(args.seed), "--device", args.device, "--output", str(folder)]
        if args.smoke:
            cmd.append("--smoke")
        if variant == "no_scaling":
            cmd.append("--no-scaling")
        subprocess.run(cmd, check=True)
        metrics = read(folder / "metrics.json")
        for name in ("detection", "classification"):
            m = metrics[name]
            prefix = "macro_" if name == "classification" else ""
            results.append(dict(variant=variant, task=name, accuracy=m["accuracy"],
                                recall=m[prefix+"recall"], f1=m[prefix+"f1"]))
    if read(args.output / "full/splits.json") != read(args.output / "no_scaling/splits.json"):
        raise ValueError("Unpaired training splits")
    return results


def reports(args):
    run = args.run
    config = read(run / "config.json")
    if config["no_scaling"]:
        raise ValueError("Use a full model for prompt ablations")
    ids = read(run / "splits.json")["test"]
    index = {key: i for i, key in enumerate(ids)}
    refs = {}
    for path in args.reference:
        ref = read(path)
        key = ref["group"]
        if key not in index or key in refs or ref["language"] != "en" or not ref["origin"]:
            raise ValueError(f"Invalid or duplicate test reference: {path}")
        tokenize(ref["reference"])
        refs[key] = ref
    means = np.load(run / "means.npy", mmap_mode="r", allow_pickle=False)
    if means.shape != (len(ids), len(config["features"])) or len(index) != len(ids):
        raise ValueError("Inconsistent test records")
    with (run / "prompts.jsonl").open(encoding="utf-8") as stream:
        samples = {key: json.loads(line) for key, line in zip(ids, stream, strict=True)
                   if key in refs}
    rows = []
    with (args.output / "reports.jsonl").open("x", encoding="utf-8") as out:
        for key, sample in samples.items():
            numeric = dict(zip(config["features"], means[index[key]].tolist()))
            for model in dict.fromkeys(args.models):
                for style in ("full", "no_semantic", "no_cot"):
                    prompt = render_sample(sample, style, numeric)
                    item = dict(group=key, style=style, prompt=prompt, **generate(prompt, model))
                    row, = evaluate(item, refs[key])
                    rows.append(row)
                    print(json.dumps(item), file=out, flush=True)
    with (args.output / "scores.csv").open("x", newline="", encoding="utf-8") as out:
        write_csv(out, rows)
    summary = []
    for model, variant in dict.fromkeys((r["model"], r["variant"]) for r in rows):
        batch = [r for r in rows if (r["model"], r["variant"]) == (model, variant)]
        if len(batch) != len(refs):
            raise ValueError("Expected a distinct stable model tag per model")
        scores = {k: mean(r[k] for r in batch) for k in ("rouge1_f1", "rouge2_f1", "rougeL_f1")}
        summary.append(dict(model=model, variant=variant, n=len(batch), **scores))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    train = modes.add_parser("scaling")
    train.set_defaults(experiment=scaling)
    train.add_argument("--task", choices=("ns3", "ids"), required=True)
    train.add_argument("--root", type=Path, required=True)
    train.add_argument("--device", default="cpu")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--smoke", action="store_true")
    report = modes.add_parser("reports")
    report.set_defaults(experiment=reports)
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--models", nargs="+", required=True)
    report.add_argument("--reference", type=Path, nargs="+", required=True)
    for mode in (train, report):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = args.experiment(args)
    with (args.output / "summary.csv").open("x", newline="", encoding="utf-8") as out:
        write_csv(out, results)
