"""Score English reports saved by generate.py against one reference per group."""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def tokenize(text):
    # Treat a percentage or a decimal as one token, including its unit if present.
    if not isinstance(text, str):
        raise ValueError("Expected a report string")
    tokens = re.findall(r"[a-z]+|[0-9]+(?:\.[0-9]+)?%?", text.lower())
    if not tokens:
        raise ValueError("Missing or empty English report")
    return tokens


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))


def lcs_length(a, b):
    """Longest common subsequence over the whole report."""
    prev = [0] * (len(b) + 1)
    for word in a:
        row = [0]
        for j, other in enumerate(b, start=1):
            row.append(prev[j-1] + 1 if word == other else max(prev[j], row[-1]))
        prev = row
    return prev[-1]


def bleu4(matches, candidate_len, reference_len):
    """Single-report BLEU-4, uniform weights and exponential zero-count smoothing."""
    if candidate_len < 4 or not matches[0]:
        return 0.0
    factor = 1
    log_precisions = []
    for offset, hits in enumerate(matches):
        if not hits:
            factor *= 2
            hits = 1 / factor
        log_precisions.append(math.log(hits / (candidate_len - offset)))
    return math.exp(min(0, 1 - reference_len / candidate_len) + sum(log_precisions) / 4)


def clipped_matches(c, r):
    return [sum((ngrams(c, n) & ngrams(r, n)).values()) for n in range(1, 5)]


def score(candidate, reference):
    c, r = tokenize(candidate), tokenize(reference)
    matches = clipped_matches(c, r)
    result = {"candidate_tokens": len(c), "reference_tokens": len(r)}
    for key, count, offset in (("rouge1", matches[0], 0), ("rouge2", matches[1], 1),
                               ("rougeL", lcs_length(c, r), 0)):
        a, b = len(c) - offset, len(r) - offset
        result[key + "_precision"] = 100 * count / a if a else 0.0
        result[key + "_recall"] = 100 * count / b if b else 0.0
        result[key + "_f1"] = 200 * count / (a + b) if a + b else 0.0
    result["bleu4"] = 100 * bleu4(matches, len(c), len(r))
    return {key: round(value, 4) for key, value in result.items()}


def report_pairs(data, reference):
    if not data.get("group") or data["group"] != reference.get("group"):
        raise ValueError("Report and reference must have the same group")
    if reference.get("language") != "en":
        raise ValueError("This tokenizer expects an English reference")
    if not reference.get("origin"):
        raise ValueError("Specify the origin of the reference")
    variants = [("initial", data["initial"])] if "initial" in data else []
    style = data.get("style", "original")
    variants.append(("report" if style == "original" else style, data))
    for name, item in variants:
        meta = {"group": data["group"], "variant": name, "model": item.get("model", ""),
                "reference_origin": reference["origin"]}
        yield meta, item.get("report"), reference.get("reference")


def evaluate(data, reference):
    return [{**meta, **score(text, ref)} for meta, text, ref in report_pairs(data, reference)]


def plain_text(text):
    """Format sensitivity check only. Keep titles, notes, numbers and prose."""
    return re.sub(r"(?m)^[ \t]*(?:[-*+]|\d+\.|#{1,6})[ \t]+", "", text).replace("**", "")


def audit_bleu(pairs):
    """One raw-text corpus score per system. Never join reports across boundaries."""
    try:
        from sacrebleu.metrics import BLEU
    except ImportError as exc:
        raise ValueError("Install the audit dependency: python -m pip install -r requirements-eval.txt") from exc

    systems = defaultdict(dict)
    for meta, text, ref in pairs:
        key = (meta["variant"], meta["model"], meta["reference_origin"])
        group = meta["group"]
        if group in systems[key]:
            raise ValueError(f"Duplicate report for {key}, group {group}")
        systems[key][group] = (text, ref)
    if not systems:
        raise ValueError("No reports supplied")
    groups = sorted(next(iter(systems.values())))
    if any(sorted(items) != groups for items in systems.values()):
        raise ValueError("All compared systems must cover the same groups")

    # The raw 13a score is fixed in advance. Other columns diagnose preprocessing.
    orders = {n: BLEU(tokenize="13a", lowercase=False, smooth_method="exp",
                      effective_order=False, max_ngram_order=n) for n in range(1, 5)}
    standard = orders[4]
    same_tokens = BLEU(tokenize="none", lowercase=False, smooth_method="exp", effective_order=False)
    rows = []
    for (variant, model, origin), items in systems.items():
        texts, refs = zip(*(items[g] for g in groups))
        texts, refs = list(texts), list(refs)
        ct, rt = [], []
        # Check each historical single-report score with identical token boundaries.
        for group, text, ref in zip(groups, texts, refs):
            c, r = tokenize(text), tokenize(ref)
            ct.append(" ".join(c))
            rt.append(" ".join(r))
            old = 100 * bleu4(clipped_matches(c, r), len(c), len(r))
            check = same_tokens.corpus_score([ct[-1]], [[rt[-1]]]).score
            if not math.isclose(old, check, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"BLEU mismatch for {group} ({variant}): {old} vs {check}")
        raw = standard.corpus_score(texts, [refs])
        plain = standard.corpus_score([plain_text(t) for t in texts], [[plain_text(t) for t in refs]])
        legacy = same_tokens.corpus_score(ct, [rt])
        row = dict(variant=variant, model=model, reference_origin=origin, reports=len(groups),
                   sacrebleu4=round(raw.score, 4), same_tokens_bleu4=round(legacy.score, 4),
                   plain_bleu4=round(plain.score, 4), candidate_tokens=raw.sys_len,
                   reference_tokens=raw.ref_len, bp=round(raw.bp, 6))
        # Cumulative BLEU-1/2/3 isolate order sensitivity on the same unedited text.
        for n in (1, 2, 3):
            row[f"sacrebleu{n}"] = round(orders[n].corpus_score(texts, [refs]).score, 4)
        for i, (hits, total) in enumerate(zip(raw.counts, raw.totals), 1):
            row[f"matches_{i}"] = hits
            row[f"total_{i}"] = total
        row.update(signature=str(standard.get_signature()), groups="|".join(groups))
        rows.append(row)
    return rows


def load_pairs(inputs, references=None):
    if references is None:
        references = [path.with_suffix(".reference.json") for path in inputs]
    by_group = {}
    for path in dict.fromkeys(references):
        ref = json.loads(path.read_text(encoding="utf-8-sig"))
        group = ref.get("group")
        if not group or group in by_group:
            raise ValueError(f"Missing or duplicate reference group in {path}")
        by_group[group] = ref
    used = set()
    for path in inputs:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        group = data.get("group")
        if group not in by_group:
            raise ValueError(f"No matching reference for {path}")
        used.add(group)
        yield from report_pairs(data, by_group[group])
    if used != set(by_group):
        raise ValueError("Unused references: " + ", ".join(sorted(set(by_group) - used)))


def write_csv(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    example = Path(__file__).resolve().parent / "examples" / "congest_1046.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[example], help="Report JSON files")
    parser.add_argument("--reference", type=Path, nargs="+", help="One reference JSON per group")
    parser.add_argument("--bleu-audit", action="store_true",
                        help="Verify historical BLEU and report corpus SacreBLEU by model and variant")
    parser.add_argument("--output", type=Path, help="New CSV file, otherwise stdout")
    args = parser.parse_args()
    try:
        pairs = load_pairs(args.input, args.reference)
        if args.bleu_audit:
            rows = audit_bleu(pairs)
        else:
            rows = [{**meta, **score(text, ref)} for meta, text, ref in pairs]
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                write_csv(stream, rows)
        else:
            write_csv(sys.stdout, rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
