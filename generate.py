"""Generate an NS-3 report from archived predictions, without loading a classifier."""
import argparse
import csv
import json
import math
import re
import sys
from http.client import HTTPConnection
from pathlib import Path
from statistics import mean

CLASSES = ("normal", "obstacle", "out_of_range", "node_down", "congestion",
           "malicious_traffic", "app_down")
FIELDS = {0: "node loss", 1: "node error proxy", 5: "link loss proxy",
          6: "link error proxy", 7: "link delay proxy"}


def evidence(root, group):
    archive = root / "ns3/results/MSADM/final_result/detailed_predictions.csv"
    nodes = {}
    with archive.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = Path(row["filename"])
            prefix, _, suffix = name.stem.rpartition("_")
            if prefix != group:
                continue
            node = int(suffix)
            if node in nodes or name.parent.name != group.split("_")[0]:
                raise ValueError("Ambiguous group or inconsistent sample path")
            if name.suffix != ".csv" or name.parent.name not in (
                "normal", "obstacle", "out", "nodedown", "congest", "malicious", "appdown"
            ):
                raise ValueError("Unexpected archive path")
            path = root / "ns3/temp/test_data/math" / name.parent.name / name.name
            with path.open(newline="") as data:
                rows = list(csv.reader(data))
            if len(rows) != 96 or any(len(r) != 22 for r in rows):
                raise ValueError(f"Unexpected dimensions in {path}")
            stats = {}
            for i, key in FIELDS.items():
                vals = [float(r[i]) for r in rows]
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError(f"Bad value in {path}")
                scale = 1 if i == 7 else 100
                stats[key] = [round(mean(chunk) * scale, 2) for chunk in
                              (vals, vals[:24], vals[24:48], vals[48:72], vals[72:])]
            nodes[node] = dict(prediction=CLASSES[int(row["prediction"])], metrics=stats)
    if not nodes:
        raise ValueError(f"Group {group} not found")
    return dict(sorted(nodes.items()))


def render(nodes):
    lines = [
        "Network observations over 96 samples. Each metric shows the overall mean "
        "then four consecutive 24-sample means. Only the first link is shown per node."
    ]
    for node, obs in nodes.items():
        lines.append(f"Node {node}. Classifier suggests {obs['prediction']}.")
        for name in FIELDS.values():
            values = obs["metrics"][name]
            unit = " raw units" if "delay" in name else "%"
            quarters = ", ".join(f"{x:g}" for x in values[1:])
            lines.append(f"{name} averaged {values[0]:g}{unit} ({quarters}).")
    loss = max(nodes, key=lambda n: nodes[n]["metrics"]["node loss"][0])
    delay = max(nodes, key=lambda n: nodes[n]["metrics"]["link delay proxy"][0])
    lines += [
        f"Compare node {loss} (highest mean node loss) with node {delay} (highest mean "
        "link delay). Report both, with one exact mean each. For each node compare the "
        "third and fourth quarters. Say whether node loss and link delay moved together.",
        "Choose one diagnosis from " + ", ".join(CLASSES) + ", unclassified.",
        "Write a concise English handover for a network operator in under 120 words. "
        "Include a tentative diagnosis, measured evidence, uncertainty and next actions. "
        "Treat predictions as hypotheses. Compare the changes "
        "in loss and delay. Cite exact measurements with node IDs. Distinguish link and "
        "node metrics. Avoid guessing causes, connectivity, time units, bandwidth or attacks. "
        "Explain what the observed differences do not establish. Recommend checks first, "
        "then one reversible mitigation with a specific rollback condition. No commands."
    ]
    return "\n".join(lines)


def focus_nodes(nodes):
    def peak(field):
        return max(nodes, key=lambda n: nodes[n]["metrics"][field][0])
    return peak("link delay proxy"), peak("node loss")


def render_compact(nodes):
    """Experimental prompt-only baseline. The model must still transcribe all values."""

    def change(values, unit=""):
        before, after = values[-2:]
        direction = "up" if after > before else "down" if after < before else "flat"
        return f"{before:g}{unit} to {after:g}{unit} ({direction})"

    delay, loss = focus_nodes(nodes)
    lines = [
        "Write one English incident report of 85 to 115 words. Plain prose only. "
        "No headings, lists, repeated IDs, timestamps, preamble or closing note.",
        "The window has 96 samples. Q3 and Q4 are the last two blocks of 24 samples. "
        "Delay is a proxy for one observed link, in raw units. No topology is known.",
        "Classifier hypotheses: " + ", ".join(
            f"node {n} {obs['prediction']}" for n, obs in nodes.items()),
        f"Highest mean link delay: node {delay}. Highest mean node loss: node {loss}.",
    ]
    for n in dict.fromkeys((delay, loss)):
        m = nodes[n]["metrics"]
        plr, latency = m["node loss"], m["link delay proxy"]
        lines.append(
            f"Node {n}. Mean node loss {plr[0]:g}%, Q3 to Q4: {change(plr, '%')}. "
            f"Mean link delay {latency[0]:g}, Q3 to Q4: {change(latency)}."
        )
    lines.append(
        "Give a tentative diagnosis or say unclassified. Cite both peak averages. "
        "Describe the Q3 to Q4 changes in loss and delay for each focus node separately, "
        "using the exact endpoints. Do not generalize across nodes or assert an unverified "
        "cause. Identify what to check, a reversible action if confirmed, and a measurable "
        "condition for reverting it. Do not issue commands."
    )
    return "\n".join(lines)


def observations(nodes):
    """Keep whole-window rankings separate from the two quarter means."""
    delay, loss = focus_nodes(nodes)
    lines = []

    def trend(metric, values, unit=""):
        q3, q4 = values[3], values[4]
        if q3 == q4:
            return f"{metric} stayed at {q3:g}{unit}"
        verb = "rose" if q4 > q3 else "fell"
        return f"{metric} {verb} from {q3:g}{unit} to {q4:g}{unit}"

    for n in dict.fromkeys((delay, loss)):
        m = nodes[n]["metrics"]
        plr, latency = m["node loss"], m["link delay proxy"]
        means = []
        if n == delay:
            means.append(f"mean link delay ({latency[0]:g} raw units)")
        if n == loss:
            means.append(f"mean node loss ({plr[0]:g}%)")
        lines.append(f"Node {n} recorded the highest " + " and ".join(means) + ".")
        lines.append(f"From Q3 to Q4, {trend('node loss', plr, '%')} "
                     f"and {trend('link delay', latency)}.")
    return " ".join(lines)


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "enum": [*CLASSES, "unclassified"]},
        "check": {"type": "string"},
        "action": {"type": "string"},
        "rollback": {"type": "string"},
    },
    "required": ["diagnosis", "check", "action", "rollback"],
    "additionalProperties": False,
}


def render_grounded(nodes, structured=False):
    guesses = ", ".join(f"node {n} {obs['prediction']}" for n, obs in nodes.items())
    if structured:
        instruction = (
            "Choose one tentative diagnosis. Fill the remaining fields with one short English "
            "sentence each, at most 14 words per field. For check, name a specific counter to "
            "inspect. For action, give a reversible step only if confirmed. For rollback, name "
            "a measurable condition that would trigger reversal. No observations, speculative "
            "causes, commands or invented thresholds. Use this JSON schema: " + json.dumps(PLAN_SCHEMA)
        )
    else:
        instruction = (
            "Write only the follow-up in 40 to 55 English words. No title, lists or numbers. "
            "Do not repeat the measurements. Give a tentative diagnosis and explain one limitation. "
            "Specify a counter to inspect, a reversible action only if confirmed, and a concrete "
            "trigger to roll it back. Use plain sentences. Do not issue commands."
        )
    return "\n".join([
        "An operator already has the following measurements. Delay represents only one "
        "observed link per node. Q3 and Q4 are the final two quarters of the sample window.",
        observations(nodes),
        "Classifier hypotheses only: " + guesses + ".",
        instruction,
    ])


def assemble_plan(facts, response):
    plan = json.loads(response)
    if (not isinstance(plan, dict) or set(plan) != set(PLAN_SCHEMA["required"]) or
            plan["diagnosis"] not in PLAN_SCHEMA["properties"]["diagnosis"]["enum"] or
            not all(isinstance(value, str) and value.strip() for value in plan.values())):
        raise ValueError("Invalid plan from Ollama")
    diagnosis = plan["diagnosis"].replace("_", " ")
    actions = " ".join(plan[k].strip().rstrip(".") + "." for k in ("check", "action", "rollback"))
    return (f"Tentative diagnosis: {diagnosis}. {facts} Only one link per node was observed."
            f"\n\n{actions}")


def plan_review_flags(response):
    """No operational percentage thresholds are provided to the planner."""
    plan = json.loads(response)
    return [f"unverified_percentage:{field}" for field in ("check", "action", "rollback")
            if re.search(r"\d\s*(?:%|percent\b)", plan[field], re.IGNORECASE)]


def render_sample(sample, style="full", numeric=None):
    """Keep the classifier output and requested report format fixed across variants."""
    data = dict(sample)
    if style == "no_semantic":
        if not numeric:
            raise ValueError("Missing numerical evidence")
        data["evidence"] = {"feature_means": numeric}
    elif style not in ("full", "no_cot"):
        raise ValueError(style)
    if style != "no_cot":
        data["task"] += (" Before answering, assess the evidence, check alternatives, "
                         "then select a diagnosis and a suitable action.")
    data["task"] += " Return only a concise English incident report in at most 120 words."
    return json.dumps(data, allow_nan=False)


def generate(prompt, model, schema=None):
    conn = HTTPConnection("127.0.0.1", 11434, timeout=300)
    options = dict(temperature=0, seed=42, num_ctx=4096, num_predict=400)
    payload = dict(prompt=prompt, model=model, stream=True, keep_alive="20s", options=options)
    if schema is not None:
        payload["format"] = schema
    try:
        conn.request("POST", "/api/generate", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama HTTP {response.status}")
        data, chunks = {}, []
        for line in response:
            if line.strip():
                data = json.loads(line)
                chunks.append(data.get("response", ""))
        data["response"] = "".join(chunks)
        if not data.get("done") or not data.get("response", "").strip() or data.get("done_reason") == "length":
            raise RuntimeError("Incomplete generation")
        return dict(model=data["model"], options=options, report=data["response"].strip())
    finally:
        conn.close()


def run(root, group, model=None, style="original"):
    nodes = evidence(root, group)
    if style in ("structured", "grounded"):
        prompt = render_grounded(nodes, structured=(style == "structured"))
    else:
        prompt = {"original": render, "compact": render_compact}[style](nodes)
    result = dict(group=group, nodes=nodes, prompt=prompt, style=style)
    if style in ("structured", "grounded"):
        result["observations"] = observations(nodes)
    if model:
        result.update(generate(prompt, model, PLAN_SCHEMA if style == "structured" else None))
        if style == "structured":
            result["model_response"] = result["report"]
            result["report"] = assemble_plan(result["observations"], result["model_response"])
            result["review_flags"] = plan_review_flags(result["model_response"])
        elif style == "grounded":
            result["model_response"] = result["report"]
            result["report"] = result["observations"] + "\n\n" + result["model_response"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--group", default="congest_1046")
    p.add_argument("--style", choices=("original", "compact", "grounded", "structured"), default="original",
                   help="structured computes KPI trends and requests an Ollama JSON plan")
    p.add_argument("--ollama", help="Optional local model tag. No HTTP call if omitted.")
    p.add_argument("--output", type=Path, help="New JSON file; never overwrites.")
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Choose a new output path")
    result = run(args.root, args.group, args.ollama, args.style)
    if result.get("review_flags"):
        print("Human review required. " + ", ".join(result["review_flags"]), file=sys.stderr)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
            out.write("\n")
    print(result.get("report", result["prompt"]))
