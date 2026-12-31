# MSADM

**MSADM: Large Language Model (LLM) Assisted End-to-End Network Health Management Based on Multi-Scale Semanticization**.

In heterogeneous networks, the normal range of a metric can vary widely across devices, making a single alarm threshold unreliable. The paper uses unsupervised learning to adapt the scales of network measurements, then combines a semantic rule tree with attention to detect anomalies and describe the state of key metrics. A large language model uses these descriptions and the diagnosis to explain possible faults and suggest improvements to network operators.

[简体中文](README.zh-CN.md)

MSADM summarizes network measurements at multiple scales, classifies faults and intrusions, and uses a local language model to generate a network health report. This reconstruction uses revised data splits and approximates parts of the original semanticization pipeline. Results may differ from the paper.

## Installation

Use Python 3.10. Report generation also requires a local [Ollama](https://ollama.com/) instance with the selected model installed.

```bash
git clone https://github.com/CSUFUNLAB/MSADM.git
cd MSADM
python -m pip install -r requirements.txt -r requirements-eval.txt
```

## Data

- **Network faults** — The experiments use custom [ns-3](https://www.nsnam.org/) simulations. 
- **Intrusion detection** — [CSE-CIC-IDS2018 at UNB](https://www.unb.ca/cic/datasets/ids-2018.html) provides the source dataset. The recovered training pipeline expects a processed 79-feature archive. Its equivalence to the NF variant named in the paper is unverified.

Datasets and checkpoints are excluded. To run training, obtain the prepared files from the project maintainers through [GitHub Issues](https://github.com/CSUFUNLAB/MSADM/issues). Set `DATA` to the parent directory of the following files.

```text
ns3/temp/train9to12/<class>/*.csv
ns3/temp/val9to12/<class>/*.csv
IDS-2018/all_dataset.npz
IDS-2018/dataset.csv
```

NS-3 samples contain 96 time steps and 48 columns without a header. The IDS archive needs arrays named `data`, `label` and `attack_cat_examples`. The CSV header supplies feature names.

## Training and evaluation

Run either task independently. Each run saves the best checkpoint, split manifests, predictions and evaluation metrics in a new directory. Add `--smoke` for a one-epoch check or `--device cuda:0` for GPU training.

```bash
DATA=/path/to/data
python reproduce.py --root "$DATA" --task ns3 --output runs/ns3
python reproduce.py --root "$DATA" --task ids --output runs/ids
```

## Report generation

Use a trained checkpoint and a single sample to generate a report.

```bash
python reproduce.py --checkpoint runs/ns3 --predict "$DATA/ns3/temp/val9to12/out/out_97_9.csv" --ollama llama3:latest
```

For historical experiments, `replay.py` checks archived weights against saved predictions. The following group-level workflow uses archived NS-3 predictions in `ns3/results/MSADM/final_result/detailed_predictions.csv` and cached features in `ns3/temp/test_data/math/`. It requires a separate English reference file for scoring.

```bash
python generate.py --root "$DATA" --group congest_1046 --style structured --ollama llama3:latest --output report.json
python evaluate.py --input report.json --reference reference.json
python evaluate.py --input report.json --reference reference.json --bleu-audit
```

Provide `group`, `language` (`en`), `origin` and `reference` in the reference JSON. The first evaluation reports ROUGE and BLEU. The second verifies BLEU with SacreBLEU. Original expert references are unavailable.

## Ablation experiments (Figure 9)

Run from this repository, outside the historical data directory. Use new output directories. The first command trains both models, so you can skip the standalone training command above.

```bash
python ablation.py scaling --root "$DATA" --task ns3 --output runs/paired
python ablation.py reports --run runs/paired/full --models llama3:latest --reference refs/*.json --output runs/reports
```

- **Scaling.** The two runs share the seed and splits. The control disables the learned scaling mask while retaining train-only standardization. Use `--task ids` for intrusion detection or add `--smoke` for a short test. See `summary.csv` for detection and classification accuracy, recall and F1 (fractions).
- **Semanticization and CoT.** Use a new full run containing `means.npy` and `prompts.jsonl`. Provide one English reference per selected test sample in the format above. Set `group` to its exact test ID from `splits.json`, as a string. The archived group-level example uses different IDs. Only the selected samples are evaluated. Supply multiple local model tags after `--models` to compare models.

For each prediction, the full prompt uses semantic evidence and staged instructions. The two controls independently replace semantic evidence with feature means or remove the staged instructions. These are reconstructed prompts. References and IDs stay outside the model input. The output includes raw reports, per-sample scores and mean ROUGE-1/2/L F1 by model and variant (0–100).
