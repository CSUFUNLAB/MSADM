# MSADM

[English](README.md) | 简体中文

**MSADM：基于多尺度语义化的大语言模型辅助端到端网络健康管理**

异构网络中，不同设备上同一指标的正常取值范围可能相差很大，统一的告警阈值很难适用于所有设备。论文采用无监督学习自适应地划分指标尺度，再将语义规则树与注意力机制结合，在检测异常的同时描述关键指标的状态。大语言模型结合这些描述和诊断结果，向运维人员解释可能的故障并提出优化建议。

MSADM 汇总多个尺度的网络测量数据，对故障和入侵行为进行分类，并使用本地语言模型生成网络健康报告。本复现版本调整了数据集划分，部分语义化步骤采用近似实现，结果可能与论文有所差异。

## 安装

使用 Python 3.10。生成报告还需在本地运行 [Ollama](https://ollama.com/) 并安装所选模型。

```bash
git clone https://github.com/CSUFUNLAB/MSADM.git
cd MSADM
python -m pip install -r requirements.txt -r requirements-eval.txt
```

## 数据

- **网络故障** — 实验使用自定义的 [ns-3](https://www.nsnam.org/) 仿真场景。
- **入侵检测** — 原始数据可从[新不伦瑞克大学 CSE-CIC-IDS2018 数据集页面](https://www.unb.ca/cic/datasets/ids-2018.html)获取。恢复的训练流程使用预处理后的 79 维特征数据，尚未确认其与论文所用 NF 版本是否一致。

仓库不包含数据集和模型权重。训练前可通过 [GitHub Issues](https://github.com/CSUFUNLAB/MSADM/issues) 联系项目维护者获取已处理的文件。将 `DATA` 设为以下路径的公共根目录。

```text
ns3/temp/train9to12/<class>/*.csv
ns3/temp/val9to12/<class>/*.csv
IDS-2018/all_dataset.npz
IDS-2018/dataset.csv
```

每个 NS-3 样本包含 96 个时间步、48 列，无表头。IDS 压缩包需包含 `data`、`label` 和 `attack_cat_examples` 三个数组。特征名称从 CSV 表头读取。

## 训练与评估

两个任务可以独立运行。每次运行都会在新目录中保存最佳模型、数据划分清单、预测结果和评估指标。添加 `--smoke` 可快速试跑一轮，添加 `--device cuda:0` 可使用 GPU 训练。

```bash
DATA=/path/to/data
python reproduce.py --root "$DATA" --task ns3 --output runs/ns3
python reproduce.py --root "$DATA" --task ids --output runs/ids
```

## 报告生成

使用训练好的模型和单条样本生成报告。

```bash
python reproduce.py --checkpoint runs/ns3 --predict "$DATA/ns3/temp/val9to12/out/out_97_9.csv" --ollama llama3:latest
```

复核历史实验时，可用 `replay.py` 加载存档权重并核对预测结果。以下按场景生成报告的流程使用 `ns3/results/MSADM/final_result/detailed_predictions.csv` 中的历史预测和 `ns3/temp/test_data/math/` 下的缓存特征。评分时需另行提供英文参考文件。

```bash
python generate.py --root "$DATA" --group congest_1046 --style structured --ollama llama3:latest --output report.json
python evaluate.py --input report.json --reference reference.json
python evaluate.py --input report.json --reference reference.json --bleu-audit
```

参考 JSON 文件需包含 `group`、`language`（取值为 `en`）、`origin` 和 `reference`。第一条评估命令输出 ROUGE 和 BLEU，第二条使用 SacreBLEU 复核 BLEU。原始专家参考报告尚未找回。

## 消融实验（图 9）

在独立的代码目录中运行，避免旧数据目录中的同名脚本干扰 Python 导入。每次使用新的输出目录。第一条命令包含完整模型训练，无需重复运行上文的单独训练命令。

```bash
python ablation.py scaling --root "$DATA" --task ns3 --output runs/paired
python ablation.py reports --run runs/paired/full --models llama3:latest --reference refs/*.json --output runs/reports
```

- **数据缩放**。两次训练使用相同种子和数据划分。对照组关闭学习得到的缩放掩码，保留仅在训练集上拟合的标准化。用 `--task ids` 切换到入侵检测，添加 `--smoke` 可快速试跑。`summary.csv` 汇总检测和分类的准确率、召回率及 F1，取值为 0 到 1。
- **语义化和 CoT 提示**。读取新训练的完整模型目录中的 `means.npy` 和 `prompts.jsonl`。按上文格式为选中的每个测试样本各准备一份英文参考，`group` 填写 `splits.json` 中对应的测试 ID 字符串。历史场景级样例的 ID 不适用于此流程。仅评估提供了参考的样本。`--models` 后可列出多个本地模型标签。

完整组使用语义证据和分步分析指令。两组对照复用相同预测，分别用特征均值替代语义证据，或移除分步分析指令。提示词为重建版本。参考答案和样本 ID 均不传给模型。输出包括报告原文、逐样本分数，以及按模型和版本汇总的 ROUGE-1/2/L 平均 F1（0–100）。
