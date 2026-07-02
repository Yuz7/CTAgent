# Clinical Trial Sample Size Agent

一个面向临床试验设计与样本量估算的智能 Agent。用户可以用自然语言描述疾病、药物/干预、终点或设计目标，Agent 会结合 LLM 与 ClinicalTrials.gov 信息，提取试验设计参数，并调用 R 包完成样本量计算。

## 功能简介

该 Agent 的核心流程：

1. **解析用户输入**：通过 OpenAI-compatible LLM 提取疾病、药物、终点、endpoint type、phase、study design 等字段。
2. **补全试验设计信息**：当用户输入缺少 `phase`、`trial_objective`、`endpoint`、`endpoint_type`、`study_design` 时，自动从 ClinicalTrials.gov 抓取相关研究信息，并让 LLM 基于证据补全。
3. **提取样本量参数证据**：尝试从 ClinicalTrials.gov 结果中提取 `allocation_ratio`、`effect_size`、`dropout_rate`、`alpha`、`power`、`sidedness` 等证据。
4. **推荐缺失参数**：如果 continuous endpoint 缺少 `effect_size`/`delta`/`sigma`，且用户输入和 CT.gov 都没有可用证据，会让 LLM 给出保守推荐。
5. **选择样本量设计类型**：支持固定样本量设计、成组序贯设计、样本量重估/自适应设计等。
6. **调用 R 包计算样本量**：根据设计类型、endpoint type 和试验目标选择合适的 R 包方法。

## 支持的主要参数

| 参数 | 作用 |
|---|---|
| `phase` | 帮助判断试验阶段和设计强度，例如 Phase II/III。 |
| `trial_objective` | 试验目标，如 superiority、non-inferiority、equivalence。 |
| `endpoint` | 主要终点名称，如 HbA1c reduction、overall survival、response rate。 |
| `endpoint_type` | 终点统计类型，如 `continuous`、`binary`、`time_to_event`。 |
| `study_design` | 统计比较设计，如 superiority、non-inferiority、equivalence。 |
| `sample_size_design_type` | 样本量设计类型，如 `fixed_sample_size`、`group_sequential`、`sample_size_re_estimation`、`adaptive`。 |
| `alpha` | I 类错误率。 |
| `power` | 检验效能。 |
| `allocation_ratio` | treatment:control 分配比例。 |
| `effect_size` | 标准化效应量，如 Cohen's d。 |
| `delta` | continuous endpoint 的绝对差异。 |
| `sigma` | continuous endpoint 的标准差；当前 continuous endpoint 计算要求该值非空。 |
| `p_control` / `p_treatment` | binary endpoint 的对照组/治疗组事件率或应答率。 |
| `hazard_ratio` | time-to-event endpoint 的 HR。 |
| `dropout_rate` | 脱落率。 |

## 安装

### 1. 创建 Python 环境

```bash
cd /Users/yuz/Work/Projects/clinical_trial_agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 依赖：

- `openai`：调用 OpenAI-compatible LLM。
- `pyyaml`：读取 YAML 配置。
- `scipy`：保留的统计依赖。

### 2. 安装 R 与 R 包

Agent 通过 `Rscript` 调用 R 包进行样本量计算，请先安装 R，并确认命令行可访问：

```bash
Rscript --version
```

安装所需 R 包：

```r
install.packages(c("pwr", "gsDesign", "rpact"))
```

R 包用途：

| 样本量设计/场景 | R 包 | 方法 |
|---|---|---|
| 固定样本量 + superiority + continuous/binary | `pwr` | `pwr.t.test`、`pwr.2p.test` |
| 固定样本量 + time-to-event 或 NI/equivalence | `rpact` | `getSampleSizeMeans`、`getSampleSizeRates`、`getSampleSizeSurvival` |
| 成组序贯设计 | `gsDesign` | `gsDesign` |
| 样本量重估/自适应设计 | `rpact` | group-sequential/adaptive sample size functions |

## 配置

复制配置模板：

```bash
cp config.template.yaml config.yaml
```

推荐不要把真实 API key 写入仓库文件，优先使用环境变量：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

也可以在 `config.yaml` 中配置 OpenAI-compatible 服务：

```yaml
llm:
  api_key: null
  base_url: "https://api.openai.com/v1"
  model: "gpt-4o"
  temperature: 0.1
  max_tokens: 1024

defaults:
  alpha: 0.05
  power: 0.80
  allocation_ratio: 1.0
  dropout_rate: 0.10
  sided: "two-sided"

dry_run: false
log_level: "INFO"
```

## 使用方式

### 单次命令行运行

```bash
python main.py "Evaluate SGLT2 inhibitors for HbA1c reduction in Type 2 Diabetes"
```

指定配置文件：

```bash
python main.py \
  --config config.yaml \
  "Evaluate SGLT2 inhibitors for HbA1c reduction in Type 2 Diabetes"
```

更多示例：

```bash
python main.py "PD-1 inhibitor vs chemotherapy in NSCLC for overall survival"

python main.py "New antibiotic vs vancomycin for MRSA cure rate, non-inferiority margin 10%"

python main.py "Biosimilar adalimumab for rheumatoid arthritis, ACR20 at week 24"
```

### 交互模式

不传 query 时进入交互模式：

```bash
python main.py
```

交互命令：

```text
help          显示帮助
mode          查看当前模式
mode llm      切换到 LLM 解析模式
mode dry-run  切换到 dry-run 模式
quit          退出
```

### Python 调用

```python
from clinical_trial_agent.agent import ClinicalTrialAgent
from clinical_trial_agent.config import load_config

config = load_config(
    model="gpt-4o",
    base_url="https://api.openai.com/v1",
)

agent = ClinicalTrialAgent(config=config)
result = agent.run(
    "Evaluate SGLT2 inhibitors for HbA1c reduction in Type 2 Diabetes"
)

print(result)
```

## 结果展示

一次运行会输出五类信息：

1. **Header**：疾病、干预、治疗领域、解析方式、样本量设计类型。
2. **Parameter Table**：用于样本量计算的参数。
3. **Sample Size Result**：R 包返回的样本量结果。
4. **Assumptions**：参数来源、置信度、LLM/CT.gov 推理说明。
5. **Evidence / Recommendations**：ClinicalTrials.gov 证据与 LLM 推荐参数。

示例输出格式：

```text
╔══════════════════════════════════════════════════════════╗
║          Clinical Trial Sample Size Calculator           ║
╠══════════════════════════════════════════════════════════╣
║  Disease:      Type 2 Diabetes                          ║
║  Intervention: SGLT2 inhibitors                         ║
║  Ther. Area:   diabetes                                 ║
║  Parse Method: llm                                      ║
║  SS Design:    Fixed Sample Size                        ║
╚══════════════════════════════════════════════════════════╝

📊 Parameters
  Endpoint                              HbA1c reduction
  Endpoint Type                         continuous
  Study Design                          superiority
  Alpha                                 0.05
  Power                                 0.8
  Effect Size                           0.35
  Standard Deviation (σ)                1.2
  Dropout Rate                          0.1
  Allocation Ratio                      1.0

✅ Sample Size Result
  Status                                success
  Sample Size Design                    fixed_sample_size
  R Package                             pwr
  R Method                              pwr.t.test / pwr.2p.test
  N per Group                           130
  Total N                               260

📋 Assumptions:
   • Effect size source: LLM recommendation
   • Variability source: LLM recommendation
   • Confidence: low
   • Rationale: CT.gov enrichment and clinical planning assumptions were used.

🧪 CT.gov Parameter Evidence:
   • dropout_rate: 0.12 (medium, participant_flow)
   • allocation_ratio: 1.0 (medium, participant_flow)

🤖 LLM Parameter Recommendations:
   • effect_size: 0.35 (low) — Conservative standardized effect for HbA1c endpoint.
   • sigma: 1.2 (low) — Typical planning SD for HbA1c change when not specified.
```

实际数值会根据用户输入、ClinicalTrials.gov 证据、LLM 推荐和本地 R 包计算结果变化。

## ClinicalTrials.gov 证据说明

Agent 会尝试从 ClinicalTrials.gov 中提取：

| 参数 | 提取方式 | 注意 |
|---|---|---|
| `phase` | CT.gov structured protocol 信息 | 通常较可靠。 |
| `endpoint` | outcome measures | 优先 primary/efficacy endpoint。 |
| `endpoint_type` | outcome/result measure 文本与结果类型推断 | 目标是统计类型：continuous、binary、time_to_event。 |
| `allocation_ratio` | participant flow/arm 人数 | 代表历史实际比例，不一定是方案计划比例。 |
| `effect_size` | result analysis 中的 HR、OR、mean difference 等 | 代表历史观察效应，不一定是计划效应量。 |
| `dropout_rate` | started/completed 推断 | 代表历史实际脱落率。 |
| `alpha` / `power` | p-value threshold、CI/free text 等 | 可信度较低，通常只作为证据展示，不自动作为设计参数。 |

## 注意事项

- 本项目用于设计探索和样本量估算辅助，不能替代统计师的正式方案设计与 SAP 审核。
- CT.gov 的结果信息可能不完整；自动提取到的参数应视为证据或参考，而非最终方案假设。
- LLM 推荐的 `effect_size`、`sigma` 等是 planning assumptions，应在正式计算前由临床和统计团队确认。
- 如果本地没有安装 R 或对应 R 包，计算阶段会返回错误并提示需要安装的包。
