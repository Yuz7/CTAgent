# Clinical Trial Design Agent

一个面向临床试验设计、患者入排标准设计与样本量估算的智能 Agent。用户可以用自然语言描述疾病、药物/干预、终点、阶段或设计目标，Agent 会结合 LLM 与 ClinicalTrials.gov 信息，提取试验设计参数、生成 phase-specific eligibility criteria，并调用 R 包完成样本量计算。

## 功能简介

该 Agent 的核心流程：

1. **解析用户输入**：通过 OpenAI-compatible LLM 提取疾病、药物、终点、endpoint type、endpoint scope、phase、phase scope、study design 等字段。
2. **处理 phase 策略**：如果用户明确指定 Phase I/II/III，只输出对应阶段方案；如果用户没有指定 phase，但有非常明显的语义证据，例如 safety、tolerability、dose escalation、MTD 等，会倾向解释为早期安全性/剂量探索；否则默认输出 Phase I、Phase II、Phase III 三个阶段的方案。
3. **补全试验设计信息**：当用户输入缺少 `phase`、`trial_objective`、`endpoint`、`endpoint_type`、`study_design` 时，自动从 ClinicalTrials.gov 抓取相关研究信息，并让 LLM 基于证据补全。
4. **设计 eligibility criteria**：从 ClinicalTrials.gov 的 eligibility、population、age、sex、healthy volunteer、study population 等字段抽取证据，按 phase 分别总结推荐入组规则、排除规则、可变阈值和不建议泛化的 study-specific criteria。
5. **提取样本量参数证据**：尝试从 ClinicalTrials.gov 结果中提取 `allocation_ratio`、`effect_size`、`dropout_rate`、`alpha`、`power`、`sidedness` 等证据。
6. **推荐缺失参数**：如果 continuous endpoint 缺少 `effect_size`/`delta`/`sigma`，且用户输入和 CT.gov 都没有可用证据，会让 LLM 给出保守推荐。
7. **选择样本量设计类型**：支持固定样本量设计、成组序贯设计、样本量重估/自适应设计等。
8. **调用 R 包计算样本量**：根据设计类型、endpoint type 和试验目标选择合适的 R 包方法。

## 支持的主要参数

| 参数 | 作用 |
|---|---|
| `phase` | 帮助判断试验阶段和设计强度，例如 Phase II/III。 |
| `phase_scope` | phase 解释范围：`single_phase`、`all_phases`、`unclear`。未指定或不明确时默认覆盖 Phase I/II/III。 |
| `target_phases` | eligibility criteria 需要生成的目标阶段列表，默认 `["PHASE1", "PHASE2", "PHASE3"]`，不默认包含 Phase IV。 |
| `phase_confidence` / `phase_reason` | LLM 对 phase 判断的置信度和理由。 |
| `trial_objective` | 试验目标，如 superiority、non-inferiority、equivalence。 |
| `endpoint` | 主要终点名称，如 HbA1c reduction、overall survival、response rate。 |
| `endpoint_type` | 终点统计类型，如 `continuous`、`binary`、`time_to_event`。 |
| `endpoint_scope` | endpoint 范围：`specific_endpoint`、`multiple_endpoints`、`all_endpoints`、`unclear`。 |
| `endpoint_candidates` | 用户明确提出的 endpoint 列表，用于后续 eligibility evidence 的 endpoint 相关性过滤。 |
| `use_endpoint_filter` | 是否根据 endpoint 过滤 ClinicalTrials.gov eligibility 证据；Phase I 默认关闭，Phase II/III 在 endpoint 明确时启用。 |
| `endpoint_filter_keywords` | endpoint 匹配关键词，例如 overall survival 可包含 `overall survival`、`OS`。 |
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
conda create -n ctagent
conda activate ctagent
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
python main.py "SGLT2 inhibitor for Type 2 Diabetes, evaluate safety and tolerability"

python main.py "PD-1 inhibitor vs chemotherapy in NSCLC for overall survival"

python main.py "New antibiotic vs vancomycin for MRSA cure rate, non-inferiority margin 10%"

python main.py "Biosimilar adalimumab for rheumatoid arthritis, ACR20 at week 24"

python main.py "Trastuzumab in HER2-positive breast cancer, generate Phase II and Phase III eligibility criteria and sample size assumptions"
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

一次运行会输出六类信息：

1. **Header**：疾病、干预、治疗领域、解析方式、样本量设计类型。
2. **Parameter Table**：用于样本量计算的参数。
3. **Sample Size Result**：R 包返回的样本量结果。
4. **Patient Enrollment Criteria**：按 Phase I/II/III 或用户指定 phase 输出 eligibility criteria 设计。
5. **Assumptions**：参数来源、置信度、LLM/CT.gov 推理说明。
6. **Evidence / Recommendations**：ClinicalTrials.gov 证据与 LLM 推荐参数。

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

👥 Patient Enrollment Criteria

==============================
Phase I Patient Enrollment Criteria
==============================
Evidence used: n = 12
Endpoint filtering: disabled
Patient Enrollment Criteria
...

==============================
Phase II Patient Enrollment Criteria
==============================
Evidence used: n = 18
Endpoint filtering: enabled
Patient Enrollment Criteria
...

==============================
Phase III Patient Enrollment Criteria
==============================
Evidence used: n = 20
Endpoint filtering: enabled
Patient Enrollment Criteria
...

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

## Phase 与 Eligibility Criteria 设计逻辑

Agent 会把 phase 判断和 eligibility criteria 设计分开处理：

| 场景 | 行为 |
|---|---|
| 用户明确指定一个 phase | 只针对该 phase 抓取 CT.gov evidence，并输出对应阶段 eligibility criteria。 |
| 用户要求 all phases / full clinical development | 输出 Phase I、Phase II、Phase III 三个阶段的方案。 |
| 用户没有指定 phase，且没有明确证据 | 默认输出 Phase I、Phase II、Phase III 三个阶段的方案，避免把未指定 phase 过早压缩成单一阶段。 |
| 用户没有指定 phase，但明显描述安全性/耐受性/剂量探索 | LLM 会结合语义和 CT.gov evidence 倾向早期阶段解释；如果仍不确定，则保留三阶段输出。 |
| Phase I eligibility | endpoint 只作为上下文，不用 endpoint 过滤 CT.gov eligibility evidence，因为 Phase I 通常更关注安全性、剂量和可行性。 |
| Phase II/III eligibility | 如果用户明确给出 endpoint，会用 endpoint candidates 和关键词过滤更相关的 CT.gov 研究。 |

Eligibility criteria 的生成采用两级总结：

1. 先把 ClinicalTrials.gov 证据按 batch 总结，提取常见 target population、inclusion patterns、exclusion patterns、可变阈值和 study-specific criteria。
2. 再把 batch summaries 合成为最终报告，输出 `Recommended Inclusion Rules`、`Recommended Exclusion Rules`、`Variable / Inconsistent Criteria`、`Study-specific Criteria Not Recommended as General Rules` 和 `Evidence Basis`。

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
| eligibility criteria | protocol eligibilityModule、study population、age/sex/healthy volunteer 等字段 | 用于总结入排标准模式，不直接复制原文，也不视为最终入排标准。 |

## 注意事项

- 本项目用于设计探索和样本量估算辅助，不能替代统计师的正式方案设计与 SAP 审核。
- CT.gov 的结果信息可能不完整；自动提取到的参数应视为证据或参考，而非最终方案假设。
- Eligibility criteria 来自历史试验证据归纳，应作为 patient selection draft，由临床、医学和运营团队进一步审阅。
- 未指定 phase 时，Agent 会优先输出 Phase I/II/III 三阶段方案；只有在用户表达或证据非常明确时，才倾向单一阶段。
- LLM 推荐的 `effect_size`、`sigma` 等是 planning assumptions，应在正式计算前由临床和统计团队确认。
- 如果本地没有安装 R 或对应 R 包，计算阶段会返回错误并提示需要安装的包。
