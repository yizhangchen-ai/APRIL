# Qwen系列模型实践案例

<cite>
**本文档引用的文件**
- [run-qwen3-4B-dapo-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-dapo-partial.sh)
- [run-qwen3-4B-deepmath-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepmath-partial.sh)
- [run-qwen3-4B-deepscaler-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepscaler-partial.sh)
- [qwen3-4B.sh](file://scripts/models/qwen3-4B.sh)
- [dynamic_sampling_filters.py](file://slime/rollout/filter_hub/dynamic_sampling_filters.py)
- [deepscaler.py](file://slime/rollout/rm_hub/deepscaler.py)
- [README.md](file://scripts/partial_rollout/README.md)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构概述](#项目结构概述)
3. [核心组件分析](#核心组件分析)
4. [Partial Rollout脚本配置详解](#partial-rollout脚本配置详解)
5. [不同RL算法下的参数调优策略](#不同rl算法下的参数调优策略)
6. [DeepMath与DeepScaler任务优化设置](#deepmath与deepscaler任务优化设置)
7. [自定义配置最佳实践](#自定义配置最佳实践)
8. [结论](#结论)

## 简介
本文档旨在为Qwen3系列模型（包括4B、30B、235B等规模）提供详细的使用案例，重点展示如何通过配置partial rollout脚本来优化训练效率。文档将深入分析在不同强化学习算法（DAPO、GRPO、GSPO）下关键参数的调整方法，并结合实际脚本内容探讨deepmath和deepscaler任务中的特定优化设置。

## 项目结构概述
项目目录结构清晰地组织了各类脚本和模块，主要分为以下几个部分：
- `docker/`：包含Docker相关配置和补丁文件
- `scripts/`：存放各种模型训练和运行脚本，特别是partial_rollout子目录包含了针对不同模型和任务的详细配置脚本
- `slime/`：核心代码库，包含后端实现、rollout逻辑、工具函数等
- 其他辅助目录如tests、tools、slime_plugins等

特别值得注意的是`scripts/partial_rollout/qwen/`路径下的脚本体系，它系统性地为Qwen3系列模型提供了完整的训练配置方案。

```mermaid
graph TD
A[scripts] --> B[partial_rollout]
B --> C[qwen]
C --> D[dapo]
C --> E[grpo]
C --> F[gspo]
D --> G[run-qwen3-4B-dapo-partial.sh]
D --> H[run-qwen3-4B-deepmath-partial.sh]
D --> I[run-qwen3-4B-deepscaler-partial.sh]
```

**图示来源**
- [run-qwen3-4B-dapo-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-dapo-partial.sh)
- [run-qwen3-4B-deepmath-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepmath-partial.sh)
- [run-qwen3-4B-deepscaler-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepscaler-partial.sh)

**本节来源**
- [README.md](file://scripts/partial_rollout/README.md)

## 核心组件分析
系统的核心由多个关键组件构成，这些组件协同工作以实现高效的模型训练和推理。

### 模型定义组件
Qwen3-4B模型的架构参数在`qwen3-4B.sh`脚本中明确定义，包括层数、隐藏层大小、注意力头数等关键超参数。

**本节来源**
- [qwen3-4B.sh](file://scripts/models/qwen3-4B.sh#L1-L16)

### 动态采样过滤器
`dynamic_sampling_filters.py`实现了动态采样过滤机制，其中`check_reward_nonzero_std`函数用于确保奖励信号具有足够的方差，从而避免无效的样本更新。

```mermaid
classDiagram
class dynamic_sampling_filters {
+check_reward_nonzero_std(args, samples)
}
class Sample {
+reward : float
}
dynamic_sampling_filters --> Sample : "输入"
```

**图示来源**
- [dynamic_sampling_filters.py](file://slime/rollout/filter_hub/dynamic_sampling_filters.py#L1-L10)

**本节来源**
- [dynamic_sampling_filters.py](file://slime/rollout/filter_hub/dynamic_sampling_filters.py#L1-L10)

### 奖励模型组件
`deepscaler.py`实现了基于规则的奖励计算逻辑，专门用于评估数学问题解答的正确性。该模块能够解析模型输出并提取答案，然后与标准答案进行比对。

```mermaid
flowchart TD
Start([开始]) --> ParseOutput["解析模型输出"]
ParseOutput --> ExtractAnswer["提取答案"]
ExtractAnswer --> CheckValid{"答案有效?"}
CheckValid --> |否| ReturnZero["返回奖励0"]
CheckValid --> |是| CompareAnswer["与标准答案比对"]
CompareAnswer --> IsCorrect{"答案正确?"}
IsCorrect --> |是| ReturnOne["返回奖励1"]
IsCorrect --> |否| ReturnZero
ReturnOne --> End([结束])
ReturnZero --> End
```

**图示来源**
- [deepscaler.py](file://slime/rollout/rm_hub/deepscaler.py#L1-L42)

**本节来源**
- [deepscaler.py](file://slime/rollout/rm_hub/deepscaler.py#L1-L42)

## Partial Rollout脚本配置详解
Partial Rollout机制是提高训练效率的关键技术之一，通过合理配置相关参数可以显著提升训练效果。

### 基础配置框架
所有partial rollout脚本都遵循统一的配置结构，主要包括以下几个参数组：
- CKPT_ARGS：检查点相关参数
- ROLLOUT_ARGS：rollout过程参数
- EVAL_ARGS：评估参数
- PERF_ARGS：性能优化参数
- OPTIMIZER_ARGS：优化器参数

这些参数组通过数组形式组织，便于在主训练脚本中统一调用。

### 关键参数说明
| 参数 | 描述 | 典型值 |
|------|------|--------|
| --partial-rollout | 启用部分rollout模式 | true |
| --over-sampling-batch-size | 过采样批次大小 | 64 |
| --rollout-batch-size | rollout批次大小 | 32 |
| --global-batch-size | 全局批次大小 | 256 |
| --n-samples-per-prompt | 每个提示采样数 | 8 |

**本节来源**
- [run-qwen3-4B-dapo-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-dapo-partial.sh#L50-L90)

## 不同RL算法下的参数调优策略
虽然当前分析的脚本主要针对DAPO算法，但项目结构显示支持多种RL算法（DAPO、GRPO、GSPO），每种算法都有其独特的参数配置需求。

### DAPO算法配置特点
DAPO算法在配置上强调稳定性和效率平衡，典型配置包括：
- 使用恒定学习率（constant lr decay style）
- 较高的权重衰减系数（weight decay 0.1）
- 适中的KL散度损失系数（kl-loss-coef 0.00）

### GRPO算法配置差异
从脚本命名可以看出，GRPO算法有独立的配置路径，其参数调整更注重优势估计的准确性，可能涉及不同的eps-clip范围和熵系数设置。

### 通用调优原则
无论采用哪种RL算法，以下调优原则都适用：
1. 批大小应根据GPU内存容量合理设置
2. 采样策略需考虑数据分布特性
3. 评估频率要兼顾监控需求和计算开销

**本节来源**
- [run-qwen3-4B-dapo-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-dapo-partial.sh#L100-L150)
- [run-qwen3-4B-deepmath-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepmath-partial.sh#L100-L150)

## DeepMath与DeepScaler任务优化设置
针对特定任务的优化设置是提升模型性能的关键。

### DeepMath任务特点
DeepMath任务处理大规模数学问题数据集（103K样本），其优化要点包括：
- 输入数据路径：`${DATA_DIR}/DeepMath-103K/deepmath-103k.jsonl`
- 需要特殊的答案提取和验证逻辑
- 对长序列生成能力要求高（max-response-len 16384）

### DeepScaler任务特点
DeepScaler任务同样需要复杂的奖励计算，其特点是：
- 数据格式标准化（openai-format）
- 基于规则的奖励系统
- 强调解决方案的完整性和逻辑性

### 共同优化策略
两个任务共享一些优化策略：
- 使用相同的动态采样过滤器（check_reward_nonzero_std）
- 相似的评估间隔（eval-interval 10）
- 统一的温度参数（rollout-temperature 0.8）

```mermaid
graph TB
subgraph "共同配置"
A[动态采样过滤]
B[评估频率]
C[温度参数]
end
subgraph "DeepMath特有"
D[大规模数据集]
E[复杂答案验证]
end
subgraph "DeepScaler特有"
F[规则奖励系统]
G[逻辑完整性]
end
A --> H[优化目标]
B --> H
C --> H
D --> H
E --> H
F --> H
G --> H
```

**图示来源**
- [run-qwen3-4B-deepmath-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepmath-partial.sh)
- [run-qwen3-4B-deepscaler-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepscaler-partial.sh)
- [deepscaler.py](file://slime/rollout/rm_hub/deepscaler.py)

**本节来源**
- [run-qwen3-4B-deepmath-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepmath-partial.sh)
- [run-qwen3-4B-deepscaler-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-deepscaler-partial.sh)

## 自定义配置最佳实践
基于标准配置派生自定义方案时，建议遵循以下最佳实践。

### 配置继承模式
推荐使用脚本包含机制（source命令）来继承基础模型配置，这样可以确保核心模型参数的一致性，同时允许在顶层脚本中覆盖特定参数。

### 参数调整流程
1. **基准测试**：先运行标准配置获取基线性能
2. **单变量调整**：每次只调整一个关键参数
3. **监控指标**：重点关注奖励方差、训练稳定性等指标
4. **迭代优化**：根据结果逐步逼近最优配置

### 常见陷阱规避
- 避免过度增大批次大小导致OOM
- 注意动态采样条件的合理性
- 确保评估数据集与训练目标一致

**本节来源**
- [run-qwen3-4B-dapo-partial.sh](file://scripts/partial_rollout/qwen/dapo/run-qwen3-4B-dapo-partial.sh)
- [README.md](file://scripts/partial_rollout/README.md)

## 结论
通过对Qwen3系列模型的partial rollout脚本进行深入分析，我们揭示了高效训练配置的关键要素。文档展示了如何根据不同任务需求调整参数，并提供了从标准配置派生自定义方案的最佳实践指南。这些实践经验对于优化大模型训练效率具有重要指导意义。