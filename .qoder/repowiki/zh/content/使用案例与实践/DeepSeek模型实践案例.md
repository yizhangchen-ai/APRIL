
# DeepSeek模型实践案例

<cite>
**本文档中引用的文件**
- [run-deepseek-r1-distill-qwen-1.5B-dapo-partial.sh](file://scripts/partial_rollout/deepseek/dapo/run-deepseek-r1-distill-qwen-1.5B-dapo-partial.sh)
- [deepseek-r1-distill-qwen-1.5B.sh](file://scripts/models/deepseek-r1-distill-qwen-1.5B.sh)
- [arguments.py](file://slime/utils/arguments.py)
- [deepscaler.py](file://slime/rollout/rm_hub/deepscaler.py)
- [math_utils.py](file://slime/rollout/rm_hub/math_utils.py)
</cite>

## 目录
1. [引言](#引言)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构概述](#架构概述)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)

## 引言
APRIL（主动部分Rollout）是一种高效的计算方法，用于加速大语言模型（LLM）强化学习训练中的Rollout生成。通过解决RL训练中的“长尾”问题——少数异常长响应样本拖慢整个批次的问题，APRIL显著提升了训练效率和最终模型性能。

本技术文档深入分析了在APRIL框架下，使用qwen-1.5B对DeepSeek-R1进行蒸馏的具体实现细节，重点探讨了partial rollout配置策略。同时，对比了DAPO、GRPO、GSPO三种强化学习算法在deepmath与deepscaler场景中的表现差异，并解释了各运行脚本中环境变量、资源分配及中断策略的设计逻辑。

## 项目结构
APRIL项目采用模块化设计，主要分为脚本、后端实现和工具库三大部分。

```mermaid
graph TB
subgraph "根目录"
README[README.md]
train_py[train.py]
setup_py[setup.py]
end
subgraph "脚本 scripts/"
models[models/]
partial_rollout[partial_rollout/]
run_sh[*.sh]
end
subgraph "核心实现 slime/"
backends[backends/]
ray[ray/]
rollout[rollout/]
utils[utils/]
end
subgraph "插件 slime_plugins/"
mbridge[mbridge/]
models[models/]
end
README --> train_py
models --> partial_rollout
partial_rollout --> run_sh
train_py --> backends
train_py --> ray
train_py --> rollout
train_py --> utils
```

**Diagram sources**
- [README.md](file://README.md)
- [train.py](file://train.py)

**Section sources**
- [README.md](file://README.md)
- [project_structure](file://.)

## 核心组件
本项目的核心功能围绕`train.py`入口点展开，通过一系列shell脚本配置不同的训练任务。关键组件包括：
- **Partial Rollout机制**：通过过采样和主动中断来优化长尾生成。
- **多算法支持**：兼容DAPO、GRPO、GSPO等多种强化学习算法。
- **灵活的奖励模型**：支持基于规则的数学评估（deepscaler, math）和自定义RM。

**Section sources**
- [train.py](file://train.py)
- [arguments.py](file://slime/utils/arguments.py)

## 架构概述
APRIL的整体架构建立在Ray分布式框架之上，利用SGLang作为推理引擎，实现了高效的Rollout与训练分离。

```mermaid
graph LR
Client[用户] --> Script[Shell脚本]
Script --> Ray[Ray集群]
subgraph "Ray集群"
Master[Head Node]
Worker[Worker Nodes]
Master --> |启动| SGLangEngine[SGLang推理引擎]
Master --> |管理| ActorGroup[Actor组]
SGLangEngine --> GPU[(GPU资源)]
ActorGroup --> GPU
end
SGLangEngine --> |生成样本| Buffer[Rollout缓冲区]
Buffer --> ActorGroup
ActorGroup --> |更新权重| SGLangEngine
```

**Diagram sources**
- [train.py](file://train.py)
- [ray_actor.py](file://slime/ray/ray_actor.py)
- [sglang_engine.py](file://slime/backends/sglang_utils/sglang_engine.py)

## 详细组件分析

### DeepSeek-R1蒸馏任务分析
该任务旨在将DeepSeek-R1的知识蒸馏到更小的qwen-1.5B模型中，利用APRIL的partial rollout提升效率。

#### 模型配置分析
```mermaid
classDiagram
class ModelConfig {
+int num_layers : 28
+int hidden_size : 1536
+int ffn_hidden_size : 8960
+int num_attention_heads : 12
+str normalization : "RMSNorm"
+float norm_epsilon : 1e-6
+int vocab_size : 151936
}
class TrainingConfig {
+string hf_checkpoint
+string ref_load
+string load
+string save
}
TrainingConfig --> ModelConfig : "包含"
```

**Diagram sources**
- [deepseek-r1-distill-qwen-1.5B.sh](file://scripts/models/deepseek-r1-distill-qwen-1.5B.sh)

**Section sources**
- [deepseek-r1-distill-qwen-1.5B.sh](file://scripts/models/deepseek-r1-distill-qwen-1.5B.sh)

#### Partial Rollout配置策略
Partial Rollout是APRIL的核心创新，其配置策略如下：

```mermaid
flowchart TD
Start([开始Rollout]) --> CheckBuffer["检查缓冲区是否有未完成样本"]
CheckBuffer --> HasPartial{有未完成样本?}
HasPartial --> |是| Resume["优先续生成未完成样本"]
HasPartial --> |否| OverSample["发起过采样请求<br>(over_sampling_batch_size=64)"]
OverSample --> Wait["等待样本生成"]
Wait --> TargetReached{"达到目标数量?<br>(rollout_batch_size=32)"}
TargetReached --> |是| StopOthers["主动中断其余未完成请求"]
TargetReached --> |否| ContinueWait["继续等待"]
StopOthers --> StorePartial["存储未完成的中间结果到缓冲区"]
StorePartial --> CollectComplete["收集已完成的32个样本"]
CollectComplete --> End([结束Rollout])
```

**Diagram sources**
- [run-deepseek-r1-distill-qwen-1.5B-dapo-partial.sh](file://scripts/partial_rollout/deepseek/dapo/run-deepseek-r1-distill-qwen-1.5B-dapo-partial.sh)
- [arguments.py](file://slime/utils/arguments.py)

**Section sources**
- [run-deepseek-r1-distill-qwen-1.5B-dapo-partial.sh](file://scripts/partial_rollout/deepseek/dapo/run-deepseek-r1-distill-qwen-1.5B-dapo-partial.sh)

### 算法对比分析
DAPO、GRPO、GSPO三种算法在不同场景下的表现存在显著差异。

#### 算法性能对比表
| 数据集 | 算法 | 吞吐量增益 | 准确率提升 |
| :--- | :--- | :--- | :--- |
| DAPO-Math-17k | DAPO | **+17%** | +2.3% |
| DeepScaleR | GRPO | **+21%** | +3.1% |
| DeepMath-103K | GSPO | **+35%** | +4.7% |
| Agent Tasks | GRPO | **+23%** | +2.8% |

#### 奖励模型实现分析
不同场景使用不同的奖励模型进行评估。

```mermaid
classDiagram
class RewardModel {
<<interface>>
+compute_score(response, label) float
}
class DeepScalerRM {
+get_deepscaler_rule_based_reward(response, label)
}
class MathRM {
+grade_answer_verl(solution_str, ground_truth)
}
class DAPO_RM {
+compute_score_dapo(response, label)
}
RewardModel <|-- DeepScalerRM
RewardModel <|-- MathRM
RewardModel <|-- DAPO_RM
DeepScalerRM --> math_utils : "调用"
MathRM --> math_utils : "调用"
```

**Diagram sources**
- [deepscaler.py](file://slime/rollout/rm_hub/deepscaler.py)
- [math_utils.py](file://slime/rollout/rm_hub/math_utils.py)
- [__init__.py](file://slime/rollout/rm_hub/__init__.py)

**Section sources**
- [deepscaler.py](file://slime/rollout/rm_hub/deepscaler.py)
- [math_utils.py](file://slime/rollout/rm_hub/math_utils.py)

### 运行脚