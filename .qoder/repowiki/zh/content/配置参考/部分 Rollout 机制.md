
# 部分 Rollout 机制

<cite>
**本文档中引用的文件**
- [buffer.py](file://slime/ray/buffer.py)
- [over_sampling_filters.py](file://slime/rollout/filter_hub/over_sampling_filters.py)
- [dynamic_sampling_filters.py](file://slime/rollout/filter_hub/dynamic_sampling_filters.py)
- [rollout.py](file://slime/ray/rollout.py)
</cite>

## 目录
1. [引言](#引言)
2. [核心参数语义解析](#核心参数语义解析)
3. [缓冲区管理与采样流程](#缓冲区管理与采样流程)
4. [过采样过滤机制](#过采样过滤机制)
5. [动态采样过滤策略](#动态采样过滤策略)
6. [主动中断与智能回收机制](#主动中断与智能回收机制)
7. [典型应用场景配置建议](#典型应用场景配置建议)
8. [结论](#结论)

## 引言
部分 Rollout（Partial Rollout）机制是一种用于优化长响应生成场景下强化学习训练效率的技术。该机制通过在推理阶段提前中断低质量或高重复性的样本生成过程，实现计算资源的高效利用。本文档深入解析其核心参数设计、缓冲区管理逻辑及协同工作机制，阐明如何通过参数组合实现智能采样与资源回收。

## 核心参数语义解析

### `--partial-rollout` 开关的语义与价值
`--partial-rollout` 是启用部分 Rollout 机制的核心开关。当开启时，系统允许在生成过程中对响应进行阶段性评估，并根据预设条件决定是否提前终止生成任务。这一机制在处理长文本生成任务（如数学证明、代码生成）时具有显著价值：它避免了将大量计算资源浪费在明显偏离目标路径的无效序列上，从而提升单位算力下的有效样本产出率。

**Section sources**
- [buffer.py](file://slime/ray/buffer.py#L204-L253)

### `over-sampling-batch-size` 作为采样粒度基准的作用原理
`over-sampling-batch-size` 参数定义了每次从数据集中批量获取提示（prompt）的数量，是整个采样流程的基本粒度单位。该参数直接影响缓冲区填充节奏和模型推理批次大小。较大的值可提高吞吐量但增加内存压力；较小的值则有利于更细粒度的控制和更快的反馈循环。此参数为后续过采样和动态过滤提供了基础操作单元。

**Section sources**
- [buffer.py](file://slime/ray/buffer.py#L115-L156)

## 缓冲区管理与采样流程

### 缓冲区结构与生命周期
缓冲区（Buffer）以组（group）的形式存储样本，每组包含 `n_samples_per_prompt` 个由同一提示生成的候选响应。缓冲区支持从外部数据集加载提示，并通过 `get_samples` 方法按需提供样本供生成使用。生成完成后的样本经 `add_samples` 方法重新注入缓冲区，形成闭环。

```mermaid
flowchart TD
Start([开始]) --> GetSamples["获取样本 get_samples"]
GetSamples --> FromBuffer{"缓冲区有数据?"}
FromBuffer --> |是| UseBuffer["使用缓冲区样本"]
FromBuffer --> |否| FromDataset["从数据集加载新提示"]
FromDataset --> CreateGroups["创建样本组"]
CreateGroups --> ProvideSamples["提供样本给生成器"]
ProvideSamples --> Generate["执行生成 generate"]
Generate --> AddBack["添加回缓冲区 add_samples"]
AddBack --> End([结束])
```

**Diagram sources**
- [buffer.py](file://slime/ray/buffer.py#L115-L156)
- [buffer.py](file://slime/ray/buffer.py#L165-L175)

### 样本获取与注入流程
样本获取流程优先从现有缓冲区中提取（通过 `buffer_filter` 函数），若数量不足则从全局数据集中补充。生成完成后，样本被转换为训练数据格式并存入训练池（train_data_pool），同时原始样本可选择性地保存用于调试。此流程确保了高质量样本的持续复用与新样本的有序引入。

**Section sources**
- [buffer.py](file://slime/ray/buffer.py#L158-L163)
- [buffer.py](file://slime/ray/buffer.py#L255-L264)

## 过采样过滤机制

### `over-sampling-filter-path` 与 `over-sampling-filter-input-size` 协同工作流程
`over-sampling-filter-path` 指定一个过滤函数（如 `sort_by_reward_std`），用于对候选样本组进行排序或筛选。`over-sampling-filter-input-size` 则控制送入该过滤器的输入样本数量。二者协同工作：系统首先从缓冲区取出指定数量的样本组，然后调用用户定义的过滤函数对其进行重排序或选择，最终返回最优子集用于训练。这种机制实现了基于奖励不确定性的主动学习策略。

```mermaid
classDiagram
class sort_by_reward_std {
+args : Args
+samples : list[list[Sample]]
+kwargs : dict
+return : list[list[Sample]]
+功能 : 按组内奖励标准差降序排列样本组
}
class Buffer {
-buffer_filter : function
-args : Args
-buffer : list[list[Sample]]
+_get_samples_from_buffer(num_samples) : list[list[Sample]]
+add_samples(samples) : void
}
Buffer --> sort_by_reward_std : 使用
```

**Diagram sources**
- [over_sampling_filters.py](file://slime/rollout/filter_hub/over_sampling_filters.py#L7-L15)
- [buffer.py](file://slime/ray/buffer.py#L37)

## 动态采样过滤策略

### `dynamic-sampling-filter-path` 实现 DAPO 类似策略
`dynamic-sampling-filter-path` 允许指定一个动态过滤函数（如 `check_reward_nonzero_std`），该函数在运行时评估样本组的质量。例如，`check_reward_nonzero_std` 会检查一组样本的奖励标准差是否大于零，仅保留存在显著差异的样本组。这种机制模拟了 DAPO（Direct Alignment via Policy Optimization）中的思想——只对具有探索价值的多样化响应进行优化，从而避免模型陷入单一模式坍塌。

```mer