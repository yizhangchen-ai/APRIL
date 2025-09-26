# 缓冲区调度API

<cite>
**Referenced Files in This Document **  
- [buffer.py](file://slime/ray/buffer.py)
- [dynamic_sampling_filters.py](file://slime/rollout/filter_hub/dynamic_sampling_filters.py)
- [over_sampling_filters.py](file://slime/rollout/filter_hub/over_sampling_filters.py)
- [types.py](file://slime/utils/types.py)
- [data.py](file://slime/utils/data.py)
</cite>

## 目录
1. [引言](#引言)  
2. [核心组件分析](#核心组件分析)  
3. [缓冲区状态机与并发控制](#缓冲区状态机与并发控制)  
4. [智能样本筛选机制](#智能样本筛选机制)  
5. [使用示例与工作流](#使用示例与工作流)  
6. [性能优化与内存管理](#性能优化与内存管理)  
7. [结论](#结论)

## 引言

`PartialRolloutBuffer` 是一个用于强化学习训练中部分rollout数据管理的核心组件，设计用于高效处理从SGlang引擎异步接收的部分响应。该系统通过动态采样、过采样过滤和部分rollout回收等机制，实现高质量样本的智能筛选与长尾问题缓解。本文档全面解析其API设计与内部工作机制，涵盖缓冲区状态机转换、并发控制策略及高吞吐场景下的内存优化实践。

**Section sources**  
- [buffer.py](file://slime/ray/buffer.py#L27-L310)

## 核心组件分析

`PartialRolloutBuffer` 的核心是 `Buffer` 类，它在Ray分布式环境中作为远程Actor运行，负责协调生成、存储和提供训练样本。该类通过多个字段维护状态，并暴露一系列方法以支持完整的rollout生命周期管理。

### 主要字段

| 字段名 | 类型 | 说明 |
|-------|------|------|
| `args` | object | 配置参数对象，包含所有运行时设置 |
| `buffer` | list[list[Sample]] | 存储待处理样本组的主缓冲区 |
| `buffer_filter` | function | 控制如何从缓冲区提取样本的过滤函数 |
| `train_data_pool` / `eval_data_pool` | dict | 存放已完成rollout的训练/评估数据 |
| `dataset` | Dataset | 全局提示数据集（可选） |
| `generate_rollout` / `eval_generate_rollout` | function | 生成rollout数据的回调函数 |

### 关键方法

| 方法名 | 功能描述 |
|--------|---------|
| `__init__` | 初始化缓冲区及其依赖项 |
| `get_samples` | 获取指定数量的新样本或从缓冲区弹出旧样本 |
| `add_samples` | 将新生成的样本组添加到缓冲区 |
| `generate` | 触发rollout过程并收集结果 |
| `get_data` | 提取特定rollout ID的数据供训练使用 |
| `_convert_samples_to_train_data` | 将原始样本转换为训练就绪格式 |

```mermaid
classDiagram
class Buffer {
+args : object
+buffer : list[list[Sample]]
+buffer_filter : function
+train_data_pool : dict
+eval_data_pool : dict
+dataset : Dataset
+generate_rollout : function
+eval_generate_rollout : function
+__init__(args)
+get_samples(num_samples)
+add_samples(samples)
+generate(rollout_id, evaluation)
+get_data(rollout_id, evaluation)
+_convert_samples_to_train_data(samples)
}
class Sample {
+index : int
+prompt : str
+tokens : list[int]
+response : str
+response_length : int
+reward : float
+status : Status
+metadata : dict
+to_dict()
+from_dict(data)
}
class Dataset {
+origin_samples : list[Sample]
+samples : list[Sample]
+shuffle(epoch_id)
+__getitem__(idx)
+__len__()
}
Buffer --> Sample : "contains"
Buffer --> Dataset : "uses"
```

**Diagram sources**  
- [buffer.py](file://slime/ray/buffer.py#L27-L310)  
- [types.py](file://slime/utils/types.py#L8-L40)  
- [data.py](file://slime/utils/data.py#L22-L77)

**Section sources**  
- [buffer.py](file://slime/ray/buffer.py#L27-L310)

## 缓冲区状态机与并发控制

`PartialRolloutBuffer` 实现了一个隐式的状态机模型，通过字段状态组合表达不同的运行阶段：空闲、填充、锁定、释放。这些状态并非显式枚举，而是由内部逻辑动态决定。

### 状态转换条件

| 当前状态 | 触发事件 | 转换动作 | 新状态 |
|----------|----------|-----------|--------|
| 空闲 | `generate()` 调用 | 启动rollout任务 | 填充 |
| 填充 | SGlang引擎返回部分响应 | `add_samples()` 写入缓冲区 | 锁定（写入期间） |
| 锁定 | 写操作完成 | 释放锁 | 填充/空闲 |
| 填充 | 训练循环调用 `get_data()` | 从 `train_data_pool` 移除数据 | 释放 |
| 释放 | 数据被消费后 | 清理引用 | 空闲 |

### 并发控制策略

由于 `Buffer` 是一个Ray Actor，其方法调用本质上是串行化的，天然避免了竞态条件。每个方法调用都在同一个Actor线程中顺序执行，确保了对共享状态（如 `buffer`, `train_data_pool`）的安全访问。

- **写入安全**：`add_samples()` 方法保证原子性地将样本组追加至缓冲区。
- **读取安全**：`get_data()` 在获取数据后立即从池中删除，防止重复消费。
- **状态一致性**：`_set_data()` 和 `get_data()` 配对使用，确保每份数据仅被提取一次。

```mermaid
stateDiagram-v2
[*] --> Idle
Idle --> Filling : generate(rollout_id)
Filling --> Locked : add_samples()
Locked --> Filling : write_complete
Filling --> Releasing : get_data(rollout_id)
Releasing --> Idle : cleanup
```

**Diagram sources**  
- [buffer.py](file://slime/ray/buffer.py#L177-L195)  
- [buffer.py](file://slime/ray/buffer.py#L165-L175)  
- [buffer.py](file://slime/ray/buffer.py#L197-L202)

**Section sources**  
- [buffer.py](file://slime/ray/buffer.py#L177-L195)  
- [buffer.py](file://slime/ray/buffer.py#L165-L175)  
- [buffer.py](file://slime/ray/buffer.py#L197-L202)

## 智能样本筛选机制

系统通过外部可插拔的过滤器实现智能样本筛选，主要分为两类：动态采样过滤器与过采样过滤器。

### 动态采样过滤器

位于 `dynamic_sampling_filters.py` 中的 `check_reward_nonzero_std` 函数用于判断一组样本的奖励标准差是否大于零，从而筛选出具有多样性反馈的样本批次。

```python
def check_reward_nonzero_std(args, samples: list[Sample], **kwargs):
    rewards = [sample.reward for sample in samples]
    return torch.tensor(rewards, dtype=torch.float).std() > 0.0
```

此机制有助于缓解长尾分布问题，优先保留那些产生差异化输出的提示样本，提升训练稳定性。

### 过采样过滤器

位于 `over_sampling_filters.py` 中的 `sort_by_reward_std` 函数根据每组样本的奖励标准差进行降序排序，使高方差样本优先被训练循环消费。

```python
def sort_by_reward_std(args, samples: list[list[Sample]], **kwargs) -> list[list[Sample]]:
    samples_with_std = []
    for group in samples:
        rewards = [item.reward for item in group]
        std = torch.tensor(rewards, dtype=torch.float).std()
        samples_with_std.append((group, std))
    samples_with_std.sort(key=lambda x: x[1], reverse=True)
    return [item[0] for item in samples_with_std]
```

这种策略有效提升了模型探索能力，特别是在数学推理或代码生成等复杂任务中表现突出。

```mermaid
flowchart TD
A["输入样本组列表"] --> B["计算每组奖励标准差"]
B --> C["按标准差降序排序"]
C --> D["返回重排序后的样本组"]
style A fill:#f9f,stroke:#333
style D fill:#bbf,stroke:#333
```

**Diagram sources**  
- [dynamic_sampling_filters.py](file://slime/rollout/filter_hub/dynamic_sampling_filters.py#L6-L10)  
- [over_sampling_filters.py](file://slime/rollout/filter_hub/over_sampling_filters.py#L6-L16)

**Section sources**  
- [dynamic_sampling_filters.py](file://slime/rollout/filter_hub/dynamic_sampling_filters.py#L6-L10)  
- [over_sampling_filters.py](file://slime/rollout/filter_hub/over_sampling_filters.py#L6-L16)

## 使用示例与工作流

以下展示典型的工作流，说明如何从SGlang引擎接收部分响应并安全写入缓冲区，以及训练主循环如何批量提取高质量样本。

### 工作流序列图

```mermaid
sequenceDiagram
participant Trainer as "训练主循环"
participant Buffer as "PartialRolloutBuffer"
participant Engine as "SGlang引擎"
Trainer->>Buffer : generate(rollout_id=1)
Buffer->>Engine : 启动异步生成
loop 部分响应流式返回
Engine->>Buffer : add_samples(部分样本)
Buffer->>Buffer : 安全追加至buffer
end
Buffer->>Buffer : _set_data(完成数据)
Trainer->>Buffer : get_data(rollout_id=1)
Buffer-->>Trainer : 返回训练数据
Trainer->>Trainer : 开始PPO更新
```

### API 使用要点

- **异步写入**：SGlang引擎可在生成过程中多次调用 `add_samples()`，实现流式写入。
- **部分rollout回收**：即使某些样本被截断（`status == TRUNCATED`），仍可通过 `loss_mask` 参与训练。
- **元数据传递**：通过 `metadata` 字段携带 `rollout_time`, `completion_tokens_stats` 等诊断信息。

**Section sources**  
- [buffer.py](file://slime/ray/buffer.py#L177-L195)  
- [buffer.py](file://slime/ray/buffer.py#L165-L175)  
- [buffer.py](file://slime/ray/buffer.py#L255-L264)

## 性能优化与内存管理

在高吞吐场景下，`PartialRolloutBuffer` 面临显著的内存占用与GC压力。以下是基于滑动窗口的容量控制最佳实践。

### 内存占用分析

- **缓冲区增长**：未限制的 `buffer` 可能累积大量待处理样本，导致OOM。
- **数据池滞留**：若训练循环未能及时调用 `get_data()`，`train_data_pool` 将持续占用内存。
- **深拷贝开销**：`get_samples()` 中的 `copy.deepcopy()` 在大规模数据时带来额外负担。

### 滑动窗口容量控制

建议配置如下参数实施滑动窗口策略：

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `args.max_buffer_size` | 1000 | 限制缓冲区最大样本组数 |
| `args.rollout_batch_size` | 32~128 | 控制每次生成的样本量 |
| `args.n_samples_per_prompt` | 4~8 | 限制每个提示的采样数 |

并在 `add_samples()` 前加入检查逻辑：

```python
if len(self.buffer) >= self.args.max_buffer_size:
    # 触发清理或丢弃最老样本
    del self.buffer[:self.args.eviction_batch_size]
```

此外，启用 `args.save_debug_rollout_data` 时应定期归档旧数据，避免磁盘爆炸。

**Section sources**  
- [buffer.py](file://slime/ray/buffer.py#L115-L