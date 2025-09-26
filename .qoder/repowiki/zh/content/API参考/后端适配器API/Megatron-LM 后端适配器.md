# Megatron-LM 后端适配器

<cite>
**本文档引用的文件**
- [actor.py](file://slime/backends/megatron_utils/actor.py)
- [initialize.py](file://slime/backends/megatron_utils/initialize.py)
- [checkpoint.py](file://slime/backends/megatron_utils/checkpoint.py)
- [update_weight_utils.py](file://slime/backends/megatron_utils/update_weight_utils.py)
- [qwen3moe.py](file://slime/backends/megatron_utils/megatron_to_hf/qwen3moe.py)
- [deepseekv3.py](file://slime/backends/megatron_utils/megatron_to_hf/deepseekv3.py)
</cite>

## 目录
1. [简介](#简介)
2. [模型初始化与分布式上下文构建](#模型初始化与分布式上下文构建)
3. [检查点加载机制](#检查点加载机制)
4. [PPO权重更新策略](#ppo权重更新策略)
5. [模型格式转换脚本](#模型格式转换脚本)
6. [显存占用与参数影响](#显存占用与参数影响)
7. [典型错误排查](#典型错误排查)

## 简介
本文档详细解析Megatron-LM后端适配器的核心组件，重点阐述模型初始化流程、分布式训练上下文构建、检查点加载机制、PPO权重更新策略以及模型格式转换方法。文档还分析了关键参数对显存占用的影响，并提供了常见错误的排查路径。

## 模型初始化与分布式上下文构建

### actor.py中的模型初始化流程
`MegatronTrainRayActor`类负责管理训练过程中的模型生命周期。其`init`方法首先调用`initialize.py`中的`init`函数建立分布式环境，然后通过`initialize_model_and_optimizer`函数创建模型实例和优化器。初始化完成后，系统会将模型参数缓存到CPU内存中，为后续的offload操作做准备。

```mermaid
sequenceDiagram
participant Actor as MegatronTrainRayActor
participant Init as initialize.py
participant Model as model.py
Actor->>Init : init(args)
Init->>Init : _initialize_distributed(args)
Init->>Init : _set_random_seed()
Init->>Model : initialize_model_and_optimizer(args)
Model->>Model : setup_model_and_optimizer()
Model->>Model : load_checkpoint()
Model-->>Actor : (model, optimizer, scheduler, iteration)
```

**图示来源**
- [actor.py](file://slime/backends/megatron_utils/actor.py#L31-L89)
- [initialize.py](file://slime/backends/megatron_utils/initialize.py#L50-L143)
- [model.py](file://slime/backends/megatron_utils/model.py#L494-L513)

### 分布式训练上下文构建（initialize.py）
`initialize.py`模块负责构建分布式训练所需的通信上下文。核心函数`_initialize_distributed`通过`mpu.initialize_model_parallel`设置张量并行(TP)、流水线并行(PP)和数据并行(DP)的通信组。同时，该模块还初始化Gloo后端的全局通信组，用于跨进程协调。

```mermaid
flowchart TD
Start([初始化开始]) --> SetArgs["设置命令行参数"]
SetArgs --> InitDist["初始化分布式环境"]
InitDist --> CreateGroups["创建TP/PP/DP通信组"]
CreateGroups --> InitGloo["初始化Gloo通信组"]
InitGloo --> SetSeed["设置随机种子"]
SetSeed --> BuildTokenizer["构建分词器"]
BuildTokenizer --> InitMicrobatches["初始化微批次计算器"]
InitMicrobatches --> CheckNumpy["验证NumPy版本"]
CheckNumpy --> End([初始化完成])
```

**图示来源**
- [initialize.py](file://slime/backends/megatron_utils/initialize.py#L50-L143)

**本节来源**
- [initialize.py](file://slime/backends/megatron_utils/initialize.py#L50-L143)

## 检查点加载机制

### checkpoint.py实现的检查点加载
`checkpoint.py`模块通过封装Megatron-LM原生的检查点功能，提供简洁的接口。该模块直接导入并重新导出`megatron.training.checkpointing`中的`load_checkpoint`和`save_checkpoint`函数，实现了无缝集成。

```python
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
__all__ = ["load_checkpoint", "save_checkpoint"]
```

这种设计模式确保了与Megatron-LM核心功能的一致性，同时为上层应用提供了清晰的API边界。

**本节来源**
- [checkpoint.py](file://slime/backends/megatron_utils/checkpoint.py#L1-L4)

## PPO权重更新策略

### update_weight_utils.py中的异步同步策略
`update_weight_utils.py`模块实现了两种权重更新策略：`UpdateWeightFromTensor`和`UpdateWeightFromDistributed`，分别适用于colocate和分布式部署场景。

#### UpdateWeightFromTensor策略
当`args.colocate`为True时，系统使用`UpdateWeightFromTensor`策略。该策略通过IPC机制将权重从训练进程传递给推理引擎，避免了网络传输开销。

```mermaid
sequenceDiagram
participant TrainActor as 训练Actor
participant RolloutEngine as 推理引擎
TrainActor->>TrainActor : 将权重复制到GPU
TrainActor->>TrainActor : 在PP/EP组内广播参数
TrainActor->>TrainActor : 执行All-Gather收集完整参数
TrainActor->>TrainActor : 转换为HF格式
TrainActor->>RolloutEngine : 通过IPC序列化发送权重
RolloutEngine->>RolloutEngine : 反序列化并更新模型
```

**图示来源**
- [update_weight_utils.py](file://slime/backends/megatron_utils/update_weight_utils.py#L208-L320)

#### UpdateWeightFromDistributed策略
当`args.colocate`为False时，系统使用`UpdateWeightFromDistributed`策略。该策略利用NCCL进行高效的跨节点通信，首先在rank 0收集所有参数，然后广播给所有推理引擎。

```mermaid
sequenceDiagram
participant Rank0 as Rank 0
participant OtherRanks as 其他Rank
participant RolloutEngines as 推理引擎
Rank0->>OtherRanks : pause_generation()
loop 收集非专家参数
OtherRanks->>Rank0 : all_gather_param()
end
loop 收集专家参数
OtherRanks->>Rank0 : all_gather_object()
end
Rank0->>RolloutEngines : broadcast()广播权重
Rank0->>RolloutEngines : update_weights_from_distributed()
Rank0->>OtherRanks : continue_generation()
```

**图示来源**
- [update_weight_utils.py](file://slime/backends/megatron_utils/update_weight_utils.py#L323-L497)

**本节来源**
- [update_weight_utils.py](file://slime/backends/megatron_utils/update_weight_utils.py#L208-L497)

## 模型格式转换脚本

### megatron_to_hf目录下的转换脚本
`megatron_to_hf`目录包含多个针对特定模型架构的转换脚本，实现了从Megatron-LM格式到Hugging Face格式的映射。

#### qwen3moe.py的调用方式与映射规则
`qwen3moe.py`脚本处理Qwen3-MoE模型的权重转换，主要映射规则如下：

| Megatron-LM 参数名 | Hugging Face 参数名 | 转换说明 |
|-------------------|-------------------|---------|
| module.module.embedding.word_embeddings.weight | model.embed_tokens.weight | 词嵌入层权重 |
| module.module.decoder.layers.{i}.self_attention.linear_qkv.weight | model.layers.{i}.self_attn.q_proj.weight等 | QKV权重拆分 |
| module.module.decoder.layers.{i}.mlp.experts.linear_fc1.weight | model.layers.{i}.mlp.experts.{j}.gate_proj.weight等 | MoE专家权重拆分 |

```python
def convert_qwen3moe_to_hf(args, name, param):
    if name == "module.module.embedding.word_embeddings.weight":
        return [("model.embed_tokens.weight", param)]
    # ... 其他转换规则
```

**本节来源**
- [qwen3moe.py](file://slime/backends/megatron_utils/megatron_to_hf/qwen3moe.py#L1-L125)

#### deepseekv3.py的调用方式与映射规则
`deepseekv3.py`脚本专为DeepSeek-V3模型设计，支持共享专家和常规专家的混合架构。

| Megatron-LM 参数名 | Hugging Face 参数名 | 特殊处理 |
|-------------------|-------------------|---------|
| module.module.decoder.layers.{i}.mlp.shared_experts.linear_fc1.weight | model.layers.{i}.mlp.shared_experts.gate_proj.weight等 | 共享专家权重拆分 |
| module.module.decoder.layers.{i}.self_attention.linear_kv_up_proj.weight | model.layers.{i}.self_attn.kv_b_proj.weight | KV投影特殊处理 |

```python
def convert_deepseekv3_to_hf(args, name, param):
    if name == "module.module.decoder.layers.{i}.mlp.shared_experts.linear_fc1.weight":
        gate_weight, up_weight = param.chunk(2, dim=0)
        return [
            (f"model.layers.{i}.mlp.shared_experts.gate_proj.weight", gate_weight),
            (f"model.layers.{i}.mlp.shared_experts.up_proj.weight", up_weight),
        ]
```

**本节来源**
- [deepseekv3.py](file://slime/backends/megatron_utils/megatron_to_hf/deepseekv3.py#L1-L115)

## 显存占用与参数影响

### 关键参数对显存占用的影响
模型的显存占用主要受以下参数影响：

| 参数 | 影响说明 | 计算公式 |
|------|---------|---------|
| tp_size | 张量并行度越高，单卡显存占用越低，但通信开销增加 | 显存 ≈ 总参数量 / tp_size |
| pp_size | 流水线并行度影响激活值存储，过高的pp_size会导致气泡开销增大 | 气泡开销 ≈ (pp_size-1)/pp_size |
| ep_size | 专家并行度直接影响MoE模型的负载均衡 | 专家负载 = 总专家数 / ep_size |
| micro_batch_size | 微批次大小直接影响激活值和梯度的显存占用 | 显存 ∝ micro_batch_size |

合理的参数配置需要在显存效率、计算效率和通信开销之间找到平衡点。

**本节来源**
- [actor.py](file://slime/backends/megatron_utils/actor.py#L31-L89)
- [initialize.py](file://slime/backends/megatron_utils/initialize.py#L50-L143)

## 典型错误排查

### 张量并行不匹配错误
当tp_size配置不一致时，系统会出现张量并行维度不匹配的错误。典型的日志特征包括：

```
AssertionError: tensor_model_parallel attribute mismatch
RuntimeError: shape '[...]' is invalid for input of size [...]
```

**排查路径：**
1. 检查所有节点的`tensor_model_parallel_size`参数是否一致
2. 验证模型检查点的tp_size与当前配置是否匹配
3. 确认`mpu.get_tensor_model_parallel_world_size()`返回值正确

### 专家并行配置错误
MoE模型中专家并行配置不当会导致专家分配错误：

```
ValueError: Expert index out of range
AssertionError: Duplicate parameter name: ...
```

**排查路径：**
1. 检查`expert_model_parallel_size`和`num_experts`的配置比例
2. 验证`get_param_infos`函数收集的参数信息完整性
3. 确认专家权重的All-Gather操作正确执行

**本节来源**
- [update_weight_utils.py](file://slime/backends/megatron_utils/update_weight_utils.py#L208-L497)
- [actor.py](file://slime/backends/megatron_utils/actor.py#L31-L89)