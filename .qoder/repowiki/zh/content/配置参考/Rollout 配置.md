# Rollout 配置

<cite>
**Referenced Files in This Document**   
- [sglang_example.py](file://slime/rollout/sglang_example.py)
- [arguments.py](file://slime/utils/arguments.py)
- [dynamic_sampling_filters.py](file://slime/rollout/filter_hub/dynamic_sampling_filters.py)
- [over_sampling_filters.py](file://slime/rollout/filter_hub/over_sampling_filters.py)
- [types.py](file://slime/utils/types.py)
</cite>

## 目录
1. [核心配置项解析](#核心配置项解析)
2. [采样参数对生成质量的影响](#采样参数对生成质量的影响)
3. [控制参数的作用边界](#控制参数的作用边界)
4. [数据可复现性机制](#数据可复现性机制)
5. [典型配置示例](#典型配置示例)

## 核心配置项解析

### hf-checkpoint、model-name与rollout-function-path的作用机制

`hf-checkpoint` 参数指定了用于初始化推理引擎的 Hugging Face 检查点路径，该检查点不仅提供模型权重，还包含分词器（tokenizer）配置。尽管训练过程中会使用 Megatron 的最新权重更新 SGLang 引擎，但此检查点确保了架构一致性。

`model-name` 参数用于指定模型名称，主要在将 Megatron 权重转换为 Hugging Face 格式时使用。若未设置，系统将自动从 `hf-checkpoint` 中推断模型类型。该参数有助于解决某些情况下 Transformers 库无法识别特定模型的问题。

`rollout-function-path` 定义了生成 rollout 数据的核心函数路径，默认指向 `slime.rollout.sglang_example.generate_rollout`。用户可通过自定义函数扩展此功能，实现特定逻辑（如多轮对话、函数调用等）。自定义函数需遵循 `def generate_rollout(args, rollout_id, data_buffer, evaluation=False)` 签名，并返回样本列表。

**Section sources**
- [arguments.py](file://slime/utils/arguments.py#L100-L130)
- [sglang_example.py](file://slime/rollout/sglang_example.py#L407-L422)

### 自定义扩展方式

通过 `--custom-generate-function-path` 参数可替换默认的生成逻辑，仅替换 `generate` 函数部分，适用于需要特殊 rollout 逻辑的场景。此外，`--buffer-filter-path` 支持自定义缓冲区过滤函数，`--rollout-data-postprocess-path` 可在完成所有 rollout 后进行后处理操作。

```mermaid
classDiagram
class Sample {
+index : Optional[int]
+prompt : Union[str, list[dict]]
+tokens : list[int]
+response : str
+response_length : int
+label : Optional[str]
+reward : Optional[Union[float, dict]]
+loss_mask : Optional[list[int]]
+completion_tokens : Optional[int]
+status : Status
+metadata : dict
+to_dict() dict
+from_dict(data) Sample
}
class Status {
PENDING
COMPLETED
TRUNCATED
ABORTED
}
Sample --> Status : status
```

**Diagram sources**
- [types.py](file://slime/utils/types.py#L8-L40)

## 采样参数对生成质量的影响

### 温度（temperature）、top-p、top-k参数分析

`rollout_temperature` 控制生成过程中的随机性，值越高输出越多样化，值越低则趋于确定性和保守。`rollout_top_p` 实现核采样（nucleus sampling），仅保留累积概率达到 p 的最小词汇子集进行采样，有效平衡多样性与连贯性。`rollout_top_k` 限制每次采样仅从概率最高的 k 个词中选择，进一步约束生成范围。

这些参数共同决定了语言模型的探索与利用权衡：高温+高 top-p 设置鼓励创造性输出，适合开放域任务；低温+低 top-k 设置则增强一致性，适用于事实性或结构化生成任务。

**Section sources**
- [arguments.py](file://slime/utils/arguments.py#L135-L145)
- [sglang_example.py](file://slime/rollout/sglang_example.py#L35-L45)

## 控制参数的实际作用边界

### 最大提示长度与响应长度

`rollout_max_prompt_len` 设定输入提示的最大长度，超出此长度的样本将在初始化阶段被过滤。建议谨慎使用，尤其当数据集较大时可能影响效率。`rollout_max_response_len` 对应 SGLang 中的 `max_new_tokens`，严格限制生成响应的最大 token 数量，防止无限生成。

### 停止条件配置

`rollout_stop` 允许指定字符串形式的停止词列表，当生成内容包含这些词时终止生成。对于难以通过命令行传递的特殊符号，可使用 `rollout_stop_token_ids` 直接指定 token ID 列表作为停止条件。两者结合使用可精确控制生成结束时机。

**Section sources**
- [arguments.py](file://slime/utils/arguments.py#L146-L170)

## 数据可复现性机制

### rollout-seed与rollout-shuffle的意义

`rollout_seed` 参数设定随机数生成器种子，确保在相同配置下多次运行能产生一致的结果。该种子影响提示的洗牌顺序及采样过程的随机性，是实现实验可复现性的关键。

`rollout_shuffle` 控制是否对提示进行随机洗牌。启用时结合 `rollout_seed` 可保证跨轮次的一致性随机顺序；禁用时按原始数据顺序处理，适用于调试或确定性测试场景。

在 `sglang_example.py` 的 `GenerateState` 类中，`rollout_seed` 影响数据加载和批处理逻辑，而 `rollout-shuffle` 直接作用于数据缓冲区的采样策略，二者协同保障整个 rollout 过程的可追踪性和稳定性。

```mermaid
sequenceDiagram
participant Args as 参数配置
participant State as GenerateState
participant Buffer as DataBuffer
participant Generator as generate
Args->>State : 初始化 args.rollout_seed
Args->>State : 设置 args.rollout_shuffle
State->>Buffer : 根据 shuffle 和 seed 加载并排序数据
Buffer->>Generator : 提供确定性顺序的样本批次
Generator->>Generator : 使用固定 seed 执行采样
Generator-->>State : 返回可复现的生成结果
```

**Diagram sources**
- [sglang_example.py](file://slime/rollout/sglang_example.py#L19-L67)
- [sglang_example.py](file://slime/rollout/sglang_example.py#L407-L422)

## 典型配置示例

以下为典型的 rollout 配置组合：

```bash
--hf-checkpoint /path/to/qwen-7B
--model-name qwen
--rollout-function-path slime.rollout.sglang_example.generate_rollout
--rollout-temperature 0.7
--rollout-top-p 0.9
--rollout-top-k 50
--rollout-max-prompt-len 2048
--rollout-max-response-len 1024
--rollout-stop "</answer>"
--rollout-seed 42
--rollout-shuffle
--rollout-batch-size 32
--n-samples-per-prompt 1
```

此配置适用于数学推理任务，采用适度的随机性参数以平衡创造性和准确性，设置明确的 XML 风格结束标记，并通过种子和洗牌保证实验可复现性。

**Section sources**
- [arguments.py](file://slime/utils/arguments.py#L100-L200)