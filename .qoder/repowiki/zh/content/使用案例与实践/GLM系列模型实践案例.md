# GLM系列模型实践案例

<cite>
**Referenced Files in This Document **   
- [glm4-9B.sh](file://scripts/models/glm4-9B.sh)
- [glm4-32B.sh](file://scripts/models/glm4-32B.sh)
- [run-glm4-9B.sh](file://scripts/run-glm4-9B.sh)
- [glm4.py](file://slime_plugins/mbridge/glm4.py)
- [glm4.py](file://slime/backends/megatron_utils/megatron_to_hf/glm4.py)
- [buffer.py](file://slime/ray/buffer.py)
</cite>

## 目录
1. [项目结构](#项目结构)
2. [GLM模型部署与训练流程](#glm模型部署与训练流程)
3. [slime_plugins中GLM适配模块](#slime_plugins中glm适配模块)
4. [megatron_to_hf权重转换工具](#megatron_to_hf权重转换工具)
5. [缓冲区管理与推理调度](#缓冲区管理与推理调度)

## 项目结构

APRIL框架的项目结构清晰地组织了GLM系列模型的部署、训练和相关工具。核心组件分布在不同的目录中，形成了一个完整的机器学习流水线。

```mermaid
graph TD
subgraph "脚本"
A[scripts]
B[models]
C[partial_rollout]
end
subgraph "核心后端"
D[slime]
E[backends]
F[megatron_utils]
G[ray]
end
subgraph "插件系统"
H[slime_plugins]
I[mbridge]
J[models]
end
A --> D
H --> D
B --> A
C --> A
F --> E
G --> D
I --> H
J --> H
style A fill:#f9f,stroke:#333
style D fill:#bbf,stroke:#333
style H fill:#f96,stroke:#333
```

**Diagram sources**
- [project_structure](file://README.md)

## GLM模型部署与训练流程

### 模型配置参数

GLM-4 9B和32B模型通过独立的shell脚本进行配置，这些脚本定义了各自独特的架构参数。

对于GLM-4 9B模型，其配置位于`glm4-9B.sh`文件中，主要参数包括：
- 层数：40层
- 隐藏层大小：4096
- 前馈网络隐藏层大小：13696
- 注意力头数：32
- 查询组数：2（启用分组查询注意力）

而对于规模更大的GLM-4 32B模型，其配置在`glm4-32B.sh`文件中，关键参数为：
- 层数：64层
- 隐藏层大小：6144
- 前馈网络隐藏层大小：23040
- 注意力头数：48
- 最大位置嵌入长度：32768

两种模型都共享一些通用配置，如使用旋转位置嵌入（RoPE）、禁用线性层偏置、采用RMSNorm归一化以及解耦嵌入和输出权重等。

**Section sources**
- [glm4-9B.sh](file://scripts/models/glm4-9B.sh#L1-L22)
- [glm4-32B.sh](file://scripts/models/glm4-32B.sh#L1-L23)

### 训练执行流程

GLM-4 9B模型的完整训练流程由`run-glm4-9B.sh`脚本驱动，该脚本整合了多个功能模块的参数，构建了一个端到端的训练任务。

执行流程首先清理先前的进程，确保环境干净。然后通过导入`glm4-9B.sh`中的模型参数，并结合检查点、rollout、评估、性能优化等多个模块的参数，最终调用`train.py`启动训练。

关键的rollout参数配置了从指定数据集中生成响应的过程，包括批量大小、每个提示的样本数、最大响应长度等。性能参数则定义了并行策略，如张量模型并行大小为2、上下文并行大小为2等，以优化大规模模型的训练效率。

**Section sources**
- [run-glm4-9B.sh](file://scripts/run-glm4-9B.sh#L1-L152)

## slime_plugins中GLM适配模块

### mbridge桥接机制

`slime_plugins/mbridge/glm4.py`文件实现了GLM-4模型的专用桥接类`GLM4Bridge`，它继承自`LLMBridge`基类，负责处理Hugging Face格式与Megatron-Core之间的转换。

该桥接器的核心功能是通过一系列映射字典来实现权重名称的转换。`_DIRECT_MAPPING`定义了直接对应关系，如将`embedding.word_embeddings.weight`映射到`model.embed_tokens.weight`。`_ATTENTION_MAPPING`和`_MLP_MAPPING`则分别处理注意力层和前馈网络层的复杂映射关系。

```mermaid
classDiagram
class GLM4Bridge {
+_DIRECT_MAPPING : dict
+_ATTENTION_MAPPING : dict
+_MLP_MAPPING : dict
+_build_config() Config
+_get_transformer_layer_spec() TransformerLayerSpec
+_weight_name_mapping_mcore_to_hf(str) list[str]
}
class LLMBridge {
<<abstract>>
+_build_base_config(**kwargs) Config
+_weight_name_mapping_attention(str) list[str]
+_weight_name_mapping_mlp(str) list[str]
}
GLM4Bridge --|> LLMBridge : 继承
```

**Diagram sources**
- [glm4.py](file://slime_plugins/mbridge/glm4.py#L1-L108)

### 配置与规范构建

`GLM4Bridge`类重写了`_build_config`方法，为GLM-4模型定制了特定的配置参数。这包括启用QKV偏置、关闭QK归一化、启用后自我注意力归一化和后MLP归一化等。

同时，`_get_transformer_layer_spec`方法利用Megatron-Core提供的`get_gpt_layer_with_transformer_engine_spec`函数，创建了符合GLM-4架构的Transformer层规范。这种设计模式使得框架能够灵活支持多种大语言模型架构，而无需修改核心训练逻辑。

**Section sources**
- [glm4.py](file://slime_plugins/mbridge/glm4.py#L50-L90)

## megatron_to_hf权重转换工具

### 权重格式转换实现

`slime/backends/megatron_utils/megatron_to_hf/glm4.py`文件提供了将Megatron训练的检查点转换为Hugging Face格式的实用函数`convert_glm4_to_hf`。

该函数接收三个参数：包含模型配置的`args`对象、权重的`name`以及实际的`param`张量。它首先处理顶层权重的直接映射，如词嵌入、最终归一化层和输出层。

```mermaid
flowchart TD
Start([开始转换]) --> CheckName{"检查权重名称"}
CheckName --> |顶层权重| DirectMap["直接映射\n(embedding, norm, lm_head)"]
CheckName --> |解码器层| LayerMatch["匹配解码器层正则表达式"]
LayerMatch --> Attention{"是否为注意力层?"}
Attention --> |是| ProcessAttention["处理QKV权重分割\n和投影权重"]
Attention --> |否| MLP{"是否为MLP层?"}
MLP --> |是| ProcessMLP["处理门控上投影\n和下投影权重"]
MLP --> |否| Norm{"是否为归一化层?"}
Norm --> |是| ProcessNorm["处理输入/后注意力\n归一化权重"]
Norm --> |否| Error["抛出未知参数错误"]
ProcessAttention --> End([返回HF格式])
ProcessMLP --> End
ProcessNorm --> End
DirectMap --> End
Error --> End
```

**Diagram sources**
- [glm4.py](file://slime/backends/megatron_utils/megatron_to_hf/glm4.py#L1-L75)

### 复杂权重处理

对于解码器层中的复杂权重，该工具使用正则表达式解析层索引和子模块名称。特别地，对于`self_attention.linear_qkv.weight`这类组合权重，函数会将其按查询组进行视图重塑，并分割成独立的Q、K、V权重矩阵，然后再展平以适应Hugging Face模型的预期格式。

这一过程确保了不同框架间权重布局差异的正确处理，是实现模型互操作性的关键技术环节。

**Section sources**
- [glm4.py](file://slime/backends/megatron_utils/megatron_to_hf/glm4.py#L30-L75)

## 缓冲区管理与推理调度

### Buffer类架构

`slime/ray/buffer.py`文件中的`Buffer`类是APRIL框架中数据管理和调度的核心组件。它作为一个远程可调用的Ray Actor，负责协调rollout过程中生成的数据流。

该类维护了多个关键数据结构：`buffer`用于存储待处理的样本组，`train_data_pool`和`eval_data_pool`分别存放训练和评估数据，`dataset`则管理全局提示数据集。

```mermaid
classDiagram
    class Buffer {
        -buffer: list[list[Sample]]
        -train_data_pool: dict
        -eval_data_pool: dict
        -dataset: Dataset
        -generate_rollout: function
        -eval_generate_rollout: function
        +get_samples(int) list[list[Sample]]
        +add_samples(list[list[Sample]])
        +generate(int, bool)
        +get_data(int, bool) dict
        +_set_data(Any, bool)
        +_convert_samples_to_train_data(Union[list[Sample], list[list[Sample]]]) dict
    }
    
    class RolloutGroup {
        -data_buffer: Buffer
        -all_rollout_engines: list[RolloutRayActor]
        -rollout_engines: list[RolloutRayActor]
        +async_generate(int, bool) ObjectRef
        +async_reset_prefix_cache() list[ObjectRef]
        +async