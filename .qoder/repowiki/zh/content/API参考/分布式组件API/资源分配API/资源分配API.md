# 资源分配API

<cite>
**本文档引用的文件**  
- [placement_group.py](file://slime/ray/placement_group.py)
- [initialize.py](file://slime/backends/megatron_utils/initialize.py)
- [actor.py](file://slime/backends/fsdp_utils/actor.py)
- [model.py](file://slime/backends/megatron_utils/model.py)
- [actor_group.py](file://slime/ray/actor_group.py)
- [rollout.py](file://slime/ray/rollout.py)
</cite>

## 目录
1. [引言](#引言)
2. [资源编排机制](#资源编排机制)
3. [与Megatron-LM和FSDP后端的协同工作流程](#与megatron-lm和fsdp后端的协同工作流程)
4. [混合集群中的Placement Group拓扑结构配置](#混合集群中的placement-group拓扑结构配置)
5. [资源就绪检测与超时重试策略](#资源就绪检测与超时重试策略)
6. [跨节点通信带宽对吞吐的影响](#跨节点通信带宽对吞吐的影响)
7. [基于Ray Dashboard的资源利用率监控](#基于ray-dashboard的资源利用率监控)

## 引言

本文档深入解析`placement_group.py`中实现的资源编排机制，详细说明如何为不同训练阶段（rollout、critic、actor更新）预分配GPU计算资源组。文档阐述了该机制与Megatron-LM和FSDP后端的协同工作流程，包括模型并行策略传递、设备上下文绑定及显存预留机制。同时提供配置示例展示如何在NVIDIA与AMD混合集群中定义Placement Group拓扑结构，并结合`initialize.py`和`actor.py`中的初始化逻辑，说明资源就绪检测与超时重试策略。

## 资源编排机制

### Placement Group创建与管理

`placement_group.py`实现了核心的资源编排功能，通过Ray的Placement Group机制为训练任务预分配GPU资源。系统根据命令行参数动态计算所需GPU总数，并创建相应的资源组。

```mermaid
flowchart TD
A[开始] --> B{调试模式?}
B -- debug_train_only --> C[仅分配Actor GPU]
B -- debug_rollout_only --> D[仅分配Rollout GPU]
B -- colocate --> E[共置模式: Actor独占GPU]
B -- 默认模式 --> F[分离模式: Actor + Rollout GPU]
C --> G[调用_create_placement_group]
D --> G
E --> G
F --> G
G --> H[创建InfoActor获取GPU信息]
H --> I[按IP/GPU ID排序资源]
I --> J[返回有序的资源索引]
J --> K[生成Actor和Rollout资源视图]
K --> L[完成资源分配]
```

**Diagram sources**
- [placement_group.py](file://slime/ray/placement_group.py#L70-L95)

**Section sources**
- [placement_group.py](file://slime/ray/placement_group.py#L1-L118)

### 资源排序与优化

系统通过`sort_key`函数对资源进行智能排序，优先按节点IP地址排序，然后按GPU ID排序。这种排序策略确保了同一节点上的GPU被连续分配，从而优化了节点内通信性能。

```python
def sort_key(x):
    index, node_identifier, gpu_id = x
    # 按节点IP号排序，然后按GPU ID排序
    try:
        ip_address = node_identifier
        node_ip_parts = list(map(int, ip_address.split(".")))
    except ValueError:
        try:
            ip_address = socket.gethostbyname(node_identifier)
            node_ip_parts = list(map(int, ip_address.split(".")))
        except (socket.gaierror, TypeError):
            node_ip_parts = [ord(c) for c in node_identifier]
    return (node_ip_parts, gpu_id)
```

当创建Placement Group后，系统会启动临时的`InfoActor`来探测实际的GPU分配情况，并根据探测结果重新排序资源索引，确保资源分配的最优性。

## 与Megatron-LM和FSDP后端的协同工作流程

### 模型并行策略传递

资源编排系统与Megatron-LM后端通过`initialize_model_and_optimizer`函数紧密集成。该函数负责初始化分布式环境并设置模型并行策略。

```mermaid
sequenceDiagram
participant Main as 主程序
participant PG as placement_group
participant Init as initialize
participant Model as model
Main->>PG : create_placement_groups(args)
PG-->>Main : 返回actor/rollout资源组
Main->>Init : init(args)
Init->>Init : _initialize_distributed(args)
Init-->>Model : 初始化TP/PP/DP通信器
Model->>Model : setup_model_and_optimizer
Model-->>Main : 返回模型、优化器、调度器
```

**Diagram sources**
- [initialize.py](file://slime/backends/megatron_utils/initialize.py#L49-L143)
- [model.py](file://slime/backends/megatron_utils/model.py#L69-L148)

**Section sources**
- [initialize.py](file://slime/backends/megatron_utils/initialize.py#L1-L143)
- [model.py](file://slime/backends/megatron_utils/model.py#L1-L513)

### 设备上下文绑定

`RayTrainGroup`类负责将Ray的资源组与Megatron-LM的分布式训练上下文进行绑定。每个训练Actor都会在初始化时设置正确的进程组环境变量。

```python
class RayTrainGroup:
    def __init__(self, num_nodes, num_gpus_per_node, pg: tuple[PlacementGroup, list[int]], num_gpus_per_actor=1):
        self._num_nodes = num_nodes
        self._num_gpus_per_node = num_gpus_per_node
        self._resources = resources
        self._allocate_gpus_for_actor(pg, num_gpus_per_actor)
```

在`_allocate_gpus_for_actor`方法中，系统使用Placement Group调度策略将每个Actor精确地绑定到预分配的GPU资源上，确保资源隔离和性能可预测性。

### 显存预留机制

系统通过两种机制实现显存预留：首先利用Ray的Placement Group锁定物理GPU资源，防止其他任务抢占；其次在Megatron-LM初始化时，通过`CuMemAllocator`实现显存池化管理。

```python
allocator = CuMemAllocator.get_instance() if args.colocate else None
with allocator.use_memory_pool(tag="model") if args.colocate else nullcontext():
    # 模型初始化代码
    model = get_model(model_provider_func, model_type, wrap_with_ddp=False)
```

这种双重预留机制确保了训练过程中的显存稳定性，避免了因显存碎片化导致的性能下降。

## 混合集群中的Placement Group拓扑结构配置

### NVIDIA与AMD混合集群支持

系统通过统一的抽象层支持NVIDIA与AMD混合集群。关键在于正确设置环境变量以兼容不同架构的GPU。

```python
TrainRayActor = ray.remote(
    num_gpus=1,
    runtime_env={
        "env_vars": {
            "NCCL_CUMEM_ENABLE": "0",  # 防止NCCL错误
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
        }
    },
)(MegatronTrainRayActor)
```

这些环境变量确保了在AMD HIP架构上也能正确运行原本为NVIDIA CUDA设计的代码。

### 配置示例

以下是在混合集群中配置Placement Group的典型参数：

```yaml
# actor配置
actor_num_nodes: 4
actor_num_gpus_per_node: 8
# rollout配置  
rollout_num_gpus: 32
rollout_num_gpus_per_engine: 8
# 混合架构支持
use_hip: true  # 启用AMD HIP支持
colocate: false  # 分离Actor和Rollout资源
```

通过这些配置，系统可以自动识别集群中的GPU类型，并相应地调整资源分配策略。

## 资源就绪检测与超时重试策略

### 初始化逻辑

`initialize.py`中的`init`函数实现了完整的资源初始化流程，包括分布式环境设置、随机种子固定和WandB监控初始化。

```mermaid
flowchart TD
A[初始化入口] --> B[设置命令行参数]
B --> C[初始化分布式环境]
C --> D{_init_gloo_group}
D --> E[设置随机种子]
E --> F[构建分词器]
F --> G[初始化微批次计算器]
G --> H{自定义初始化?}
H -- 是 --> I[执行自定义初始化]
H -- 否 --> J[检查WandB配置]
J --> K{启用WandB?}
K -- 是 --> L[登录WandB]
L --> M[初始化WandB运行]
M --> N[定义监控指标]
K -- 否 --> O[返回None]
```

**Diagram sources**
- [initialize.py](file://slime/backends/megatron_utils/initialize.py#L49-L143)

**Section sources**
- [initialize.py](file://slime/backends/megatron_utils/initialize.py#L1-L143)

### 超时处理

系统在多个层面实现了超时保护机制。在Rollout引擎初始化时，通过`time.sleep(3)`等待路由器启动，并使用`assert process.is_alive()`验证服务状态。

```python
process.start()
time.sleep(3)
assert process.is_alive()  # 超时检测
print(f"SGLang router launched at {self.args.sglang_router_ip}:{self.args.sglang_router_port}")
```

这种简单的超时机制确保了关键服务的可靠性，避免了因服务启动延迟导致的级联故障。

## 跨节点通信带宽