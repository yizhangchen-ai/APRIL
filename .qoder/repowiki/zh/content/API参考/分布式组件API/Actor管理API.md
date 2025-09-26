# Actor管理API

<cite>
**Referenced Files in This Document **   
- [actor_group.py](file://slime/ray/actor_group.py)
- [ppo_actor.py](file://slime/ray/ppo_actor.py)
- [ray_actor.py](file://slime/ray/ray_actor.py)
- [actor.py](file://slime/backends/megatron_utils/actor.py)
- [run-qwen3-4B.sh](file://scripts/run-qwen3-4B.sh)
</cite>

## 目录
1. [简介](#简介)
2. [ActorGroup类生命周期管理](#actorgroup类生命周期管理)
3. [Actor行为模式与状态同步](#actor行为模式与状态同步)
4. [异步任务提交与健康监控](#异步任务提交与健康监控)
5. [多GPU部署配置](#多gpu部署配置)
6. [资源隔离与序列化优化](#资源隔离与序列化优化)

## 简介

APRIL框架中的Actor管理API基于Ray分布式计算引擎构建，为大规模强化学习训练提供高效的并行计算能力。该系统通过`ActorGroup`抽象统一管理一组Ray Actor实例，支持模型训练、推理和权重更新等核心操作。本文档重点阐述Actor的创建、初始化、远程调用及销毁流程，并深入分析PPO训练场景下的Actor行为模式。

## ActorGroup类生命周期管理

`ActorGroup`（在代码中实现为`RayTrainGroup`类）是管理Ray Actor集群的核心组件，其生命周期包含创建、初始化、远程调用和销毁四个阶段。

```mermaid
sequenceDiagram
participant Client as "客户端"
participant Group as "ActorGroup"
participant Actor as "Ray Actor"
Client->>Group : 创建ActorGroup实例
Group->>Group : 初始化参数并分配GPU资源
Group->>Actor : 远程调用init()进行初始化
Actor-->>Group : 返回初始化结果
Client->>Group : 调用async_train()
Group->>Actor : 并行触发train()方法
Actor-->>Client : 异步返回训练结果
Client->>Group : 调用destroy()
Group->>Actor : 终止所有Actor进程
```

**Diagram sources**
- [actor_group.py](file://slime/ray/actor_group.py#L24-L125)
- [ppo_actor.py](file://slime/ray/ppo_actor.py#L20-L80)

**Section sources**
- [actor_group.py](file://slime/ray/actor_group.py#L24-L125)

### 创建与初始化

`ActorGroup`的构造函数接收节点数量、每节点GPU数、放置组（Placement Group）等参数，在`__init__`方法中完成资源预分配。通过`_allocate_gpus_for_actor`方法，利用Ray的`PlacementGroupSchedulingStrategy`确保Actor被调度到指定的硬件资源上。

初始化过程由`async_init`方法启动，该方法向所有Actor发送`init`远程调用，执行以下关键步骤：
- 设置分布式训练环境变量（MASTER_ADDR, MASTER_PORT等）
- 初始化PyTorch分布式进程组
- 加载模型检查点和优化器状态
- 配置权重更新连接器

### 远程调用与销毁

所有以`async_`为前缀的方法均返回对象引用列表，实现异步非阻塞调用。例如`async_train`方法会并行触发所有Actor的`train`方法。当训练会话结束时，Ray运行时自动清理Actor资源，无需显式销毁调用。

## Actor行为模式与状态同步

Actor的行为由继承自`TrainRayActor`的特定后端类定义，其中`MegatronTrainRayActor`实现了针对Megatron架构的完整行为模式。

```mermaid
classDiagram
class RayActor {
+_get_current_node_ip_and_free_port()
+get_master_addr_and_port()
}
class TrainRayActor {
-_world_size
-_rank
-master_addr
-master_port
+__init__()
+init()
+sleep()
+wake_up()
+connect_rollout_engines()
+set_data_buffer()
+train()
+eval()
+save_model()
+update_weights()
}
class MegatronTrainRayActor {
-args
-model
-optimizer
-weights
-weight_updator
+init()
+train()
+update_weights()
+sleep()
+wake_up()
}
RayActor <|-- TrainRayActor
TrainRayActor <|-- MegatronTrainRayActor
```

**Diagram sources**
- [ray_actor.py](file://slime/ray/ray_actor.py#L4-L19)
- [ppo_actor.py](file://slime/ray/ppo_actor.py#L20-L80)
- [actor.py](file://slime/backends/megatron_utils/actor.py#L30-L312)

**Section sources**
- [ppo_actor.py](file://slime/ray/ppo_actor.py#L20-L80)
- [actor.py](file://slime/backends/megatron_utils/actor.py#L30-L312)

### 状态同步机制

状态同步主要通过三种方式实现：
1. **CPU参数字典**：使用`update_cpu_params_dict`将模型参数复制到CPU内存并固定页内存（pin_memory），供其他组件快速访问。
2. **分布式进程组**：通过`torch.distributed.barrier()`确保跨节点操作的同步性。
3. **共享数据缓冲区**：`data_buffer`对象被所有Actor引用，保证数据一致性。

### 故障恢复策略

系统采用检查点机制实现故障恢复：
- 定期通过`save_model`方法保存模型状态
- 支持从参考模型（ref）或旧演员模型（old_actor）加载权重
- 使用`load_checkpoint`函数处理断点续训

### 跨节点通信方式

跨节点通信基于NCCL后端实现：
- 利用`UpdateWeightFromDistributed`类建立训练Actor与Rollout引擎间的权重传输通道
- 通过`connect_rollout_engines`方法初始化通信连接
- 使用`update_weights`方法广播最新模型权重

## 异步任务提交与健康监控

### 提交异步rollout任务

通过`ActorGroup`提交异步rollout任务的典型代码模式如下：

```python
# 初始化ActorGroup
actor_group = RayTrainGroup(num_nodes=1, num_gpus_per_node=8, pg=placement_group)

# 异步初始化
init_futures = actor_group.async_init(args, "train")

# 提交训练任务
train_futures = actor_group.async_train(rollout_id=1)

# 等待结果
ray.get(train_futures)
```

**Section sources**
- [actor_group.py](file://slime/ray/actor_group.py#L80-L85)
- [actor_group.py](file://slime/ray/actor_group.py#L106-L110)

### 监控Actor健康状态

健康状态监控可通过以下途径实现：
- 捕获远程调用异常：`ray.get()`会抛出Actor失效时的异常
- 检查资源使用情况：结合`print_memory`和`clear_memory`函数监控内存状态
- 使用Ray内置监控工具：通过`ray list actors`命令查看Actor状态

### 动态扩展Actor数量

动态扩展需重新创建`ActorGroup`实例并调整`num_nodes`和`num_gpus_per_node`参数。当前API不支持运行时动态增减，需在新配置下重启训练流程。

## 多GPU部署配置

实际部署配置可通过`run-qwen3-4B.sh`脚本进行说明，该脚本展示了在单节点8 GPU环境下的完整配置。

```bash
# Ray集群启动
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats

# 训练任务提交
ray job submit \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]}
```

**Section sources**
- [run-qwen3-4B.sh](file://scripts/run-qwen3-4B.sh#L40-L151)

关键配置参数包括：
- `actor-num-nodes`: