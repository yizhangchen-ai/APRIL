
# API参考

<cite>
**本文档中引用的文件**  
- [types.py](file://slime/utils/types.py)
- [arguments.py](file://slime/backends/megatron_utils/arguments.py)
- [actor_group.py](file://slime/ray/actor_group.py)
- [actor.py](file://slime/backends/megatron_utils/actor.py)
- [update_weight_utils.py](file://slime/backends/megatron_utils/update_weight_utils.py)
- [rm_hub/__init__.py](file://slime/rollout/rm_hub/__init__.py)
- [sglang_example.py](file://slime/rollout/sglang_example.py)
</cite>

## 目录
1. [简介](#简介)
2. [核心数据结构](#核心数据结构)
3. [参数对象与模块消费](#参数对象与模块消费)
4. [Ray Actor组通信接口](#ray-actor组通信接口)
5. [模型初始化与权重更新](#模型初始化与权重更新)
6. [奖励模型与生成流程](#奖励模型与生成流程)

## 简介
APRIL框架是一个基于Ray和Megatron-LM的大规模语言模型训练系统，支持分布式强化学习训练流程。该框架通过Ray管理多个GPU节点上的Actor组，实现高效的模型并行训练、推理和权重同步。本API参考文档详细描述了框架中的核心数据结构、参数传递机制、分布式通信接口以及模型生命周期管理方法。

## 核心数据结构

### Sample类
`Sample` 类表示一次采样生成的数据单元，包含提示、响应、标签、奖励等信息。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| index | Optional[int] | None | 样本索引 |
| prompt | Union[str, list[dict[str, str]]] | "" | 提示文本或对话历史 |
| tokens | list[int] | [] | 分词后的token ID列表 |
| response | str | "" | 模型生成的响应文本 |
| response_length | int | 0 | 响应长度（token数） |
| label | Optional[str] | None | 参考答案或标签 |
| reward | Optional[Union[float, dict[str, Any]]] | None | 奖励分数或字典形式的多维奖励 |
| loss_mask | Optional[list[int]] | None | 损失计算掩码 |
| completion_tokens | Optional[int] | None | 完成生成的token数量 |
| status | Status | Status.PENDING | 当前状态（待处理、完成、截断、中止） |
| metadata | dict | {} | 元数据字典 |

**Status枚举类型：**
- `PENDING`: 待处理
- `