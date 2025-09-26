
# 工具类API

<cite>
**本文档中引用的文件**  
- [types.py](file://slime/utils/types.py)
- [arguments.py](file://slime/utils/arguments.py)
- [run-qwen3-4B.sh](file://scripts/run-qwen3-4B.sh)
- [train.py](file://train.py)
- [sglang_example.py](file://slime/rollout/sglang_example.py)
</cite>

## 目录
1. [核心数据结构](#核心数据结构)  
2. [参数解析系统架构](#参数解析系统架构)  
3. [辅助函数机制](#辅助函数机制)  
4. [典型配置示例](#典型配置示例)

## 核心数据结构

`slime.utils.types` 模块定义了训练流程中的关键数据结构，用于表示生成样本及其元信息。

### Sample 类

`Sample` 类表示一次推理生成的样本，包含提示、响应、奖励等完整