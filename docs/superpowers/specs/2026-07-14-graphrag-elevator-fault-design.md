# 知识图谱学习设计 - GraphRAG 电梯故障分析

## 概述

系统性学习知识图谱（Knowledge Graph），以 Microsoft GraphRAG 框架为核心工具，最终构建一个支撑智能助手的电梯故障分析系统。采用案例驱动的学习方式，先跑通完整案例再补充理论。

## 背景

- **学习者背景**：全栈/AI 方向，熟悉 Python，了解 NLP/ML 基本概念，了解 RAG
- **核心目标**：掌握 GraphRAG，构建电梯故障分析智能助手
- **LLM 选型**：国内商业 API（通义千问/智谱等，OpenAI 兼容接口）

## 核心技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| GraphRAG 框架 | Microsoft GraphRAG | 开源，支持自动图谱构建与检索增强 |
| LLM | 国内商业 API | 通义千问/智谱，OpenAI 兼容接口 |
| Embedding | 与 LLM 同平台 | 文本向量化 |
| 交互界面 | Gradio | 轻量级 Web UI |
| Python | 3.10+ | 运行环境 |

## 学习路线：4 个阶段

### 阶段 1：GraphRAG 原理与核心概念

**目标**：理解 GraphRAG 的核心机制，以及为什么比传统 RAG 更适合故障分析场景。

**核心知识点**：

1. **传统 RAG 的局限**
   - 向量检索只能找到"局部相似"的文本片段
   - 无法回答需要跨文档综合推理的"全局性问题"
   - 缺乏实体间关系的结构化理解

2. **GraphRAG 的核心思路**
   - **Indexing 阶段**：LLM 从文本中自动抽取实体和关系 → 构建知识图谱 → Leiden 算法做社区检测 → 对每个社区生成摘要
   - **Query 阶段**：
     - **Local Search**：从相关实体出发，沿图谱关系扩展上下文（适合具体故障诊断）
     - **Global Search**：基于社区摘要做 map-reduce 聚合（适合综合性分析问题）

3. **与电梯故障的关联**
   - 故障现象、原因、解决方案天然形成"图结构"
   - GraphRAG 能捕捉跨文档的关联链（如：故障代码 → 部件 → 维修方案）

**产出**：概念理解笔记 + 架构图

### 阶段 2：环境搭建与跑通官方示例

**目标**：用示例数据跑通 GraphRAG 的 indexing → query 完整流程。

**步骤**：

1. **环境准备**
   - Python 3.10+ 虚拟环境（venv 或 conda）
   - `pip install graphrag`
   - 配置国内 LLM API：`api_key`、`api_base`、`model`
   - 配置 Embedding 模型

2. **初始化项目**
   - `graphrag init` 创建项目骨架
   - 编辑 `settings.yaml`：对接国内 API 的关键配置
   - 配置 `.env`：存放 API Key

3. **跑通示例**
   - 使用 GraphRAG 自带示例文本（或准备电梯相关短文）
   - `graphrag index`：执行索引构建（LLM 抽取 → 图谱 → 社区检测 → 摘要）
   - `graphrag query`：分别测试 Local Search 和 Global Search

4. **理解输出**
   - 查看生成的图谱结构（实体、关系、社区）
   - 对比 Local Search vs Global Search 的回答差异

**目录结构**：
```
GraphRAGLearning/
├── phase2-demo/
│   ├── input/           # 输入文本
│   ├── settings.yaml    # 配置文件
│   ├── .env             # API Key
│   └── output/          # 索引输出（自动生成）
```

### 阶段 3：电梯故障领域落地

**目标**：构建电梯故障领域知识库，让 GraphRAG 能回答专业问题。

**步骤**：

1. **数据准备**
   - 收集电梯故障相关文本：维修手册、故障代码表、常见问题文档
   - 清洗和分块：整理为 GraphRAG 可处理的纯文本格式
   - 建议准备 5-10 篇文档，覆盖主要故障类型

2. **领域适配调优**
   - 调整 **entity extraction prompt**：引导 LLM 抽取电梯领域关键实体（故障代码、部件名称、故障现象、维修方案等）
   - 调整 **community detection 参数**：控制社区粒度，使故障分类更合理
   - 可选：定义 **entity types** 限定抽取范围

3. **索引构建与验证**
   - 运行 `graphrag index` 构建电梯故障图谱
   - 验证图谱质量：查看抽取的实体和关系是否符合预期
   - 测试典型查询：
     - "电梯报 E32 故障代码是什么原因？"（Local Search）
     - "门锁回路异常有哪些常见原因？"（Local Search）
     - "电梯困人的应急处理流程是什么？"（Local Search）
     - "过去最常见的故障类型有哪些？"（Global Search）

4. **迭代优化**
   - 根据查询结果调整 prompt 和参数
   - 补充缺失的知识文档
   - 优化 entity types 定义

**预期图谱结构示例**：
```
[故障代码E32] --表现为--> [门锁回路断开]
[门锁回路断开] --可能原因--> [门锁触点磨损]
[门锁触点磨损] --解决方案--> [更换门锁触点]
[门锁回路断开] --可能原因--> [门机控制器故障]
[门机控制器故障] --解决方案--> [检查门机控制器接线]
```

**目录结构**：
```
GraphRAGLearning/
├── phase3-elevator/
│   ├── input/           # 电梯故障文档
│   ├── prompts/         # 自定义 prompt 模板
│   ├── settings.yaml    # 领域适配配置
│   └── output/          # 索引输出
```

### 阶段 4：智能助手集成

**目标**：将 GraphRAG 查询能力封装为可交互的电梯故障分析助手。

**步骤**：

1. **对话接口**
   - Gradio 搭建对话界面（`gr.ChatInterface`）
   - 封装 GraphRAG 的 Local Search + Global Search
   - 自动选择查询模式：具体问题用 Local，综合性问题用 Global

2. **增强功能**（可选）
   - **引用溯源**：回答时显示信息来源文档片段
   - **图谱可视化**：用 NetworkX 可视化查询涉及的子图
   - **多轮对话**：维护对话上下文，支持追问

3. **最终产出**
   - 可运行的 Gradio Web 应用
   - 输入故障描述，输出诊断建议 + 知识来源

**目录结构**：
```
GraphRAGLearning/
├── phase4-assistant/
│   ├── app.py                # Gradio 应用
│   └── query_engine.py       # 查询引擎封装
```

## 最终项目结构

```
GraphRAGLearning/
├── phase2-demo/              # 阶段 2：入门 demo
│   ├── input/
│   ├── settings.yaml
│   ├── .env
│   └── output/
├── phase3-elevator/          # 阶段 3：电梯故障知识库
│   ├── input/
│   ├── prompts/
│   ├── settings.yaml
│   └── output/
├── phase4-assistant/         # 阶段 4：智能助手
│   ├── app.py
│   └── query_engine.py
└── docs/                     # 学习笔记
    └── superpowers/
        └── specs/
```

## 关键决策

| 决策点 | 选择 | 理由 |
|--------|------|------|
| 图谱框架 | Microsoft GraphRAG | 用户选择，自动化程度高，效果好 |
| LLM | 国内商业 API | 用户已有资源，OpenAI 兼容接口可直接对接 |
| 学习方式 | 案例驱动 | 用户偏好，先跑通再补理论 |
| 界面 | Gradio | 最少代码实现交互界面，聚焦核心功能 |
| 图谱可视化 | NetworkX | 轻量，满足学习和展示需求 |

## 风险与注意事项

1. **API 兼容性**：国内 API 的 OpenAI 兼容程度不一，可能需要适配层（如 `openai` 库设置 `base_url`）
2. **LLM 调用成本**：GraphRAG indexing 阶段需要大量 LLM 调用，建议先用小数据集测试
3. **数据质量**：图谱质量高度依赖输入文档质量，需要充分清洗和结构化
4. **Embedding 模型**：需确认所选国内 API 是否提供 Embedding 接口，或使用替代方案（如 sentence-transformers 本地模型）
