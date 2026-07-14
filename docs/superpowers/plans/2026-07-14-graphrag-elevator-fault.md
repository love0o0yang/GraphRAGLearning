# GraphRAG 电梯故障分析 - 实施计划

> **For agentic workers:** Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 系统性学习 Microsoft GraphRAG，构建一个可交互的电梯故障分析智能助手。

**Architecture:** 4 阶段渐进式学习。阶段 1 理解原理；阶段 2 用官方示例跑通 GraphRAG 全流程（indexing → query）；阶段 3 将电梯故障领域文档接入 GraphRAG 并调优；阶段 4 用 Gradio 封装为对话助手。核心流程为：文档 → LLM 抽取实体/关系 → 知识图谱 → 社区检测 → Local/Global Search 查询。

**Tech Stack:** Python 3.10+, Microsoft GraphRAG, 国内商业 LLM API (OpenAI 兼容接口), Gradio, LanceDB, NetworkX

---

## 阶段 1：GraphRAG 原理与核心概念

### Task 1: 学习 GraphRAG 核心论文与架构

**Files:**
- Create: `docs/notes/01-graphrag-principles.md`

- [ ] **Step 1: 阅读 GraphRAG 论文摘要与 Introduction**

访问 https://arxiv.org/abs/2404.16130 阅读论文 "From Local to Global: A Graph RAG Approach to Query-Focused Summarization"。
重点关注：
- 传统 RAG 的局限性（Section 1）
- GraphRAG 的核心贡献
- Local Search vs Global Search 的区别

- [ ] **Step 2: 阅读 GraphRAG 官方文档架构说明**

访问 https://microsoft.github.io/graphrag/ 阅读：
- Overview: 整体架构和工作流程
- Index Pipeline: indexing 阶段的各步骤（chunking → graph extraction → community detection → community reports）
- Query: Local Search、Global Search、Drift Search 三种查询模式

- [ ] **Step 3: 整理学习笔记**

在 `docs/notes/01-graphrag-principles.md` 中记录以下内容：
1. 传统 RAG vs GraphRAG 对比表
2. GraphRAG Indexing 流程图（用文本描述或 Mermaid）
3. Local Search / Global Search / Drift Search 的适用场景
4. 与电梯故障分析的关联思考

- [ ] **Step 4: Commit**

```bash
git add docs/notes/
git commit -m "docs: add GraphRAG principles learning notes"
```

---

## 阶段 2：环境搭建与跑通官方示例

### Task 2: 创建 Python 虚拟环境并安装 GraphRAG

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`

- [ ] **Step 1: 创建项目根目录配置文件**

创建 `.gitignore`：
```gitignore
# Python
__pycache__/
*.py[cod]
.venv/
*.egg-info/

# Environment
.env

# GraphRAG output (generated files)
**/output/
**/lancedb/

# IDE
.vscode/
.idea/
```

创建 `requirements.txt`：
```
graphrag>=2.0.0
python-dotenv>=1.0.0
pandas>=2.0.0
pyarrow>=14.0.0
gradio>=4.0.0
networkx>=3.0.0
matplotlib>=3.7.0
```

- [ ] **Step 2: 创建并激活虚拟环境**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Expected: 所有包安装成功，无报错。

- [ ] **Step 3: 验证安装**

```bash
graphrag --version
```

Expected: 输出版本号（如 `graphrag, version 2.x.x`）。

- [ ] **Step 4: Commit**

```bash
git add requirements.txt .gitignore
git commit -m "chore: init project with requirements and gitignore"
```

### Task 3: 初始化 GraphRAG Demo 项目并配置国内 API

**Files:**
- Create: `phase2-demo/settings.yaml`
- Create: `phase2-demo/.env.example`
- Create: `phase2-demo/input/book.txt`（下载）

- [ ] **Step 1: 初始化 phase2-demo 项目**

```bash
mkdir phase2-demo
cd phase2-demo
graphrag init
```

Expected: 生成 `settings.yaml`、`.env`、`input/` 目录和 `prompts/` 目录。

注意：`graphrag init` 会提示选择模型，选择 OpenAI 模式即可。

- [ ] **Step 2: 下载示例文本**

```bash
curl https://www.gutenberg.org/cache/epub/24022/pg24022.txt -o ./input/book.txt
```

如果 curl 不可用，手动下载该文件放入 `input/` 目录。

- [ ] **Step 3: 配置 .env 文件**

编辑 `phase2-demo/.env`（不提交到 git）：
```env
GRAPHRAG_API_KEY=your-api-key-here
GRAPHRAG_API_BASE=https://your-api-base-url/v1
```

创建 `.env.example` 作为模板（可提交）：
```env
GRAPHRAG_API_KEY=<your-api-key>
GRAPHRAG_API_BASE=<your-api-base-url>/v1
```

- [ ] **Step 4: 配置 settings.yaml 对接国内 API**

编辑 `phase2-demo/settings.yaml`，确保以下关键配置正确：

```yaml
completion_models:
  default_completion_model:
    api_key: ${GRAPHRAG_API_KEY}
    api_base: ${GRAPHRAG_API_BASE}
    model: qwen-plus  # 或你使用的国内模型名称
    type: openai_chat
    auth_method: api_key
    # 国内 API 可能不支持 JSON mode，如有问题设为 false
    model_supports_json: false

embedding_models:
  default_embedding_model:
    api_key: ${GRAPHRAG_API_KEY}
    api_base: ${GRAPHRAG_API_BASE}
    model: text-embedding-v3  # 或你使用的 embedding 模型名称
    type: openai_embedding
    auth_method: api_key
```

注意：
- 不同国内 API 的 `api_base` 格式不同，以实际为准
- 通义千问的 base_url 通常为 `https://dashscope.aliyuncs.com/compatible-mode/v1`
- 智谱的 base_url 通常为 `https://open.bigmodel.cn/api/paas/v4`
- `model_supports_json` 对于部分国内模型需要设为 `false`

- [ ] **Step 5: Commit**

```bash
cd ..
git add phase2-demo/settings.yaml phase2-demo/.env.example phase2-demo/prompts/
git commit -m "feat: init phase2-demo with domestic API config"
```

### Task 4: 运行 GraphRAG Indexing

**Files:**
- Generated: `phase2-demo/output/` 目录下的 parquet 文件

- [ ] **Step 1: 运行 indexing**

```bash
cd phase2-demo
graphrag index
```

Expected: 看到各 workflow 步骤依次完成：
```
├── Loading Input (InputFileType.text) ...
├── create_base_text_units
├── create_final_documents
├── extract_graph
├── finalize_graph
├── create_final_entities
├── create_final_relationships
├── create_final_text_units
├── create_base_entity_graph
├── create_communities
├── create_final_communities
├── create_community_reports
├── generate_text_embeddings
├── All workflows completed successfully
```

注意：此步骤会消耗较多 LLM API 调用。如果遇到 API 限流错误，在 `settings.yaml` 中降低并发数或添加重试配置。

- [ ] **Step 2: 验证输出文件**

```bash
dir output
```

Expected: 生成以下 parquet 文件：
- `entities.parquet`
- `relationships.parquet`
- `communities.parquet`
- `community_reports.parquet`
- `text_units.parquet`

以及 `lancedb/` 向量数据库目录。

- [ ] **Step 3: 检查图谱质量（可选脚本）**

创建 `phase2-demo/inspect_output.py`：
```python
import pandas as pd
from pathlib import Path

output_dir = Path("output")

# 查看实体
entities = pd.read_parquet(output_dir / "create_final_entities.parquet")
print(f"=== 实体总数: {len(entities)} ===")
print(entities[["name", "type", "description"]].head(10).to_string())

# 查看关系
relationships = pd.read_parquet(output_dir / "create_final_relationships.parquet")
print(f"\n=== 关系总数: {len(relationships)} ===")
print(relationships[["source", "target", "description"]].head(10).to_string())

# 查看社区
communities = pd.read_parquet(output_dir / "create_final_communities.parquet")
print(f"\n=== 社区总数: {len(communities)} ===")
print(communities.head().to_string())
```

运行：
```bash
python inspect_output.py
```

Expected: 输出实体、关系、社区的统计和样例数据。

- [ ] **Step 4: Commit**

```bash
git add phase2-demo/inspect_output.py
git commit -m "feat: add output inspection script"
```

### Task 5: 测试 Local Search 和 Global Search

**Files:**
- Create: `phase2-demo/test_query.py`

- [ ] **Step 1: 用 CLI 测试 Global Search**

```bash
cd phase2-demo
graphrag query "What are the top themes in this story?"
```

Expected: 返回关于故事主题的综合分析回答。

- [ ] **Step 2: 用 CLI 测试 Local Search**

```bash
graphrag query "Who is Scrooge and what are his main relationships?" --method local
```

Expected: 返回关于 Scrooge 的具体信息和关系描述。

- [ ] **Step 3: 创建 Python 查询测试脚本**

创建 `phase2-demo/test_query.py`：
```python
import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from graphrag.api import global_search, local_search
from graphrag.config.create_graphrag_config import create_graphrag_config
import yaml

ROOT_DIR = Path(".")
load_dotenv(ROOT_DIR / ".env")

# 加载配置
with open(ROOT_DIR / "settings.yaml", encoding="utf-8") as f:
    yaml_content = f.read()
    yaml_content = os.path.expandvars(yaml_content)
    settings = yaml.safe_load(yaml_content)

config = create_graphrag_config(values=settings, root_dir=str(ROOT_DIR))

# 加载索引数据
output_dir = ROOT_DIR / config.output.base_dir
entities = pd.read_parquet(output_dir / "create_final_entities.parquet")
relationships = pd.read_parquet(output_dir / "create_final_relationships.parquet")
communities = pd.read_parquet(output_dir / "create_final_communities.parquet")
community_reports = pd.read_parquet(output_dir / "create_final_community_reports.parquet")
text_units = pd.read_parquet(output_dir / "create_final_text_units.parquet")


async def run_global_query(query: str) -> str:
    """执行 Global Search 查询"""
    response, context = await global_search(
        config=config,
        entities=entities,
        communities=communities,
        community_reports=community_reports,
        text_units=text_units,
        relationships=relationships,
        query=query,
        response_type="Multiple Paragraphs",
    )
    return response


async def run_local_query(query: str) -> str:
    """执行 Local Search 查询"""
    response, context = await local_search(
        config=config,
        entities=entities,
        communities=communities,
        community_reports=community_reports,
        text_units=text_units,
        relationships=relationships,
        query=query,
        response_type="Multiple Paragraphs",
    )
    return response


async def main():
    # Global Search 测试
    print("=" * 60)
    print("GLOBAL SEARCH: What are the top themes in this story?")
    print("=" * 60)
    global_answer = await run_global_query("What are the top themes in this story?")
    print(global_answer)

    # Local Search 测试
    print("\n" + "=" * 60)
    print("LOCAL SEARCH: Who is Scrooge?")
    print("=" * 60)
    local_answer = await run_local_query("Who is Scrooge and what are his main relationships?")
    print(local_answer)


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 4: 运行测试脚本**

```bash
python test_query.py
```

Expected: 分别输出 Global Search 和 Local Search 的回答。
对比两种模式的回答差异：
- Global Search 倾向于综合概括
- Local Search 倾向于具体实体相关的细节

- [ ] **Step 5: Commit**

```bash
git add phase2-demo/test_query.py
git commit -m "feat: add query test script with local and global search"
```

---

## 阶段 3：电梯故障领域落地

### Task 6: 准备电梯故障领域文档

**Files:**
- Create: `phase3-elevator/input/` 目录及文档文件

- [ ] **Step 1: 创建 phase3-elevator 项目结构**

```bash
mkdir -p phase3-elevator/input phase3-elevator/prompts
```

- [ ] **Step 2: 准备电梯故障知识文档**

在 `phase3-elevator/input/` 目录下创建以下示例文档（可根据实际资料替换或补充）：

**文件 1: `phase3-elevator/input/fault_codes.txt`** - 故障代码表
```
电梯常见故障代码及说明

E01 - 门锁回路故障
故障现象：电梯无法启动，门锁指示灯不亮。
可能原因：门锁触点磨损、门锁弹簧断裂、门锁接线松动。
解决方案：检查门锁触点是否磨损，更换损坏的门锁部件，紧固接线端子。

E02 - 安全回路断开
故障现象：电梯急停，安全回路指示灯熄灭。
可能原因：安全钳动作、限速器动作、缓冲器开关动作、急停按钮被按下。
解决方案：逐一检查安全回路各开关状态，复位动作的安全装置，检查线路连接。

E03 - 变频器故障
故障现象：电梯运行抖动或无法启动，变频器报警。
可能原因：变频器参数设置错误、IGBT模块损坏、散热风扇故障。
解决方案：检查变频器参数，更换损坏的IGBT模块，清洁散热系统。

E04 - 编码器故障
故障现象：电梯平层不准或运行速度异常。
可能原因：编码器损坏、编码器接线错误、编码器与主机连接松动。
解决方案：检查编码器信号输出，重新接线，紧固连接部件。

E05 - 通讯故障
故障现象：轿厢显示异常或内外呼梯无响应。
可能原因：通讯线路断路、通讯板损坏、干扰信号。
解决方案：检查通讯线路连通性，更换通讯板，加装屏蔽措施。
```

**文件 2: `phase3-elevator/input/emergency_procedures.txt`** - 应急处理流程
```
电梯困人应急处理流程

1. 接报与确认
接到困人报告后，立即通过监控或对讲系统确认被困人员情况，安抚被困人员情绪，告知正在组织救援。

2. 通知救援
通知电梯维保人员和物业管理人员，说明困人位置和基本情况。如维保人员无法及时到达，联系消防救援。

3. 现场处置
到达现场后：
- 确认电梯停靠位置
- 切断电梯主电源
- 使用三角钥匙打开层门
- 协助被困人员安全离开
- 注意：严禁在电梯运行中强行开门

4. 故障排查
困人解救后，对电梯进行全面检查：
- 检查门锁回路是否正常
- 检查安全回路各开关状态
- 检查通讯系统是否正常
- 测试电梯运行是否平稳

5. 记录与报告
详细记录困人时间、原因、处理过程和后续整改措施，上报物业管理部门。
```

**文件 3: `phase3-elevator/input/maintenance_guide.txt`** - 维护保养指南
```
电梯日常维护保养要点

门系统维护：
- 每月检查门锁触点磨损情况，磨损超过2mm需更换
- 检查门机皮带张紧度，过松或过紧都会影响开关门
- 清洁门导轨，涂抹适量润滑油
- 检查门刀与地坎间隙，标准值5-8mm

曳引系统维护：
- 每季度检查曳引绳磨损情况，断丝超过标准需更换
- 检查曳引轮槽磨损，不均匀磨损需更换曳引轮
- 检查制动器间隙，标准值0.15-0.25mm
- 检查减速箱油位和油质

控制系统维护：
- 检查控制柜内各接触器、继电器工作状态
- 清洁变频器散热风扇和滤网
- 检查各接线端子紧固情况
- 备份控制器参数设置

安全装置检查：
- 每月测试限速器动作速度
- 每季度检查安全钳楔块间隙
- 每半年测试缓冲器压缩行程
- 每年进行载荷试验
```

**文件 4: `phase3-elevator/input/common_problems.txt`** - 常见问题与排查
```
电梯运行常见问题排查

问题：电梯运行时有异响
排查步骤：
1. 判断异响来源位置（轿厢、井道、机房）
2. 轿厢异响：检查轿厢壁板固定、风扇、照明
3. 井道异响：检查导轨润滑、导靴磨损、对重块固定
4. 机房异响：检查曳引机轴承、减速箱齿轮、制动器

问题：电梯平层不准确
排查步骤：
1. 检查平层感应器位置是否偏移
2. 检查编码器信号是否正常
3. 检查制动器制动效果
4. 检查变频器减速参数设置
5. 检查曳引绳是否存在打滑

问题：电梯开关门异常
排查步骤：
1. 检查光幕或安全触板是否灵敏
2. 检查门机控制器参数设置
3. 检查门锁触点接触是否良好
4. 检查地坎是否有异物卡阻
5. 检查门机皮带和传动部件

问题：电梯频繁死机
排查步骤：
1. 检查供电电压是否稳定
2. 检查控制柜散热是否良好
3. 检查各接插件连接是否可靠
4. 查看故障记录分析死机规律
5. 检查通讯线路是否存在干扰
```

- [ ] **Step 3: 初始化 GraphRAG 项目**

```bash
cd phase3-elevator
graphrag init
```

- [ ] **Step 4: 配置 .env 文件**

复制 `phase2-demo/.env` 的内容到 `phase3-elevator/.env`（使用相同的 API 配置）。

- [ ] **Step 5: Commit**

```bash
cd ..
git add phase3-elevator/input/ phase3-elevator/prompts/ phase3-elevator/settings.yaml phase3-elevator/.env.example
git commit -m "feat: add elevator fault domain documents and init graphrag project"
```

### Task 7: 配置领域适配（Entity Extraction Prompt 调优）

**Files:**
- Modify: `phase3-elevator/prompts/extract_graph.txt`
- Modify: `phase3-elevator/settings.yaml`

- [ ] **Step 1: 自定义实体抽取 Prompt**

编辑 `phase3-elevator/prompts/extract_graph.txt`，在原有 prompt 基础上增加电梯领域引导：

在 prompt 的 entity_types 部分添加电梯领域类型：
```
Entity Types to identify: 故障代码, 故障现象, 部件名称, 故障原因, 解决方案, 维护操作, 安全装置, 检查项目
```

在 prompt 的示例部分（如果有 few-shot 区域）添加电梯领域示例：
```
Example entities:
("故障代码E01"{tuple_delimiter}故障代码{tuple_delimiter}门锁回路故障，电梯无法启动)
("门锁触点"{tuple_delimiter}部件名称{tuple_delimiter}门锁系统中的接触部件，磨损会导致门锁回路断开)
("门锁回路断开"{tuple_delimiter}故障现象{tuple_delimiter}电梯门锁电路不通，电梯无法启动运行)
("更换门锁触点"{tuple_delimiter}解决方案{tuple_delimiter}拆卸旧触点，安装新触点，测试门锁回路通断)
```

- [ ] **Step 2: 配置 settings.yaml 领域参数**

编辑 `phase3-elevator/settings.yaml`，关键配置：

```yaml
completion_models:
  default_completion_model:
    api_key: ${GRAPHRAG_API_KEY}
    api_base: ${GRAPHRAG_API_BASE}
    model: qwen-plus  # 同 phase2 配置
    type: openai_chat
    auth_method: api_key
    model_supports_json: false

embedding_models:
  default_embedding_model:
    api_key: ${GRAPHRAG_API_KEY}
    api_base: ${GRAPHRAG_API_BASE}
    model: text-embedding-v3  # 同 phase2 配置
    type: openai_embedding
    auth_method: api_key

extract_graph:
  entity_types:
    - 故障代码
    - 故障现象
    - 部件名称
    - 故障原因
    - 解决方案
    - 维护操作
    - 安全装置
    - 检查项目

chunking:
  size: 1200
  overlap: 100

cluster_graph:
  max_cluster_size: 50
```

注意：
- `entity_types` 限定了 LLM 抽取的实体范围，使图谱更聚焦
- `chunking.size` 控制文本分块大小，1200 token 适合中文技术文档
- `cluster_graph.max_cluster_size` 控制社区粒度，50 适合中小规模文档

- [ ] **Step 3: Commit**

```bash
git add phase3-elevator/prompts/ phase3-elevator/settings.yaml
git commit -m "feat: configure domain-adapted entity extraction for elevator faults"
```

### Task 8: 构建电梯故障知识图谱

**Files:**
- Generated: `phase3-elevator/output/` 下的 parquet 文件

- [ ] **Step 1: 运行 indexing**

```bash
cd phase3-elevator
graphrag index
```

Expected: 所有 workflow 步骤完成，生成 `output/` 目录。

- [ ] **Step 2: 检查图谱质量**

创建 `phase3-elevator/inspect_graph.py`：
```python
import pandas as pd
from pathlib import Path

output_dir = Path("output")

# 检查实体
entities = pd.read_parquet(output_dir / "create_final_entities.parquet")
print(f"=== 实体总数: {len(entities)} ===")
print("\n实体类型分布:")
print(entities["type"].value_counts().to_string())
print("\n实体样例:")
print(entities[["name", "type", "description"]].head(20).to_string())

# 检查关系
relationships = pd.read_parquet(output_dir / "create_final_relationships.parquet")
print(f"\n=== 关系总数: {len(relationships)} ===")
print("\n关系样例:")
print(relationships[["source", "target", "description", "weight"]].head(20).to_string())

# 检查社区
communities = pd.read_parquet(output_dir / "create_final_communities.parquet")
print(f"\n=== 社区总数: {len(communities)} ===")

# 检查社区报告
reports = pd.read_parquet(output_dir / "create_final_community_reports.parquet")
print(f"\n=== 社区报告数: {len(reports)} ===")
if len(reports) > 0:
    print("\n社区报告样例:")
    print(reports[["title", "summary"]].head(5).to_string())
```

运行：
```bash
python inspect_graph.py
```

验证标准：
- 实体类型应包含：故障代码、故障现象、部件名称、故障原因、解决方案等
- 关系应体现：故障代码→故障现象→故障原因→解决方案 的链路
- 社区数量应合理（4 篇文档预期 5-15 个社区）

- [ ] **Step 3: 如果图谱质量不佳，迭代调优**

常见问题及解决方案：
1. 实体类型识别不准 → 修改 `prompts/extract_graph.txt` 中的示例
2. 实体太少 → 增大 `chunking.size` 或降低 entity_types 限制
3. 社区太大 → 降低 `cluster_graph.max_cluster_size`
4. 中文乱码 → 检查 `settings.yaml` 中 `input.encoding` 是否设为 `utf-8`

调优后重新运行：
```bash
graphrag index --resume  # 可从缓存恢复，加速迭代
```

- [ ] **Step 4: Commit**

```bash
git add phase3-elevator/inspect_graph.py
git commit -m "feat: build elevator fault knowledge graph and inspection script"
```

### Task 9: 测试电梯故障查询

**Files:**
- Create: `phase3-elevator/test_elevator_query.py`

- [ ] **Step 1: 创建查询测试脚本**

创建 `phase3-elevator/test_elevator_query.py`：
```python
import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from graphrag.api import global_search, local_search
from graphrag.config.create_graphrag_config import create_graphrag_config
import yaml

ROOT_DIR = Path(".")
load_dotenv(ROOT_DIR / ".env")

with open(ROOT_DIR / "settings.yaml", encoding="utf-8") as f:
    yaml_content = f.read()
    yaml_content = os.path.expandvars(yaml_content)
    settings = yaml.safe_load(yaml_content)

config = create_graphrag_config(values=settings, root_dir=str(ROOT_DIR))
output_dir = ROOT_DIR / config.output.base_dir

entities = pd.read_parquet(output_dir / "create_final_entities.parquet")
relationships = pd.read_parquet(output_dir / "create_final_relationships.parquet")
communities = pd.read_parquet(output_dir / "create_final_communities.parquet")
community_reports = pd.read_parquet(output_dir / "create_final_community_reports.parquet")
text_units = pd.read_parquet(output_dir / "create_final_text_units.parquet")


async def query_local(question: str) -> str:
    response, _ = await local_search(
        config=config, entities=entities, communities=communities,
        community_reports=community_reports, text_units=text_units,
        relationships=relationships, query=question,
        response_type="Multiple Paragraphs",
    )
    return response


async def query_global(question: str) -> str:
    response, _ = await global_search(
        config=config, entities=entities, communities=communities,
        community_reports=community_reports, text_units=text_units,
        relationships=relationships, query=question,
        response_type="Multiple Paragraphs",
    )
    return response


async def main():
    # Local Search 测试 - 具体故障诊断
    local_questions = [
        "电梯报E01故障代码是什么原因？如何解决？",
        "门锁触点磨损会导致什么问题？",
        "电梯困人后应该怎么处理？",
        "变频器故障有哪些表现和解决方案？",
    ]

    for q in local_questions:
        print(f"\n{'='*60}")
        print(f"LOCAL: {q}")
        print(f"{'='*60}")
        answer = await query_local(q)
        print(answer)

    # Global Search 测试 - 综合性问题
    global_questions = [
        "电梯日常维护需要关注哪些关键系统？",
        "电梯最常见的故障类型有哪些？",
    ]

    for q in global_questions:
        print(f"\n{'='*60}")
        print(f"GLOBAL: {q}")
        print(f"{'='*60}")
        answer = await query_global(q)
        print(answer)


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 2: 运行查询测试**

```bash
python test_elevator_query.py
```

验证标准：
- Local Search 应能回答具体故障代码的原因和解决方案
- Global Search 应能综合概括维护要点和故障类型
- 回答应引用知识库中的具体信息

- [ ] **Step 3: 记录测试结果，评估图谱质量**

根据回答质量评分（1-5 分）并记录到 `phase3-elevator/evaluation_notes.txt`：
- 故障代码查询准确度
- 因果链路完整性（故障→原因→方案）
- 综合性问题的覆盖面

- [ ] **Step 4: Commit**

```bash
git add phase3-elevator/test_elevator_query.py phase3-elevator/evaluation_notes.txt
git commit -m "feat: test elevator fault queries and evaluate graph quality"
```

---

## 阶段 4：智能助手集成

### Task 10: 封装 GraphRAG 查询引擎

**Files:**
- Create: `phase4-assistant/query_engine.py`
- Create: `phase4-assistant/__init__.py`

- [ ] **Step 1: 创建查询引擎模块**

创建 `phase4-assistant/query_engine.py`：
```python
import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import yaml
from graphrag.api import global_search, local_search
from graphrag.config.create_graphrag_config import create_graphrag_config


class ElevatorFaultAssistant:
    """电梯故障分析智能助手 - 基于 GraphRAG 查询引擎"""

    def __init__(self, root_dir: str = "../phase3-elevator"):
        self.root_dir = Path(root_dir)
        load_dotenv(self.root_dir / ".env")

        # 加载配置
        with open(self.root_dir / "settings.yaml", encoding="utf-8") as f:
            yaml_content = f.read()
            yaml_content = os.path.expandvars(yaml_content)
            settings = yaml.safe_load(yaml_content)

        self.config = create_graphrag_config(
            values=settings, root_dir=str(self.root_dir)
        )

        # 加载索引数据
        output_dir = self.root_dir / self.config.output.base_dir
        self.entities = pd.read_parquet(output_dir / "create_final_entities.parquet")
        self.relationships = pd.read_parquet(
            output_dir / "create_final_relationships.parquet"
        )
        self.communities = pd.read_parquet(
            output_dir / "create_final_communities.parquet"
        )
        self.community_reports = pd.read_parquet(
            output_dir / "create_final_community_reports.parquet"
        )
        self.text_units = pd.read_parquet(
            output_dir / "create_final_text_units.parquet"
        )

    def _classify_query(self, query: str) -> str:
        """简单分类：判断使用 local 还是 global search。
        包含具体故障代码、部件名称等关键词时用 local，否则用 global。
        """
        local_keywords = [
            "E0", "故障代码", "原因", "怎么解决", "如何处理",
            "什么导致", "排查", "检修", "更换",
        ]
        if any(kw in query for kw in local_keywords):
            return "local"
        return "global"

    async def _local_search(self, query: str) -> str:
        response, _ = await local_search(
            config=self.config,
            entities=self.entities,
            communities=self.communities,
            community_reports=self.community_reports,
            text_units=self.text_units,
            relationships=self.relationships,
            query=query,
            response_type="Multiple Paragraphs",
        )
        return response

    async def _global_search(self, query: str) -> str:
        response, _ = await global_search(
            config=self.config,
            entities=self.entities,
            communities=self.communities,
            community_reports=self.community_reports,
            text_units=self.text_units,
            relationships=self.relationships,
            query=query,
            response_type="Multiple Paragraphs",
        )
        return response

    async def ask(self, query: str) -> dict:
        """处理用户查询，自动选择搜索模式并返回结果。
        返回格式: {"answer": str, "search_mode": str}
        """
        mode = self._classify_query(query)
        if mode == "local":
            answer = await self._local_search(query)
        else:
            answer = await self._global_search(query)
        return {"answer": answer, "search_mode": mode}

    def chat(self, query: str) -> dict:
        """同步接口，供 Gradio 调用"""
        return asyncio.run(self.ask(query))
```

- [ ] **Step 2: 创建 __init__.py**

创建 `phase4-assistant/__init__.py`：
```python
from .query_engine import ElevatorFaultAssistant

__all__ = ["ElevatorFaultAssistant"]
```

- [ ] **Step 3: 快速验证查询引擎**

创建 `phase4-assistant/test_engine.py`：
```python
import sys
sys.path.insert(0, ".")
from query_engine import ElevatorFaultAssistant

assistant = ElevatorFaultAssistant(root_dir="../phase3-elevator")

# 测试 local search
result = assistant.chat("电梯报E01故障代码是什么原因？")
print(f"[{result['search_mode']}] {result['answer']}")

# 测试 global search
result = assistant.chat("电梯维护需要关注哪些方面？")
print(f"[{result['search_mode']}] {result['answer']}")
```

运行：
```bash
cd phase4-assistant
python test_engine.py
```

Expected: 两次查询分别返回 local 和 global 模式的回答。

- [ ] **Step 4: Commit**

```bash
git add phase4-assistant/query_engine.py phase4-assistant/__init__.py phase4-assistant/test_engine.py
git commit -m "feat: add elevator fault query engine with auto search mode selection"
```

### Task 11: 搭建 Gradio 对话界面

**Files:**
- Create: `phase4-assistant/app.py`

- [ ] **Step 1: 创建 Gradio 应用**

创建 `phase4-assistant/app.py`：
```python
import sys
import gradio as gr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from query_engine import ElevatorFaultAssistant

# 初始化助手
ELEVATOR_DATA_DIR = str(Path(__file__).parent.parent / "phase3-elevator")
assistant = ElevatorFaultAssistant(root_dir=ELEVATOR_DATA_DIR)

SYSTEM_MESSAGE = """你是电梯故障分析智能助手，基于电梯维修知识库为用户提供故障诊断和维护建议。
请用专业但易懂的语言回答问题，必要时引用具体的故障代码和维护标准。"""


def chat(message: str, history: list[dict]) -> str:
    """处理用户消息"""
    result = assistant.chat(message)
    mode_tag = f"[{result['search_mode'].upper()} Search]"
    return f"{mode_tag}\n\n{result['answer']}"


# 构建 Gradio 界面
with gr.Blocks(
    title="电梯故障分析智能助手",
    theme=gr.themes.Soft(),
) as demo:
    gr.Markdown(
        """
        # 电梯故障分析智能助手
        基于 GraphRAG 知识图谱，为您提供电梯故障诊断和维护建议。

        **您可以这样提问：**
        - 具体故障：「电梯报 E01 故障代码是什么原因？」
        - 故障排查：「电梯运行有异响怎么排查？」
        - 综合问题：「电梯日常维护需要关注哪些方面？」
        """
    )

    chatbot = gr.ChatInterface(
        fn=chat,
        type="messages",
        examples=[
            "电梯报E01故障代码是什么原因？如何解决？",
            "电梯困人后应急处理流程是什么？",
            "变频器故障有哪些表现？",
            "电梯日常维护需要关注哪些关键系统？",
            "门锁系统需要怎么维护？",
        ],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
```

- [ ] **Step 2: 运行 Gradio 应用**

```bash
cd phase4-assistant
python app.py
```

Expected: 终端输出 `Running on local URL: http://0.0.0.0:7860`，浏览器打开后可使用对话界面。

测试用例：
1. 输入 "电梯报E01故障代码是什么原因？" → 应返回具体故障分析
2. 输入 "电梯日常维护需要关注哪些关键系统？" → 应返回综合性建议
3. 点击示例问题 → 应正常响应

- [ ] **Step 3: Commit**

```bash
git add phase4-assistant/app.py
git commit -m "feat: add Gradio chat interface for elevator fault assistant"
```

### Task 12: 最终验证与项目收尾

**Files:**
- Create: `phase4-assistant/README.md`（简要使用说明）

- [ ] **Step 1: 端到端测试**

从头验证完整流程：
```bash
# 1. 确认虚拟环境激活
.venv\Scripts\activate

# 2. 确认 phase3 索引完好
cd phase3-elevator
graphrag query "电梯困人怎么处理？"

# 3. 启动助手
cd ../phase4-assistant
python app.py
```

在浏览器中测试全部示例问题，确认回答合理。

- [ ] **Step 2: 创建使用说明**

创建 `phase4-assistant/README.md`：
```markdown
# 电梯故障分析智能助手

基于 Microsoft GraphRAG 构建的电梯故障分析智能助手。

## 快速启动

1. 激活虚拟环境：
   ```bash
   .venv\\Scripts\\activate
   ```

2. 配置 API（首次使用）：
   - 编辑 `phase3-elevator/.env`，填入你的 API Key 和 Base URL

3. 构建知识图谱索引（首次使用或更新文档后）：
   ```bash
   cd phase3-elevator
   graphrag index
   ```

4. 启动助手：
   ```bash
   cd phase4-assistant
   python app.py
   ```

5. 浏览器访问 http://localhost:7860
```

- [ ] **Step 3: 最终 Commit**

```bash
git add -A
git commit -m "feat: complete elevator fault analysis assistant project"
```

---

## 依赖关系

```
Task 1 (原理学习)
  └── Task 2 (环境搭建)
       └── Task 3 (初始化 + API 配置)
            └── Task 4 (Indexing)
                 └── Task 5 (查询测试)
                      └── Task 6 (电梯文档准备)
                           └── Task 7 (领域适配)
                                └── Task 8 (构建图谱)
                                     └── Task 9 (查询测试)
                                          └── Task 10 (查询引擎)
                                               └── Task 11 (Gradio)
                                                    └── Task 12 (收尾)
```

所有任务严格串行，每步依赖前一步的产出。

## 预期产出总览

| 阶段 | 产出 | 验证方式 |
|------|------|----------|
| 阶段 1 | `docs/notes/01-graphrag-principles.md` 学习笔记 | 覆盖论文核心观点 |
| 阶段 2 | `phase2-demo/` 可运行的 indexing + query demo | CLI 和 Python 脚本均能返回结果 |
| 阶段 3 | `phase3-elevator/` 电梯故障知识图谱 + 查询验证 | 故障代码查询准确，因果链完整 |
| 阶段 4 | `phase4-assistant/` Gradio 对话助手 | 浏览器中可交互问答 |
