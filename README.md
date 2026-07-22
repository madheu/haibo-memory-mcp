# Haibo Memory MCP

轻量级 TF-IDF 记忆系统，通过 [MCP（Model Context Protocol）](https://modelcontextprotocol.io/) 暴露为 AI Agent 可调用的记忆工具。

**适用于海波（Haibo）研究项目**：存实验记录、理论发现、代码调试笔记，支持情感效价 + 时间衰减 + 意图目标加权检索。

## 架构

```
AI Agent
    │
    ├── store_memory          — 存一条记忆（带情感和元数据）
    ├── retrieve_memories     — 语义检索最相关记忆
    ├── list_recent_memories  — 列出最近记忆
    ├── get_memory_stats      — 统计信息
    ├── search_by_emotion     — 按情感效价范围检索
    ├── delete_oldest_memories— 释放空间
    └── update_memory_config  — 运行时更新参数
            │
            ▼
    HaiboMemoryStore
        ├── TF-IDF Bag-of-Words Embedder（纯 Python，512 维）
        ├── JSON 文件持久化
        ├── 时间衰减（默认 λ=0.01）
        └── 情感增强（默认 boost=0.3）
```

## 积分公式

```
score = (query_similarity + goal_similarity) × exp(-λ·Δt) × (1 + |valence|·boost)
```

## MCP 工具

| 工具 | 作用 | 关键参数 |
|------|------|----------|
| `store_memory` | 存一条记忆 | text, emotional_valence?, metadata? |
| `retrieve_memories` | 语义检索 | query, intent_goals?, top_k?, min_score? |
| `list_recent_memories` | 列出最近 N 条 | n? |
| `get_memory_stats` | 统计信息 | — |
| `search_by_emotion` | 按情感检索 | min_valence?, max_valence?, top_k? |
| `delete_oldest_memories` | 删除最旧 N 条 | n |
| `update_memory_config` | 运行时更新参数 | time_decay_lambda?, emotional_boost? |

## 快速开始

```bash
pip install mcp anyio
python haibo_memory_server.py
pip install pytest
pytest test_haibo_memory.py -v
```

## 环境变量

| 变量 | 默认值 |
|------|--------|
| `HAIBO_MEMORY_PATH` | `../data/haibo_memory.json` |
| `HAIBO_TIME_DECAY` | 0.01 |
| `HAIBO_EMOTIONAL_BOOST` | 0.3 |

Apache 2.0
