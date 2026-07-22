"""
Haibo Memory MCP Server

Mounts Haibo's persistent memory (with emotional valence + time decay scoring)
as MCP tools for Hermes Agent. Config once, auto-connects every session.

Storage: tiered disk persistence via JSON (mirrors TieredMemory's cold layer).
Embedder: lightweight TF-IDF bag-of-words (pure Python, no torch).

Environment variables:
  HAIBO_MEMORY_PATH   — path to JSON storage (default: ../data/haibo_memory.json)
  HAIBO_TIME_DECAY    — time decay lambda  (default: 0.01)
  HAIBO_EMOTIONAL_BOOST — emotional boost  (default: 0.1)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.types import Tool, TextContent


# ──────────────────────────────────────────────────────────
# Data Models (mirrors core/memory.py MemoryEntry)
# ──────────────────────────────────────────────────────────


@dataclass
class MemoryEntry:
    text: str
    timestamp: str  # ISO format for JSON serialization
    emotional_valence: float = 0.0  # -1 .. 1
    metadata: dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────
# Lightweight Embedder (bag-of-words + TF-IDF, no torch)
# ──────────────────────────────────────────────────────────


class SimpleEmbedder:
    """TF-IDF weighted bag-of-words embedder.

    Dimension-addressable via stable hashing so the same token always
    maps to the same dimension. L2-normalized output.

    For production, swap in sentence-transformers or a real embedder.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self._doc_freq: Counter = Counter()
        self._total_docs = 0

    # ── public ──

    def embed(self, text: str) -> list[float]:
        tokens = self._tokenize(text)
        vec = [0.0] * self.dim
        tf = Counter(tokens)
        max_tf = max(tf.values()) if tf else 1
        for token, count in tf.items():
            dim_idx = self._hash_token(token)
            tf_weight = count / max_tf
            idf = self._idf(token)
            vec[dim_idx] += tf_weight * idf
        return self._l2_normalize(vec)

    def update_vocab(self, text: str) -> None:
        """Update document-frequency stats (call after storing)."""
        tokens = set(self._tokenize(text))
        for token in tokens:
            self._doc_freq[token] += 1
        self._total_docs += 1

    # ── internals ──

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize with CJK bigrams for semantic overlap.

        - CJK runs → overlapping character bigrams ("海波记忆" → ["海波","波记","记忆"])
        - ASCII runs → word tokens ("MCPTest" → ["mcptest"])
        - Single ASCII chars are dropped; CJK bigrams are always len=2.
        """
        tokens: list[str] = []
        for m in re.finditer(r"[\u4e00-\u9fff]+", text):
            s = m.group()
            for i in range(len(s) - 1):
                tokens.append(s[i : i + 2])
        for m in re.finditer(r"[a-zA-Z0-9_]+", text):
            token = m.group().lower()
            if len(token) >= 2:
                tokens.append(token)
        return tokens

    def _hash_token(self, token: str) -> int:
        """SHA-256 based hashing to avoid collisions in 512-dim space."""
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % self.dim

    def _idf(self, token: str) -> float:
        if self._total_docs == 0:
            return 1.0
        df = self._doc_freq.get(token, 0)
        return math.log((self._total_docs + 1) / (df + 1)) + 1

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return vec
        return [v / norm for v in vec]


# ──────────────────────────────────────────────────────────
# Persistent Memory Store (mirrors TieredMemory scoring)
# ──────────────────────────────────────────────────────────


class HaiboMemoryStore:
    """Disk-backed memory store with Haibo's scoring formula.

    Scoring:
      score = (sim_query + sim_goal) × exp(-λ·Δt) × (1 + |valence|·boost)
    """

    def __init__(
        self,
        storage_path: str = "",
        time_decay_lambda: float = 0.01,
        emotional_boost: float = 0.1,
        embed_dim: int = 512,
    ) -> None:
        if not storage_path:
            default_dir = Path(__file__).resolve().parent.parent / "data"
            default_dir.mkdir(parents=True, exist_ok=True)
            storage_path = str(default_dir / "haibo_memory.json")

        self.storage_path = Path(storage_path)
        self.time_decay_lambda = time_decay_lambda
        self.emotional_boost = emotional_boost
        self.embedder = SimpleEmbedder(dim=embed_dim)

        self.entries: list[MemoryEntry] = []
        self._vectors: list[list[float]] = []

        # Thread safety
        self._lock = threading.Lock()

        # Emotion bucket index: key = "pos"|"neg"|"neu", value = list of indices
        self._emotion_buckets: dict[str, list[int]] = {"pos": [], "neg": [], "neu": []}

        self._load_from_disk()
        self._rebuild_emotion_buckets()

    # ── CRUD ──

    def store(
        self,
        text: str,
        emotional_valence: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        entry = MemoryEntry(
            text=text,
            timestamp=datetime.now(timezone.utc).isoformat(),
            emotional_valence=max(-1.0, min(1.0, emotional_valence)),
            metadata=metadata or {},
        )
        vec = self.embedder.embed(text)

        with self._lock:
            self.entries.append(entry)
            self._vectors.append(vec)
            self._add_to_emotion_bucket(len(self.entries) - 1, entry.emotional_valence)
            self.embedder.update_vocab(text)
            self._save_to_disk()

        return entry

    def retrieve(
        self,
        query: str,
        intent_goals: list[str] | None = None,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        if not self.entries:
            return []

        query_vec = self.embedder.embed(query)
        goal_text = " ".join(intent_goals) if intent_goals else query
        goal_vec = self.embedder.embed(goal_text)

        now = datetime.now(timezone.utc)
        scored: list[tuple[int, float]] = []

        for i, (entry, vec) in enumerate(zip(self.entries, self._vectors)):
            sim_query = self._cos_sim(query_vec, vec)
            sim_goal = self._cos_sim(goal_vec, vec)

            try:
                ts = datetime.fromisoformat(entry.timestamp)
            except Exception:
                ts = now
            dt_seconds = (now - ts).total_seconds()
            time_decay = math.exp(-self.time_decay_lambda * dt_seconds)

            emotional_weight = 1.0 + abs(entry.emotional_valence) * self.emotional_boost

            score = (sim_query + sim_goal) * time_decay * emotional_weight
            if score >= min_score:
                scored.append((i, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            {
                "text": self.entries[i].text,
                "timestamp": self.entries[i].timestamp,
                "emotional_valence": self.entries[i].emotional_valence,
                "metadata": self.entries[i].metadata,
                "score": round(score, 4),
            }
            for i, score in scored[:top_k]
        ]

    def delete_oldest(self, n: int = 1) -> int:
        """Delete the oldest n entries (by timestamp). Returns count deleted."""
        if n <= 0 or not self.entries:
            return 0

        with self._lock:
            with_timestamps = sorted(
                enumerate(self.entries),
                key=lambda x: x[1].timestamp,
            )
            delete_indices = sorted(i for i, _ in with_timestamps[:n])
            for idx in reversed(delete_indices):
                del self.entries[idx]
                del self._vectors[idx]
            self._rebuild_emotion_buckets()
            self._save_to_disk()
            return len(delete_indices)

    # ── emotion bucket helpers ──

    @staticmethod
    def _emotion_bucket(valence: float) -> str:
        if valence > 0.1:
            return "pos"
        elif valence < -0.1:
            return "neg"
        return "neu"

    def _add_to_emotion_bucket(self, idx: int, valence: float) -> None:
        self._emotion_buckets[self._emotion_bucket(valence)].append(idx)

    def _rebuild_emotion_buckets(self) -> None:
        self._emotion_buckets = {"pos": [], "neg": [], "neu": []}
        for i, e in enumerate(self.entries):
            self._emotion_buckets[self._emotion_bucket(e.emotional_valence)].append(i)

    # ── queries ──

    def list_recent(self, n: int = 10) -> list[dict[str, Any]]:
        sorted_entries = sorted(
            enumerate(self.entries),
            key=lambda x: x[1].timestamp,
            reverse=True,
        )[:n]
        return [
            {
                "text": e.text,
                "timestamp": e.timestamp,
                "emotional_valence": e.emotional_valence,
                "metadata": e.metadata,
            }
            for _, e in sorted_entries
        ]

    def get_stats(self) -> dict[str, Any]:
        n = len(self.entries)
        if n == 0:
            return {"total_entries": 0, "emotional_distribution": {}, "avg_valence": 0.0}

        valences = [e.emotional_valence for e in self.entries]
        positive = sum(1 for v in valences if v > 0.1)
        negative = sum(1 for v in valences if v < -0.1)
        neutral = n - positive - negative

        return {
            "total_entries": n,
            "emotional_distribution": {
                "positive": positive,
                "negative": negative,
                "neutral": neutral,
            },
            "avg_valence": round(sum(valences) / n, 4),
            "avg_abs_valence": round(sum(abs(v) for v in valences) / n, 4),
            "storage_path": str(self.storage_path),
            "time_decay_lambda": self.time_decay_lambda,
            "emotional_boost": self.emotional_boost,
        }

    # ── persistence ──

    def _load_from_disk(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self.entries = [MemoryEntry(**e) for e in data.get("entries", [])]
            self._vectors = data.get("vectors", [])
            for entry in self.entries:
                self.embedder.update_vocab(entry.text)
        except Exception as exc:
            print(f"[haibo-memory] WARNING: failed to load storage: {exc}")
            self.entries = []
            self._vectors = []

    def _save_to_disk(self) -> None:
        data = {
            "entries": [asdict(e) for e in self.entries],
            "vectors": self._vectors,
            "stats": self.get_stats(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.storage_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ── helpers ──

    @staticmethod
    def _cos_sim(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        return dot / (na * nb) if na > 0 and nb > 0 else 0.0


# ──────────────────────────────────────────────────────────
# MCP Server
# ──────────────────────────────────────────────────────────

_store: HaiboMemoryStore | None = None


def _get_store() -> HaiboMemoryStore:
    global _store
    if _store is None:
        _store = HaiboMemoryStore(
            storage_path=os.environ.get("HAIBO_MEMORY_PATH", ""),
            time_decay_lambda=float(os.environ.get("HAIBO_TIME_DECAY", "0.01")),
            emotional_boost=float(os.environ.get("HAIBO_EMOTIONAL_BOOST", "0.3")),
        )
    return _store


server = Server("haibo-memory")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="store_memory",
            description="存储一条带有情感效价的记忆。会自动计算向量并持久化到磁盘。",
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "记忆内容文本"},
                    "emotional_valence": {
                        "type": "number",
                        "description": "情感效价，-1（负面）~ 1（正面），默认 0",
                        "default": 0.0,
                    },
                    "metadata": {
                        "type": "object",
                        "description": "附加元数据键值对（可选）",
                        "default": {},
                    },
                },
                "required": ["text"],
            },
        ),
        Tool(
            name="retrieve_memories",
            description=(
                "语义检索最相关的记忆。使用海波评分公式："
                "(query_similarity + goal_similarity) × time_decay × emotional_weight。"
                "支持意图目标加权检索。"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "查询文本"},
                    "intent_goals": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "当前意图目标列表（可选，用于加权检索）",
                        "default": [],
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数（1-50），默认 5",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 50,
                    },
                    "min_score": {
                        "type": "number",
                        "description": "最低相关性阈值，低于此值不返回",
                        "default": 0.0,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="list_recent_memories",
            description="列出最近存储的记忆（按时间倒序）。",
            inputSchema={
                "type": "object",
                "properties": {
                    "n": {
                        "type": "integer",
                        "description": "条数（1-100），默认 10",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
            },
        ),
        Tool(
            name="get_memory_stats",
            description="获取记忆库统计信息：总量、情感分布、配置参数等。",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="search_by_emotion",
            description="按情感效价范围检索记忆。",
            inputSchema={
                "type": "object",
                "properties": {
                    "min_valence": {
                        "type": "number",
                        "description": "最低情感效价（-1 ~ 1）",
                        "default": -1.0,
                    },
                    "max_valence": {
                        "type": "number",
                        "description": "最高情感效价（-1 ~ 1）",
                        "default": 1.0,
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，默认 10",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "required": [],
            },
        ),
        Tool(
            name="delete_oldest_memories",
            description="删除最旧的 N 条记忆（释放空间）。",
            inputSchema={
                "type": "object",
                "properties": {
                    "n": {
                        "type": "integer",
                        "description": "删除条数",
                        "default": 1,
                        "minimum": 1,
                    },
                },
                "required": ["n"],
            },
        ),
        Tool(
            name="update_memory_config",
            description="运行时更新记忆库参数。下一次持久化时生效。",
            inputSchema={
                "type": "object",
                "properties": {
                    "time_decay_lambda": {
                        "type": "number",
                        "description": "时间衰减因子（越大旧记忆衰减越快），默认 0.01",
                    },
                    "emotional_boost": {
                        "type": "number",
                        "description": "情感增强系数，默认 0.1",
                    },
                },
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    s = _get_store()

    if name == "store_memory":
        entry = s.store(
            text=arguments["text"],
            emotional_valence=arguments.get("emotional_valence", 0.0),
            metadata=arguments.get("metadata", {}),
        )
        return [TextContent(
            type="text",
            text=json.dumps({
                "status": "stored",
                "id": len(s.entries) - 1,
                "text_preview": entry.text[:120],
                "emotional_valence": entry.emotional_valence,
                "timestamp": entry.timestamp,
            }, ensure_ascii=False),
        )]

    elif name == "retrieve_memories":
        results = s.retrieve(
            query=arguments["query"],
            intent_goals=arguments.get("intent_goals", []),
            top_k=arguments.get("top_k", 5),
            min_score=arguments.get("min_score", 0.0),
        )
        return [TextContent(
            type="text",
            text=json.dumps({
                "query": arguments["query"],
                "count": len(results),
                "results": results,
            }, ensure_ascii=False),
        )]

    elif name == "list_recent_memories":
        entries = s.list_recent(n=arguments.get("n", 10))
        return [TextContent(
            type="text",
            text=json.dumps({
                "count": len(entries),
                "entries": entries,
            }, ensure_ascii=False),
        )]

    elif name == "get_memory_stats":
        stats = s.get_stats()
        return [TextContent(
            type="text",
            text=json.dumps(stats, ensure_ascii=False),
        )]

    elif name == "search_by_emotion":
        s_ = s
        min_v = arguments.get("min_valence", -1.0)
        max_v = arguments.get("max_valence", 1.0)
        top_k = arguments.get("top_k", 10)

        # Determine which buckets to scan
        candidate_buckets: list[str] = []
        if max_v > 0.1 or min_v > 0.1:
            candidate_buckets.append("pos")
        if min_v < -0.1 or max_v < -0.1:
            candidate_buckets.append("neg")
        if (min_v <= 0.1 and max_v >= -0.1) or not candidate_buckets:
            candidate_buckets.append("neu")

        with s_._lock:
            matches = [
                {
                    "text": s_.entries[i].text,
                    "timestamp": s_.entries[i].timestamp,
                    "emotional_valence": s_.entries[i].emotional_valence,
                    "metadata": s_.entries[i].metadata,
                }
                for bucket in candidate_buckets
                for i in s_._emotion_buckets.get(bucket, [])
                if min_v <= s_.entries[i].emotional_valence <= max_v
            ][:top_k]
        return [TextContent(
            type="text",
            text=json.dumps({
                "count": len(matches),
                "range": f"[{min_v}, {max_v}]",
                "entries": matches,
            }, ensure_ascii=False),
        )]

    elif name == "delete_oldest_memories":
        n = arguments["n"]
        deleted = s.delete_oldest(n)
        return [TextContent(
            type="text",
            text=json.dumps({
                "status": "deleted",
                "deleted_count": deleted,
                "remaining": len(s.entries),
            }),
        )]

    elif name == "update_memory_config":
        with s._lock:
            if "time_decay_lambda" in arguments:
                s.time_decay_lambda = arguments["time_decay_lambda"]
            if "emotional_boost" in arguments:
                s.emotional_boost = arguments["emotional_boost"]
            s._save_to_disk()
        return [TextContent(
            type="text",
            text=json.dumps({
                "status": "updated",
                "time_decay_lambda": s.time_decay_lambda,
                "emotional_boost": s.emotional_boost,
            }),
        )]

    raise ValueError(f"Unknown tool: {name}")


# ──────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────


def main() -> None:
    """Start the stdio MCP server."""
    import anyio

    from mcp.server.stdio import stdio_server

    async def _run() -> None:
        async with stdio_server() as streams:
            await server.run(
                streams[0],
                streams[1],
                server.create_initialization_options(),
            )

    anyio.run(_run)


if __name__ == "__main__":
    main()
