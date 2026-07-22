"""Test Haibo Memory — pytest suite for the MCP server."""

import json
import sys
import subprocess
import threading
import time
from pathlib import Path

import pytest


@pytest.fixture
def memory_server():
    """Start haibo_memory_server as a subprocess, return a send() helper."""
    server_path = (
        Path(__file__).resolve().parent / "haibo_memory_server.py"
    )
    proc = subprocess.Popen(
        [sys.executable, str(server_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8",
    )
    resp_lines: list[str] = []

    def reader():
        for line in proc.stdout:
            resp_lines.append(line.strip())

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    def send(method: str, params: dict, id_: int) -> None:
        proc.stdin.write(
            json.dumps(
                {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}
            )
            + "\n"
        )
        proc.stdin.flush()
        time.sleep(0.2)

    # Initialize MCP handshake
    send("initialize", {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "1"},
    }, 1)
    time.sleep(0.3)

    yield send, resp_lines

    proc.terminate()
    proc.wait(timeout=3)


def _get_results(resp_lines: list[str]) -> list[dict]:
    """Parse JSON responses, filtering out init/notification noise."""
    results = []
    for line in resp_lines:
        d = json.loads(line)
        if d.get("method") == "notifications/initialized":
            continue
        if d.get("id") == 1:  # skip initialize
            continue
        result = d.get("result", {})
        if isinstance(result, dict) and "content" in result:
            for c in result["content"]:
                results.append(json.loads(c["text"]))
        elif isinstance(result, dict):
            results.append(result)
    return results


class TestHaiboMemory:
    """Core CRUD and semantics tests."""

    def test_store_and_retrieve(self, memory_server):
        send, resp_lines = memory_server

        send("tools/call", {
            "name": "store_memory",
            "arguments": {
                "text": "H16实验：恐惧方向的弹性地图表现很好",
                "emotional_valence": 0.5,
                "metadata": {"type": "experiment", "direction": "fear"},
            },
        }, 10)
        time.sleep(0.3)

        send("tools/call", {
            "name": "retrieve_memories",
            "arguments": {"query": "弹性地图实验", "top_k": 3},
        }, 20)
        time.sleep(0.3)

        results = _get_results(resp_lines)
        retrieval = [r for r in results if "results" in r]
        assert len(retrieval) >= 1
        assert any("H16" in r["text"] for r in retrieval[0]["results"])

    def test_emotional_retrieval(self, memory_server):
        send, resp_lines = memory_server

        memories = [
            ("正向发现——意图云稳定了", 0.9, {"type": "discovery"}),
            ("查了半天bug，烦死了", -0.6, {"type": "debug"}),
            ("中性笔记：今天读了论文", 0.0, {"type": "reading"}),
        ]
        for i, (text, valence, meta) in enumerate(memories):
            send("tools/call", {
                "name": "store_memory",
                "arguments": {
                    "text": text, "emotional_valence": valence, "metadata": meta,
                },
            }, 30 + i)
            time.sleep(0.2)

        time.sleep(0.3)

        # Search for negative
        send("tools/call", {
            "name": "search_by_emotion",
            "arguments": {"max_valence": -0.2},
        }, 40)
        time.sleep(0.3)

        results = _get_results(resp_lines)
        neg_results = [r for r in results if "entries" in r]
        assert len(neg_results) >= 1
        negative_entries = neg_results[0].get("entries", [])
        assert all(e["emotional_valence"] <= -0.2 for e in negative_entries)

    def test_get_stats(self, memory_server):
        send, resp_lines = memory_server

        send("tools/call", {
            "name": "store_memory",
            "arguments": {"text": "测试条目", "emotional_valence": 0.3},
        }, 50)
        time.sleep(0.3)

        send("tools/call", {"name": "get_memory_stats", "arguments": {}}, 51)
        time.sleep(0.3)

        results = _get_results(resp_lines)
        stats = [r for r in results if "total_entries" in r]
        assert len(stats) >= 1
        assert stats[0]["total_entries"] >= 1
        assert "emotional_distribution" in stats[0]

    def test_intent_goals_weighting(self, memory_server):
        send, resp_lines = memory_server

        send("tools/call", {
            "name": "store_memory",
            "arguments": {
                "text": "LLM的嘴巴比喻今天验证了——token生成不是思维",
                "emotional_valence": 0.7,
                "metadata": {"type": "theory", "tag": "LLM-as-mouth"},
            },
        }, 60)
        time.sleep(0.3)

        send("tools/call", {
            "name": "retrieve_memories",
            "arguments": {
                "query": "LLM",
                "intent_goals": ["theory", "验证"],
                "top_k": 3,
            },
        }, 61)
        time.sleep(0.3)

        results = _get_results(resp_lines)
        retrieval = [r for r in results if "results" in r]
        assert len(retrieval) >= 1
        texts = [r["text"] for r in retrieval[0]["results"]]
        assert any("LLM" in t for t in texts)

    def test_config_persist(self, memory_server):
        send, resp_lines = memory_server

        # Ensure there's at least one entry so save is meaningful
        send("tools/call", {
            "name": "store_memory",
            "arguments": {"text": "加一条验证持久化"},
        }, 70)
        time.sleep(0.3)

        send("tools/call", {
            "name": "update_memory_config",
            "arguments": {"emotional_boost": 0.5},
        }, 71)
        time.sleep(0.3)

        results = _get_results(resp_lines)
        updates = [r for r in results if r.get("status") == "updated"]
        assert len(updates) >= 1
        assert updates[0]["emotional_boost"] == 0.5

    def test_delete_oldest(self, memory_server):
        send, resp_lines = memory_server

        send("tools/call", {
            "name": "delete_oldest_memories",
            "arguments": {"n": 1},
        }, 80)
        time.sleep(0.3)

        results = _get_results(resp_lines)
        deletions = [r for r in results if r.get("status") == "deleted"]
        assert len(deletions) >= 1
