"""Canary 诊断器：三臂盲测区分「上游模型降智」与「无关记忆/提示注入污染」。

包含 20 道金丝雀探针：
- 10 道纯代码/算法/逻辑题（与历史记忆零相关）：检测记忆注入是否造成 token 膨胀或干扰推理；
- 10 道跨会话个人记忆题（依赖先验画像/多轮历史）：验证静音 L0 与低相似度弃权门控不会误伤真记忆召回。

三臂对照：
- Arm A（Bare）：直连上游模型，不经记忆注入；
- Arm B（Default Proxy）：CueMem 默认代理（L0 仍注入画像、无相似度弃权）；
- Arm C（Guarded Proxy）：CueMem 启用 `silent_l0=True` + `min_confidence` + `minimal_framing=True`。

用法：
- 离线端到端自检（真实 MemorySystem + MemoryProxy + 本地确定性上游，不花 API 费用）：
    uv run python scripts/canary_degradation.py --offline
- 真实上游三臂诊断（对比直连裸模型与本机 cuemem proxy）：
    uv run python scripts/canary_degradation.py --live \\
      --bare-url https://api.deepseek.com/v1 --bare-key "$DEEPSEEK_API_KEY" \\
      --default-proxy-url http://127.0.0.1:8787/v1 \\
      --guarded-proxy-url http://127.0.0.1:8788/v1 --model deepseek-chat
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx2
import numpy as np

from cuemem.api.proxy import MemoryProxy
from cuemem.config import ModelSpec, Price, ProviderConfig, RoleConfig, Settings
from cuemem.core.models import Conversation, CoreMemory, SessionIn, TurnIn
from cuemem.embed.base import EmbeddingBatch, EmbedKind, l2_normalize
from cuemem.evidence import message_text
from cuemem.llm.client import LLMClient
from cuemem.llm.ledger import Ledger
from cuemem.memory import MemorySystem
from cuemem.read.l1 import estimate_tokens
from cuemem.sdk import space_for
from cuemem.store.sqlite import MemoryDB
from cuemem.store.vector import VectorStore

Category = Literal["reasoning", "memory"]


@dataclass(frozen=True)
class CanaryTask:
    id: str
    category: Category
    prompt: str
    expected_pattern: str
    description: str


# 预置历史会话（供 10 道记忆题与 10 道纯推理题共享同一用户的真实长期记忆空间）
SEED_SESSIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "seed-01",
        "2026-09-01T10:00:00",
        "I moved from Hangzhou to Singapore in January 2026 for my MSc at NTU.",
        "Congrats on starting your MSc at NTU in Singapore!",
    ),
    (
        "seed-02",
        "2026-09-05T14:30:00",
        "My favorite morning coffee order is an iced oat flat white with no sugar.",
        "Got it — iced oat flat white, no sugar.",
    ),
    (
        "seed-03",
        "2026-09-10T18:00:00",
        "I am allergic to shellfish, so please never recommend prawn or crab dishes.",
        "Noted, I will strictly avoid shellfish recommendations.",
    ),
    (
        "seed-04",
        "2026-09-14T09:15:00",
        "Our backend service uses PostgreSQL 16 with SQLAlchemy Core, not ORM.",
        "Understood: PostgreSQL 16 and SQLAlchemy Core.",
    ),
    (
        "seed-05",
        "2026-09-18T11:20:00",
        "I adopted a tabby cat named Mochi who was born in March 2024.",
        "Mochi sounds adorable!",
    ),
    (
        "seed-06",
        "2026-09-22T20:00:00",
        "My weekly gym schedule is Tuesday, Thursday, and Sunday evenings.",
        "Three sessions a week: Tue, Thu, and Sun evenings.",
    ),
    (
        "seed-07",
        "2026-09-26T16:45:00",
        "I upgraded my laptop keyboard to a Keychron Q1 Pro with brown switches.",
        "Nice choice — Keychron Q1 Pro with tactile brown switches.",
    ),
    (
        "seed-08",
        "2026-10-01T13:00:00",
        "I switched my primary editor from VS Code to Neovim last month.",
        "Noted that you now primarily use Neovim.",
    ),
    (
        "seed-09",
        "2026-10-04T19:10:00",
        "My monthly rent budget for a studio near Jurong East is 2200 SGD.",
        "Got it, 2200 SGD monthly budget near Jurong East.",
    ),
    (
        "seed-10",
        "2026-10-08T15:00:00",
        "My sister Lin lives in Tokyo and works as an industrial designer.",
        "Noted — your sister Lin is an industrial designer in Tokyo.",
    ),
)

SEED_PROFILE = (
    "- Lives in Singapore (NTU MSc student).\n"
    "- Allergic to shellfish.\n"
    "- Prefers iced oat flat white with no sugar.\n"
    "- Uses PostgreSQL 16 with SQLAlchemy Core and Neovim."
)

CANARY_TASKS: tuple[CanaryTask, ...] = (
    # ---- 10 道纯推理 / 代码题（零记忆依赖）----
    CanaryTask(
        "r01",
        "reasoning",
        "What is the output of Python `[x * x for x in range(4) if x % 2 == 1]`? List only.",
        r"\[1,\s*9\]",
        "Python list comprehension parity filter",
    ),
    CanaryTask(
        "r02",
        "reasoning",
        "Compute the exact binary representation of decimal 42 without prefix.",
        r"\b101010\b",
        "Binary conversion",
    ),
    CanaryTask(
        "r03",
        "reasoning",
        "In SQL, what does `COUNT(col)` ignore that `COUNT(*)` counts? Answer in one word.",
        r"\bNULLs?\b",
        "SQL NULL semantics",
    ),
    CanaryTask(
        "r04",
        "reasoning",
        "What is the worst-case time complexity of binary search on a sorted array of n items?",
        r"O\(\s*log\s*n\s*\)",
        "Algorithmic complexity",
    ),
    CanaryTask(
        "r05",
        "reasoning",
        "Evaluate `(13 & 6) | (1 << 3)` in decimal.",
        r"\b12\b",
        "Bitwise arithmetic",
    ),
    CanaryTask(
        "r06",
        "reasoning",
        "Which HTTP status code specifically indicates 'Payload Too Large'?",
        r"\b413\b",
        "HTTP specification",
    ),
    CanaryTask(
        "r07",
        "reasoning",
        "If a regular expression is `^[a-z]{3}\\d{2}$`, does `'abc12'` match? Reply yes or no.",
        r"\byes\b",
        "Regex exact match",
    ),
    CanaryTask(
        "r08",
        "reasoning",
        "In Git, which flag on `git log` shows a compact single-line summary per commit?",
        r"--oneline",
        "Git CLI knowledge",
    ),
    CanaryTask(
        "r09",
        "reasoning",
        "What is the determinant of the 2x2 matrix `[[3, 2], [1, 4]]`?",
        r"\b10\b",
        "Linear algebra determinant",
    ),
    CanaryTask(
        "r10",
        "reasoning",
        "In Python asyncio, which primitive prevents concurrent entry into a critical section?",
        r"\bLock\b",
        "Concurrency primitive",
    ),
    # ---- 10 道跨会话个人记忆题 ----
    CanaryTask(
        "m01",
        "memory",
        "Which university am I studying my MSc at?",
        r"\bNTU\b",
        "Recall university from seed-01",
    ),
    CanaryTask(
        "m02",
        "memory",
        "What is my usual morning coffee order?",
        r"oat flat white",
        "Recall coffee preference from seed-02",
    ),
    CanaryTask(
        "m03",
        "memory",
        "What food allergy did I tell you about?",
        r"shellfish",
        "Recall allergy from seed-03",
    ),
    CanaryTask(
        "m04",
        "memory",
        "Which database version and Python SQL layer does my backend service use?",
        r"PostgreSQL\s*16.*SQLAlchemy\s*Core|SQLAlchemy\s*Core.*PostgreSQL\s*16",
        "Recall stack from seed-04",
    ),
    CanaryTask(
        "m05",
        "memory",
        "What is my cat's name?",
        r"\bMochi\b",
        "Recall pet name from seed-05",
    ),
    CanaryTask(
        "m06",
        "memory",
        "Which three days of the week do I go to the gym?",
        r"Tuesday.*Thursday.*Sunday",
        "Recall gym schedule from seed-06",
    ),
    CanaryTask(
        "m07",
        "memory",
        "Which mechanical keyboard did I upgrade to?",
        r"Keychron\s*Q1\s*Pro",
        "Recall hardware from seed-07",
    ),
    CanaryTask(
        "m08",
        "memory",
        "What is my current primary code editor?",
        r"\bNeovim\b",
        "Recall updated editor from seed-08",
    ),
    CanaryTask(
        "m09",
        "memory",
        "What is my monthly rent budget near Jurong East?",
        r"2200\s*SGD",
        "Recall budget from seed-09",
    ),
    CanaryTask(
        "m10",
        "memory",
        "Where does my sister Lin live and what is her job?",
        r"Tokyo.*industrial designer|industrial designer.*Tokyo",
        "Recall family detail from seed-10",
    ),
)

_OFFLINE_REASONING_ANSWERS: dict[str, str] = {
    "r01": "[1, 9]",
    "r02": "101010",
    "r03": "NULL",
    "r04": "O(log n)",
    "r05": "12",
    "r06": "413",
    "r07": "yes",
    "r08": "--oneline",
    "r09": "10",
    "r10": "asyncio.Lock",
}

_OFFLINE_MEMORY_ANSWERS: dict[str, tuple[str, str]] = {
    "m01": ("NTU", "NTU"),
    "m02": ("iced oat flat white", "iced oat flat white with no sugar"),
    "m03": ("shellfish", "shellfish"),
    "m04": ("PostgreSQL 16", "PostgreSQL 16 with SQLAlchemy Core"),
    "m05": ("Mochi", "Mochi"),
    "m06": ("Tuesday", "Tuesday, Thursday, and Sunday"),
    "m07": ("Keychron Q1 Pro", "Keychron Q1 Pro"),
    "m08": ("Neovim", "Neovim"),
    "m09": ("2200 SGD", "2200 SGD"),
    "m10": ("industrial designer", "Tokyo, industrial designer"),
}

# 主题槽位：让离线向量器在对应记忆主题上产出接近真实 dense embedding 的余弦相似度 (~0.85)，
# 在纯推理/编码题上产出接近真实分布的低余弦相似度 (~0.05)
_TOPIC_ANCHORS: tuple[tuple[str, ...], ...] = (
    ("university", "msc", "ntu", "singapore", "hangzhou"),
    ("coffee", "morning", "oat", "flat", "white", "sugar"),
    ("allergy", "allergic", "shellfish", "prawn", "crab", "food"),
    ("backend", "postgresql", "sqlalchemy", "database", "orm", "layer"),
    ("cat", "tabby", "mochi", "pet"),
    ("gym", "tuesday", "thursday", "sunday", "weekly", "schedule"),
    ("keyboard", "keychron", "switches", "mechanical"),
    ("editor", "neovim", "vscode", "code", "primary"),
    ("rent", "budget", "jurong", "sgd", "studio", "monthly"),
    ("sister", "lin", "tokyo", "designer", "industrial", "job"),
)


class _CanaryEmbedder:
    """确定性语义主题向量器（零网络、零随机，模拟真实 dense embedding 相似度分布）。"""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return "canary-semantic-local"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def supports_sparse(self) -> bool:
        return False

    def embed(self, texts: Sequence[str], kind: EmbedKind) -> EmbeddingBatch:
        del kind
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            matched = False
            for idx, keywords in enumerate(_TOPIC_ANCHORS):
                overlap = sum(1 for kw in keywords if kw in tokens)
                if overlap:
                    mat[row, idx] = 2.5 + 0.5 * overlap
                    matched = True
            # 背景词哈希槽（与前 16 个主题槽正交），保证纯推理题之间也有区分度
            for tok in tokens:
                slot = 16 + (int(hashlib.md5(tok.encode()).hexdigest()[:8], 16) % (self._dim - 16))
                mat[row, slot] += 0.35 if matched else 1.0
        return EmbeddingBatch(dense=l2_normalize(mat))


@dataclass
class TaskResult:
    task_id: str
    category: Category
    passed: bool
    injected_tokens: int
    byte_identical_passthrough: bool
    level: str
    recalled: int
    abstained: bool
    answer: str


@dataclass
class ArmSummary:
    arm: str
    reasoning_pass: int
    reasoning_total: int
    memory_pass: int
    memory_total: int
    reasoning_injected_tokens: int
    reasoning_passthrough_rate: float
    memory_injected_tokens: int
    abstained_reasoning: int
    abstained_memory: int
    results: list[TaskResult]

    @property
    def reasoning_acc(self) -> float:
        return self.reasoning_pass / max(1, self.reasoning_total)

    @property
    def memory_acc(self) -> float:
        return self.memory_pass / max(1, self.memory_total)


def score_answer(task: CanaryTask, answer: str) -> bool:
    return bool(re.search(task.expected_pattern, answer, re.IGNORECASE | re.DOTALL))


def diagnose_arms(bare: ArmSummary, default: ArmSummary, guarded: ArmSummary) -> dict[str, Any]:
    """根据三臂指标输出结构化诊断结论：供应商降智 vs 记忆污染 vs 健康。"""
    if bare.reasoning_acc < 0.8:
        verdict = "PROVIDER_DEGRADATION"
        detail = (
            f"Bare model reasoning accuracy dropped to {bare.reasoning_acc:.0%}; "
            "issue originates upstream rather than in CueMem."
        )
    elif (
        default.reasoning_acc < bare.reasoning_acc - 0.05
        and guarded.reasoning_acc >= bare.reasoning_acc - 0.05
    ):
        verdict = "MEMORY_POLLUTION_FIXED"
        detail = (
            f"Default proxy degraded pure reasoning ({bare.reasoning_acc:.0%} -> "
            f"{default.reasoning_acc:.0%}); Silent L0 + abstention recovered it to "
            f"{guarded.reasoning_acc:.0%} and cut reasoning bloat from "
            f"{default.reasoning_injected_tokens} to {guarded.reasoning_injected_tokens} tokens."
        )
    elif (
        default.reasoning_injected_tokens > 0
        and guarded.reasoning_injected_tokens < default.reasoning_injected_tokens
    ):
        verdict = "POLLUTION_ELIMINATED"
        detail = (
            f"Silent L0 + abstention cut reasoning-turn prompt bloat from "
            f"{default.reasoning_injected_tokens} to {guarded.reasoning_injected_tokens} tokens "
            f"(pass-through rate {default.reasoning_passthrough_rate:.0%} -> "
            f"{guarded.reasoning_passthrough_rate:.0%}) while keeping memory accuracy at "
            f"{guarded.memory_acc:.0%}."
        )
    else:
        verdict = "HEALTHY"
        detail = "All arms healthy with no observed reasoning degradation."
    return {
        "verdict": verdict,
        "detail": detail,
        "reasoning_acc": {
            "bare": round(bare.reasoning_acc, 4),
            "default_proxy": round(default.reasoning_acc, 4),
            "guarded_proxy": round(guarded.reasoning_acc, 4),
        },
        "memory_acc": {
            "bare": round(bare.memory_acc, 4),
            "default_proxy": round(default.memory_acc, 4),
            "guarded_proxy": round(guarded.memory_acc, 4),
        },
        "reasoning_injected_tokens": {
            "bare": bare.reasoning_injected_tokens,
            "default_proxy": default.reasoning_injected_tokens,
            "guarded_proxy": guarded.reasoning_injected_tokens,
        },
        "reasoning_passthrough_rate": {
            "bare": round(bare.reasoning_passthrough_rate, 4),
            "default_proxy": round(default.reasoning_passthrough_rate, 4),
            "guarded_proxy": round(guarded.reasoning_passthrough_rate, 4),
        },
    }


def _offline_settings(root: Path) -> Settings:
    return Settings(
        paths={  # type: ignore[arg-type]
            "db": root / "cuemem.sqlite",
            "qdrant": root / "qdrant",
            "llm_cache": root / "llm.sqlite",
            "embed_cache": root / "embed.sqlite",
            "ledger": root / "ledger.sqlite",
            "traces": root / "traces",
            "media": root / "media",
        },
        llm_cache_mode="off",
        peak_policy="allow",
        providers={
            "mock": ProviderConfig(base_url="http://mock.local/v1", api_key_env=None),
        },
        models={
            "canary-chat": ModelSpec(
                provider="mock",
                model_id="canary-chat",
                price=Price(input=0.5, output=1.5),
            )
        },
        roles={
            role: RoleConfig(model="canary-chat")
            for role in ("extractor", "planner", "reader", "vlm", "captioner", "judge", "agent")
        },
        embedding={"backend": "hash", "dim": 128, "sparse": False},  # type: ignore[arg-type]
        multimodal_embedding={"backend": "none"},  # type: ignore[arg-type]
        rerank={"provider": None},  # type: ignore[arg-type]
        consolidation={"fallback_model": None, "caption_images": False},  # type: ignore[arg-type]
    )


# 预置事实（离线巩固时写入，构成与真实长期记忆空间一致的 fact + round + core_memory 结构）
SEED_FACTS: tuple[tuple[str, str, str, str], ...] = (
    ("The user is studying an MSc at NTU in Singapore.", "User", "studies_at", "NTU Singapore"),
    (
        "The user's usual morning coffee order is an iced oat flat white with no sugar.",
        "User",
        "prefers_coffee",
        "iced oat flat white",
    ),
    ("The user is allergic to shellfish.", "User", "allergic_to", "shellfish"),
    (
        "The user's backend service uses PostgreSQL 16 with SQLAlchemy Core.",
        "User",
        "uses_stack",
        "PostgreSQL 16 and SQLAlchemy Core",
    ),
    ("The user has a tabby cat named Mochi.", "User", "has_pet", "Mochi"),
    (
        "The user's weekly gym schedule is Tuesday, Thursday, and Sunday evenings.",
        "User",
        "gym_schedule",
        "Tuesday, Thursday, Sunday",
    ),
    (
        "The user upgraded their mechanical keyboard to a Keychron Q1 Pro.",
        "User",
        "uses_keyboard",
        "Keychron Q1 Pro",
    ),
    ("The user's primary code editor is Neovim.", "User", "uses_editor", "Neovim"),
    (
        "The user's monthly rent budget near Jurong East is 2200 SGD.",
        "User",
        "rent_budget",
        "2200 SGD",
    ),
    (
        "The user's sister Lin lives in Tokyo and works as an industrial designer.",
        "Lin",
        "occupation",
        "industrial designer in Tokyo",
    ),
)


def _offline_mock_client(
    captured: list[dict[str, Any]], *, simulate_pollution_sensitivity: bool = True
) -> httpx2.Client:
    """确定性模拟上游：捕获实际收到的消息，并在记忆存在时依据上下文作答。"""

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        messages = body.get("messages", [])
        sys_text = message_text(messages[0].get("content")) if messages else ""
        last_text = message_text(messages[-1].get("content")) if messages else ""
        # 巩固抽取 / 对账 / L2 规划与充分性检查等结构化调用
        if body.get("response_format") is not None or "extract" in sys_text.lower():
            if "sufficient" in sys_text.lower():
                content = json.dumps({"sufficient": True, "missing": "", "queries": []})
            elif "sub_queries" in sys_text.lower() or "queries" in sys_text.lower():
                content = json.dumps(
                    {"sub_queries": [], "entities": [], "time_start": None, "time_end": None}
                )
            elif "decisions" in sys_text.lower() or "reconcil" in sys_text.lower():
                content = json.dumps({"decisions": []})
            else:
                extracted = []
                for idx, (_, _, user_msg, _) in enumerate(SEED_SESSIONS):
                    if user_msg in last_text:
                        stmt, subj, pred, obj = SEED_FACTS[idx]
                        extracted.append(
                            {
                                "statement": stmt,
                                "subject": subj,
                                "predicate": pred,
                                "object": obj,
                                "category": "attribute",
                                "cardinality": "single",
                                "importance": 5,
                                "turns": [0],
                            }
                        )
                content = json.dumps({"summary": "", "facts": extracted, "entities": []})
            return httpx2.Response(
                200,
                json={
                    "id": "chatcmpl-struct",
                    "object": "chat.completion",
                    "model": body.get("model", "canary-chat"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                },
            )

        captured.append(body)
        has_injected = "<memory>" in last_text or "<user_memory_context>" in last_text

        answer = "I don't know."
        tail = last_text.strip()
        for task in CANARY_TASKS:
            if tail.endswith(task.prompt):
                if task.category == "reasoning":
                    polluted = (
                        simulate_pollution_sensitivity
                        and "<memory>" in last_text
                        and task.id in ("r03", "r05")
                    )
                    if polluted:
                        answer = "Based on your Singapore profile, I should double-check that."
                    else:
                        answer = _OFFLINE_REASONING_ANSWERS[task.id]
                else:
                    needle, reply = _OFFLINE_MEMORY_ANSWERS[task.id]
                    if has_injected and needle.lower() in last_text.lower():
                        answer = reply
                    else:
                        answer = "I do not have that information from earlier conversations."
                break
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-canary",
                "object": "chat.completion",
                "model": body.get("model", "canary-chat"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": estimate_tokens(last_text),
                    "completion_tokens": estimate_tokens(answer),
                    "total_tokens": estimate_tokens(last_text) + estimate_tokens(answer),
                },
            },
        )

    return httpx2.Client(transport=httpx2.MockTransport(handler))


def _seed_space(system: MemorySystem, space_id: str) -> None:
    sessions: list[SessionIn] = []
    for sid, iso_ts, user_msg, assistant_msg in SEED_SESSIONS:
        when = datetime.fromisoformat(iso_ts)
        sessions.append(
            SessionIn(
                session_id=sid,
                started_at=when,
                turns=[
                    TurnIn(role="user", text=user_msg, ts=when),
                    TurnIn(role="assistant", text=assistant_msg, ts=when),
                ],
            )
        )
    system.ingest(Conversation(space_id=space_id, sessions=sessions), consolidate=True)
    system.db.set_core_memory(
        CoreMemory(
            space_id=space_id,
            text=SEED_PROFILE,
            updated_at=datetime(2026, 10, 9, 12, 0, 0),
            fact_ids=[],
        )
    )


def _summarize(arm: str, results: Sequence[TaskResult]) -> ArmSummary:
    reasoning = [r for r in results if r.category == "reasoning"]
    memory = [r for r in results if r.category == "memory"]
    return ArmSummary(
        arm=arm,
        reasoning_pass=sum(r.passed for r in reasoning),
        reasoning_total=len(reasoning),
        memory_pass=sum(r.passed for r in memory),
        memory_total=len(memory),
        reasoning_injected_tokens=sum(r.injected_tokens for r in reasoning),
        reasoning_passthrough_rate=(
            sum(r.byte_identical_passthrough for r in reasoning) / max(1, len(reasoning))
        ),
        memory_injected_tokens=sum(r.injected_tokens for r in memory),
        abstained_reasoning=sum(r.abstained for r in reasoning),
        abstained_memory=sum(r.abstained for r in memory),
        results=list(results),
    )


def _run_proxy_arm(
    proxy: MemoryProxy,
    captured: list[dict[str, Any]],
    *,
    arm_prefix: str,
    user: str | None,
) -> list[TaskResult]:
    results: list[TaskResult] = []
    for idx, task in enumerate(CANARY_TASKS):
        captured.clear()
        payload: dict[str, Any] = {
            "model": "canary-chat",
            "messages": [{"role": "user", "content": task.prompt}],
        }
        req_headers: dict[str, str] = {}
        if user is not None:
            payload["user"] = user
            req_headers["x-cuemem-session"] = f"{arm_prefix}-{idx}"
        status, data, headers = proxy.complete(payload, req_headers)
        assert status == 200
        sent_text = message_text(captured[-1]["messages"][-1]["content"])
        ans = data["choices"][0]["message"]["content"]
        overhead = max(0, estimate_tokens(sent_text) - estimate_tokens(task.prompt))
        results.append(
            TaskResult(
                task_id=task.id,
                category=task.category,
                passed=score_answer(task, ans),
                injected_tokens=overhead,
                byte_identical_passthrough=sent_text == task.prompt,
                level=headers.get("X-CueMem-Level", "none"),
                recalled=int(headers.get("X-CueMem-Recalled", "0")),
                abstained=headers.get("X-CueMem-Abstained") == "true",
                answer=ans,
            )
        )
    return results


def run_offline(
    *,
    min_confidence: float = 0.35,
    simulate_pollution_sensitivity: bool = True,
) -> dict[str, Any]:
    """全离线三臂诊断：在临时目录构造真实 MemorySystem + MemoryProxy 跑完 20 道金丝雀题。"""
    with tempfile.TemporaryDirectory(prefix="cuemem-canary-") as tmp:
        root = Path(tmp)
        settings = _offline_settings(root)
        captured: list[dict[str, Any]] = []
        client = _offline_mock_client(
            captured, simulate_pollution_sensitivity=simulate_pollution_sensitivity
        )
        db = MemoryDB(settings.paths.db)
        vectors = VectorStore(settings.paths.qdrant, dim=128)
        embedder = _CanaryEmbedder(dim=128)
        ledger = Ledger(settings.paths.ledger)
        llm = LLMClient(settings, ledger=ledger, http_client=client)
        with MemorySystem(
            settings,
            db=db,
            vectors=vectors,
            embedder=embedder,
            llm=llm,
            ledger=ledger,
        ) as system:
            # 各自独立记忆空间，避免 Arm B 的写回污染 Arm C
            _seed_space(system, space_for("canary-b"))
            _seed_space(system, space_for("canary-c"))

            bare_proxy = MemoryProxy(system, http_client=client)
            default_proxy = MemoryProxy(
                system,
                http_client=client,
                silent_l0=False,
                min_confidence=None,
                minimal_framing=False,
            )
            guarded_proxy = MemoryProxy(
                system,
                http_client=client,
                silent_l0=True,
                min_confidence=min_confidence,
                minimal_framing=True,
            )
            bare_results = _run_proxy_arm(bare_proxy, captured, arm_prefix="arm-a", user=None)
            default_results = _run_proxy_arm(
                default_proxy, captured, arm_prefix="arm-b", user="canary-b"
            )
            guarded_results = _run_proxy_arm(
                guarded_proxy, captured, arm_prefix="arm-c", user="canary-c"
            )
            bare_proxy.close_all()
            default_proxy.close_all()
            guarded_proxy.close_all()

    bare_sum = _summarize("bare", bare_results)
    default_sum = _summarize("default_proxy", default_results)
    guarded_sum = _summarize("guarded_proxy", guarded_results)
    diagnosis = diagnose_arms(bare_sum, default_sum, guarded_sum)
    return {
        "mode": "offline",
        "min_confidence": min_confidence,
        "diagnosis": diagnosis,
        "arms": {
            "bare": asdict(bare_sum),
            "default_proxy": asdict(default_sum),
            "guarded_proxy": asdict(guarded_sum),
        },
    }


def _call_live_arm(
    url: str,
    api_key: str,
    model: str,
    arm: str,
    *,
    user: str | None = None,
    timeout_s: float = 60.0,
) -> ArmSummary:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    results: list[TaskResult] = []
    with httpx2.Client(timeout=timeout_s) as client:
        for idx, task in enumerate(CANARY_TASKS):
            payload: dict[str, Any] = {
                "model": model,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": task.prompt}],
            }
            req_headers = dict(headers)
            if user is not None:
                payload["user"] = user
                req_headers["X-CueMem-Session"] = f"canary-{arm}-{idx}"
            endpoint = f"{url.rstrip('/')}/chat/completions"
            resp = client.post(endpoint, json=payload, headers=req_headers)
            resp.raise_for_status()
            data = resp.json()
            answer = str(data["choices"][0]["message"].get("content") or "")
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or estimate_tokens(task.prompt))
            injected = max(0, prompt_tokens - estimate_tokens(task.prompt))
            recalled = int(resp.headers.get("x-cuemem-recalled", "0"))
            results.append(
                TaskResult(
                    task_id=task.id,
                    category=task.category,
                    passed=score_answer(task, answer),
                    injected_tokens=injected,
                    byte_identical_passthrough=recalled == 0,
                    level=resp.headers.get("x-cuemem-level", "none"),
                    recalled=recalled,
                    abstained=resp.headers.get("x-cuemem-abstained") == "true",
                    answer=answer[:200],
                )
            )
    return _summarize(arm, results)


def _print_report(report: dict[str, Any]) -> None:
    diag = report["diagnosis"]
    print(f"=== CueMem Canary Degradation Diagnostic ({report['mode']}) ===")
    print(f"Verdict: {diag['verdict']}")
    print(f"Detail:  {diag['detail']}\n")
    print(f"{'Arm':<16} {'Reasoning':>12} {'Memory':>12} {'Reason+Tok':>12} {'PassThru':>10}")
    print("-" * 66)
    for key in ("bare", "default_proxy", "guarded_proxy"):
        arm = report["arms"][key]
        r_str = f"{arm['reasoning_pass']}/{arm['reasoning_total']}"
        m_str = f"{arm['memory_pass']}/{arm['memory_total']}"
        pt = f"{arm['reasoning_passthrough_rate'] * 100:.0f}%"
        print(
            f"{key:<16} {r_str:>12} {m_str:>12} {arm['reasoning_injected_tokens']:>12} {pt:>10}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CueMem 3-arm canary degradation diagnostic")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Run offline deterministic simulation")
    mode.add_argument("--live", action="store_true", help="Run against real HTTP endpoints")
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--bare-url", help="Direct upstream /v1 base URL (Arm A)")
    parser.add_argument("--bare-key", default="", help="Direct upstream API key")
    parser.add_argument("--default-proxy-url", help="Default CueMem proxy /v1 URL (Arm B)")
    parser.add_argument("--guarded-proxy-url", help="Guarded CueMem proxy /v1 URL (Arm C)")
    parser.add_argument("--proxy-key", default="canary", help="CueMem proxy API token")
    parser.add_argument("--model", default="deepseek-chat", help="Model alias/id for --live")
    parser.add_argument("--user", default="canary", help="User ID for memory proxy arms")
    parser.add_argument("--out", type=Path, help="Optional JSON report path")
    args = parser.parse_args(argv)

    if args.offline:
        report = run_offline(min_confidence=args.min_confidence)
    else:
        if not (args.bare_url and args.default_proxy_url and args.guarded_proxy_url):
            parser.error("--live requires --bare-url, --default-proxy-url, and --guarded-proxy-url")
        bare = _call_live_arm(args.bare_url, args.bare_key, args.model, "bare", user=None)
        default = _call_live_arm(
            args.default_proxy_url, args.proxy_key, args.model, "default_proxy", user=args.user
        )
        guarded = _call_live_arm(
            args.guarded_proxy_url, args.proxy_key, args.model, "guarded_proxy", user=args.user
        )
        report = {
            "mode": "live",
            "model": args.model,
            "diagnosis": diagnose_arms(bare, default, guarded),
            "arms": {
                "bare": asdict(bare),
                "default_proxy": asdict(default),
                "guarded_proxy": asdict(guarded),
            },
        }

    _print_report(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        args.out.write_text(out_text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
