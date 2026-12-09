"""在线轻量上下文 Bandit 门控校准器（OnlineGateCalibrator）。

解决离线静态门控（controller_model.json）在跨域（例如从第一人称对话切到第三人称对话）
或更换底座模型时的分布偏移问题：

- 利用 B6a / Agent 运行时的**零人工标注隐式反馈**（例如控制器选了 L0，但 LLM 随后主动调用
  `memory_search` 工具兜底——这是免费的门控漏判负样本）实时微调门控偏置与 54 维探针权重残差；
- 带对角精度矩阵（Ridge / Diagonal Laplace 近似）与悲观 UCB 探索项：在未见过的 OOD 特征区域
  偏向谨慎召回（下调 P(none)），避免静默漏检，同时用 L2 正则锚定离线先验防止灾难性遗忘。
- 纯 NumPy 实现、无额外依赖、线程安全，支持 JSON 持久化。
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cuemem.envfile import atomic_write_text


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class BanditConfig:
    """在线校准超参数。"""

    lr: float = 0.25  # 基础学习率（对角精度自适应缩放）
    l2_reg: float = 1.0  # 先验精度（越大越保守，防小样本过拟合）
    ucb_alpha: float = 0.35  # OOD 不确定性悲观系数（越大在未知域越倾向召回而非静默 L0）
    max_delta_b: float = 4.0  # 偏置漂移上限，防止单边极端锁死
    max_delta_w_norm: float = 4.0  # 权重残差 L2 范数上限
    target_fallback_rate: float = 0.08  # 目标 L0 漏判兜底率，用于可选自适应 λ 缩放


class OnlineGateCalibrator:
    """围绕离线逻辑回归门控的在线轻量上下文 Bandit 校准器。"""

    def __init__(self, n_features: int, config: BanditConfig | None = None) -> None:
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        self.n_features = n_features
        self.config = config or BanditConfig()
        self.delta_w = np.zeros(n_features, dtype=float)
        self.delta_b = 0.0
        # 对角精度矩阵（逆方差）：初始为 l2_reg，每次观测后加上 Fisher 信息 weight * p*(1-p) * z^2
        self.diag_prec = np.full(n_features, self.config.l2_reg, dtype=float)
        self.bias_prec = float(self.config.l2_reg)
        self.updates = 0
        self.l0_total = 0
        self.l0_fallbacks = 0
        self._lock = threading.Lock()

    def calibrate_logit(self, z: np.ndarray, base_logit: float) -> tuple[float, float]:
        """返回（校准后的 P(none | z)，不确定性标准差 sigma）。

        `base_logit` 是离线门控输出的原始对数几率（正值表示更可能与记忆无关）。
        悲观 UCB 项 `-ucb_alpha * sigma` 会在高不确定性的 OOD 特征区域压低 P(none)，
        让系统倾向于先查记忆而不是直接 L0 漏检；随着样本累积，sigma 收敛到 0。
        """
        with self._lock:
            z_vec = np.asarray(z, dtype=float)
            # 有效步长与增量对角方差：相对于初始先验，只对高杠杆/少见方向保留不确定度
            inv_var = 1.0 / np.maximum(self.diag_prec, 1e-6)
            # 归一化维度以保持不同特征数下尺度稳定
            var = float(np.dot(z_vec * z_vec, inv_var)) / max(1.0, float(self.n_features))
            sigma = math.sqrt(max(0.0, var))
            adj = float(np.dot(z_vec, self.delta_w)) + self.delta_b
            # 未收到任何在线反馈时保持与离线门控零偏差，避免冷启动扰动静态基线
            ucb_pen = self.config.ucb_alpha * sigma if self.updates > 0 else 0.0
            logit = base_logit + adj - ucb_pen
            return _sigmoid(logit), sigma

    def update(
        self,
        z: np.ndarray,
        base_logit: float,
        *,
        needed_memory: bool,
        weight: float = 1.0,
        from_l0: bool = False,
        fallback_triggered: bool = False,
    ) -> float:
        """用一条隐式或显式反馈在线更新门控校准参数，返回更新后的 P(none | z)。

        - `needed_memory=True` → `y_none = 0.0`（需要记忆，如 L0 后触发 memory_search）；
        - `needed_memory=False` → `y_none = 1.0`（无需记忆，如 L0 无兜底直接回答成功）。
        """
        if weight <= 0.0:
            return self.calibrate_logit(z, base_logit)[0]
        target_none = 0.0 if needed_memory else 1.0
        z_vec = np.asarray(z, dtype=float)
        with self._lock:
            pred = _sigmoid(base_logit + float(np.dot(z_vec, self.delta_w)) + self.delta_b)
            err = target_none - pred  # >0 提高 P(none)；<0 降低 P(none)（加强召回）
            # 对角二阶 Fisher 曲率（Laplace 在线更新）
            fisher = max(0.05, pred * (1.0 - pred))
            self.diag_prec += weight * fisher * (z_vec * z_vec)
            self.bias_prec += weight * fisher
            # 正则化牛顿步：拉回先验 0，防止噪声漂移
            grad_w = weight * err * z_vec - 0.05 * self.config.l2_reg * self.delta_w
            self.delta_w += (self.config.lr * grad_w) / np.sqrt(self.diag_prec)
            norm = float(np.linalg.norm(self.delta_w))
            if norm > self.config.max_delta_w_norm:
                self.delta_w *= self.config.max_delta_w_norm / norm
            step_b = self.config.lr * (weight * err - 0.05 * self.config.l2_reg * self.delta_b)
            self.delta_b = max(
                -self.config.max_delta_b,
                min(self.config.max_delta_b, self.delta_b + step_b / math.sqrt(self.bias_prec)),
            )
            self.updates += 1
            if from_l0:
                self.l0_total += 1
                if fallback_triggered:
                    self.l0_fallbacks += 1
            return _sigmoid(base_logit + float(np.dot(z_vec, self.delta_w)) + self.delta_b)

    def suggested_lambda(self, base_lam: float) -> float:
        """根据观测到的 L0 兜底漏判率动态微调成本权衡系数 λ。

        当 L0 漏判兜底率高于目标值时适度下调 λ（鼓励更积极召回）；低于目标值时保持基线 λ。
        """
        with self._lock:
            if self.l0_total < 5:
                return base_lam
            rate = self.l0_fallbacks / self.l0_total
            excess = max(0.0, rate - self.config.target_fallback_rate)
            scale = max(0.35, 1.0 - 2.0 * excess)
            return round(base_lam * scale, 6)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            rate = self.l0_fallbacks / self.l0_total if self.l0_total > 0 else 0.0
            return {
                "updates": self.updates,
                "l0_total": self.l0_total,
                "l0_fallbacks": self.l0_fallbacks,
                "fallback_rate": round(rate, 4),
                "delta_b": round(self.delta_b, 4),
                "delta_w_norm": round(float(np.linalg.norm(self.delta_w)), 4),
            }

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "n_features": self.n_features,
                "delta_w": [round(float(v), 6) for v in self.delta_w],
                "delta_b": round(float(self.delta_b), 6),
                "diag_prec": [round(float(v), 6) for v in self.diag_prec],
                "bias_prec": round(float(self.bias_prec), 6),
                "updates": self.updates,
                "l0_total": self.l0_total,
                "l0_fallbacks": self.l0_fallbacks,
            }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any], config: BanditConfig | None = None
    ) -> OnlineGateCalibrator:
        cal = cls(int(raw["n_features"]), config=config)
        cal.delta_w = np.asarray(raw["delta_w"], dtype=float)
        cal.delta_b = float(raw["delta_b"])
        cal.diag_prec = np.asarray(raw["diag_prec"], dtype=float)
        cal.bias_prec = float(raw["bias_prec"])
        cal.updates = int(raw.get("updates", 0))
        cal.l0_total = int(raw.get("l0_total", 0))
        cal.l0_fallbacks = int(raw.get("l0_fallbacks", 0))
        return cal

    @classmethod
    def load(cls, path: Path, config: BanditConfig | None = None) -> OnlineGateCalibrator:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), config=config)
