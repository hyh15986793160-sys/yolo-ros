# -*- coding: utf-8 -*-
"""手势稳定器：滑窗投票 + 切换冷却 + 急停保持 + 空闲超时。"""
from __future__ import annotations

import statistics
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional

from detector import GESTURE_COMMAND

IDLE = "idle"

# 互斥的方向指令：left 与 right 不允许直接互相切换
OPPOSITE_CMD = {"left": "right", "right": "left"}


@dataclass
class StableState:
    gesture: Optional[str]
    command: str
    confidence: float
    stable_ms: int
    candidate: Optional[str]
    votes: int
    history: list[Optional[str]]


def raw_state(gesture: Optional[str], confidence: float) -> StableState:
    """不经稳定器：模型每帧判什么就输出什么。

    用于①对比"抖动是模型给的还是稳定器给的"；②演示/录数据时想看原始逐帧结果。
    代价是换手势瞬间新旧指令会闪，且单帧误检会直接变成指令。
    """
    cmd = GESTURE_COMMAND.get(gesture or "", IDLE)
    if cmd == IDLE:
        return StableState(None, IDLE, 0.0, 0, None, 0, [gesture])
    return StableState(gesture, cmd, confidence, 0, gesture, 1, [gesture])


class GestureStabilizer:
    def __init__(
        self,
        window_frames: int = 5,
        window_ms: int = 300,
        min_agree: int = 3,
        switch_cooldown_ms: int = 300,
        idle_timeout_ms: int = 500,
        stop_hold_ms: int = 300,
        min_margin: int = 2,
        guard_lr: bool = True,
        lr_hold_ms: int = 600,
        adaptive: bool = True,
        max_window_ms: int = 1200,
    ):
        self.window_frames = window_frames
        self.window_ms = window_ms
        self.min_agree = min_agree
        self.switch_cooldown_ms = switch_cooldown_ms
        self.idle_timeout_ms = idle_timeout_ms
        self.stop_hold_ms = stop_hold_ms
        self.min_margin = min_margin
        self.guard_lr = guard_lr
        self.lr_hold_ms = lr_hold_ms

        # ---- 低帧率自适应 ----
        # CPU 上跑 6~8 fps 时帧间隔 140~170 ms，固定 300 ms 窗口只装得下 2 帧，
        # 永远凑不到 min_agree 票，指令一次都出不来。这里按实测帧间隔把窗口
        # 放大到"至少覆盖 min_agree+1 帧"，票数需求随窗口实际容量收缩。
        self.adaptive = adaptive
        self.max_window_ms = max_window_ms
        self._base_window_ms = window_ms
        self._base_idle_ms = idle_timeout_ms
        self._dts: deque[int] = deque(maxlen=9)
        self._last_stamp: Optional[int] = None
        self.frame_dt: Optional[float] = None   # 实测帧间隔中位数（ms）
        self.capacity = window_frames           # 窗口内实际能容纳的帧数
        self.eff_agree = min_agree
        self.eff_margin = min_margin

        self.history: deque[tuple[int, Optional[str]]] = deque(maxlen=window_frames)
        self.gesture: Optional[str] = None
        self.command = IDLE
        self.confidence = 0.0
        self.stable_since = 0
        self.last_switch = -10**12
        self.last_valid = -10**12
        self.stop_until = -10**12
        self._opp_candidate: Optional[str] = None
        self._opp_since = 0

    def reset(self, now_ms: int) -> None:
        self.history.clear()
        self.gesture = None
        self.command = IDLE
        self.confidence = 0.0
        self.stable_since = now_ms
        self.last_switch = -10**12
        self.last_valid = -10**12
        self.stop_until = -10**12
        self._opp_candidate = None
        self._opp_since = 0
        self._dts.clear()
        self._last_stamp = None
        self.frame_dt = None
        self.window_ms = self._base_window_ms
        self.idle_timeout_ms = self._base_idle_ms
        self.capacity = self.window_frames
        self.eff_agree = self.min_agree
        self.eff_margin = self.min_margin

    def _tune(self, now_ms: int) -> None:
        """按实测帧间隔调整窗口长度与票数需求（只在低帧率下生效）。"""
        if self._last_stamp is not None:
            dt = now_ms - self._last_stamp
            if 3 <= dt <= 3000:
                self._dts.append(dt)
        self._last_stamp = now_ms

        if not self.adaptive or len(self._dts) < 2:
            return

        dt = statistics.median(self._dts)
        self.frame_dt = dt
        # 窗口至少覆盖 min_agree + 1 帧，否则永远凑不够票
        need = int(dt * (self.min_agree + 1))
        self.window_ms = int(min(self.max_window_ms, max(self._base_window_ms, need)))
        # 空闲超时不能短于 2 个帧间隔，否则低帧率下每帧之间就被判成 idle
        self.idle_timeout_ms = int(max(self._base_idle_ms, dt * 2))

        cap = int(self.window_ms / dt) + 1
        self.capacity = max(2, min(self.window_frames, cap))
        self.eff_agree = min(self.min_agree, self.capacity)
        self.eff_margin = min(self.min_margin, max(1, self.eff_agree - 1))

    def tune_info(self) -> dict:
        """给日志用：当前窗口/票数/帧间隔。"""
        return {
            "fps": (1000.0 / self.frame_dt) if self.frame_dt else None,
            "window_ms": self.window_ms,
            "capacity": self.capacity,
            "agree": self.eff_agree,
            # 左右互切需要"几乎一边倒"的票数
            "need_flip": min(self.capacity, max(self.eff_agree + 2, 4)),
        }

    def _prune(self, now_ms: int) -> None:
        while self.history and now_ms - self.history[0][0] > self.window_ms:
            self.history.popleft()

    def _reverse_blocked(
        self, candidate: Optional[str], votes: int, now_ms: int
    ) -> bool:
        """禁止 left / right 直接互切，必须先回到 idle 或给出强证据。

        模型在 fliplr=0.5 下训练时左右两类语义自相矛盾，逐帧会在两个类之间
        跳。窗口投票 300 ms 就能凑够 3 票，冷却一到就切换，表现为约 3 Hz 抖动。
        这里要求反向手势在窗口内几乎一边倒（默认 4/5 票）并持续 lr_hold_ms，
        才允许换边；否则维持原指令，并让 idle 超时把它收回。
        """
        if not self.guard_lr or candidate is None or candidate == self.gesture:
            self._opp_candidate = None
            return False

        current = GESTURE_COMMAND.get(self.gesture or "")
        nxt = GESTURE_COMMAND.get(candidate, "")
        if OPPOSITE_CMD.get(current) != nxt:
            self._opp_candidate = None
            return False

        if self._opp_candidate != candidate:
            self._opp_candidate = candidate
            self._opp_since = now_ms

        need_votes = min(self.capacity, max(self.eff_agree + 2, 4))
        strong = (
            votes >= need_votes
            and now_ms - self._opp_since >= self.lr_hold_ms
        )
        if strong:
            self._opp_candidate = None
            return False
        return True

    def update(
        self, gesture: Optional[str], confidence: float, now_ms: int
    ) -> StableState:
        self._tune(now_ms)
        self.history.append((now_ms, gesture))
        self._prune(now_ms)

        counts = Counter(g for _, g in self.history if g in GESTURE_COMMAND)
        candidate: Optional[str] = None
        votes = 0
        runner = 0
        if counts:
            ranked = counts.most_common(2)
            candidate, votes = ranked[0]
            runner = ranked[1][1] if len(ranked) > 1 else 0

        # 窗口内两类几乎平分秋色，说明本帧证据不可信，同样不刷新有效期
        uncertain = candidate is not None and (votes - runner) < self.eff_margin
        blocked = self._reverse_blocked(candidate, votes, now_ms)

        if gesture in GESTURE_COMMAND and not blocked and not uncertain:
            self.last_valid = now_ms

        in_stop_hold = self.command == "stop" and now_ms < self.stop_until
        cooled = now_ms - self.last_switch >= self.switch_cooldown_ms

        if (
            not in_stop_hold
            and not blocked
            and not uncertain
            and candidate is not None
            and votes >= self.eff_agree
            and cooled
        ):
            if candidate != self.gesture:
                self.gesture = candidate
                self.command = GESTURE_COMMAND[candidate]
                self.confidence = confidence
                self.stable_since = now_ms
                self.last_switch = now_ms
                if candidate == "Stop":
                    self.stop_until = now_ms + self.stop_hold_ms
            else:
                self.confidence = confidence

        if now_ms - self.last_valid > self.idle_timeout_ms:
            if self.command != IDLE:
                self.command = IDLE
                self.gesture = None
                self.confidence = 0.0
                self.stable_since = now_ms
            candidate = None
            votes = 0

        stable_ms = 0
        if self.command != IDLE:
            stable_ms = max(0, now_ms - self.stable_since)

        return StableState(
            gesture=self.gesture,
            command=self.command,
            confidence=self.confidence if self.command != IDLE else 0.0,
            stable_ms=stable_ms,
            candidate=candidate,
            votes=votes,
            history=[g for _, g in self.history],
        )
