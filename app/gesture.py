# -*- coding: utf-8 -*-
"""手势稳定器：滑窗投票 + 切换冷却 + 急停保持 + 空闲超时。"""
from __future__ import annotations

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

        need_votes = min(self.window_frames, max(self.min_agree + 2, 4))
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
        uncertain = candidate is not None and (votes - runner) < self.min_margin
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
            and votes >= self.min_agree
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
