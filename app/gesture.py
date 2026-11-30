# -*- coding: utf-8 -*-
"""手势稳定器：滑窗投票 + 切换冷却 + 急停保持 + 空闲超时。"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional

from detector import GESTURE_COMMAND

IDLE = "idle"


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
    ):
        self.window_frames = window_frames
        self.window_ms = window_ms
        self.min_agree = min_agree
        self.switch_cooldown_ms = switch_cooldown_ms
        self.idle_timeout_ms = idle_timeout_ms
        self.stop_hold_ms = stop_hold_ms

        self.history: deque[tuple[int, Optional[str]]] = deque(maxlen=window_frames)
        self.gesture: Optional[str] = None
        self.command = IDLE
        self.confidence = 0.0
        self.stable_since = 0
        self.last_switch = -10**12
        self.last_valid = -10**12
        self.stop_until = -10**12

    def reset(self, now_ms: int) -> None:
        self.history.clear()
        self.gesture = None
        self.command = IDLE
        self.confidence = 0.0
        self.stable_since = now_ms
        self.last_switch = -10**12
        self.last_valid = -10**12
        self.stop_until = -10**12

    def _prune(self, now_ms: int) -> None:
        while self.history and now_ms - self.history[0][0] > self.window_ms:
            self.history.popleft()

    def update(
        self, gesture: Optional[str], confidence: float, now_ms: int
    ) -> StableState:
        if gesture in GESTURE_COMMAND:
            self.last_valid = now_ms

        self.history.append((now_ms, gesture))
        self._prune(now_ms)

        counts = Counter(g for _, g in self.history if g in GESTURE_COMMAND)
        candidate: Optional[str] = None
        votes = 0
        if counts:
            candidate, votes = counts.most_common(1)[0]

        in_stop_hold = self.command == "stop" and now_ms < self.stop_until
        cooled = now_ms - self.last_switch >= self.switch_cooldown_ms

        if (
            not in_stop_hold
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
