# -*- coding: utf-8 -*-
"""视频源：优先读取 video/ 文件夹，也支持摄像头。"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def list_videos(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTS
    )


class VideoFolderSource:
    """顺序播放文件夹内所有视频，可循环。"""

    def __init__(
        self,
        folder: str | Path,
        loop: bool = True,
        only: str | None = None,
    ):
        self.folder = Path(folder)
        self.loop = loop
        self.files = list_videos(self.folder)
        if only:
            picked = [p for p in self.files if p.name == only]
            if picked:
                self.files = picked
        if not self.files:
            raise FileNotFoundError(f"视频文件夹里没有可读视频：{self.folder}")

        self.index = -1
        self.cap: Optional[cv2.VideoCapture] = None
        self.current_name = ""
        self._open_next(start=True)

    def _open_next(self, start: bool = False) -> bool:
        attempts = 0
        while attempts <= len(self.files):
            self.index = 0 if start else self.index + 1
            start = False
            attempts += 1
            if self.index >= len(self.files):
                if not self.loop:
                    return False
                self.index = 0
            cap = cv2.VideoCapture(str(self.files[self.index]))
            if cap.isOpened():
                self.cap = cap
                self.current_name = self.files[self.index].name
                return True
            cap.release()
        return False

    @property
    def fps(self) -> float:
        if self.cap is None:
            return 30.0
        v = self.cap.get(cv2.CAP_PROP_FPS)
        return v if v and 1 <= v <= 240 else 30.0

    def read(self) -> Optional[np.ndarray]:
        while True:
            if self.cap is None:
                return None
            ok, frame = self.cap.read()
            if ok:
                return frame
            self.cap.release()
            self.cap = None
            if not self._open_next():
                return None

    def describe(self) -> str:
        return f"视频文件夹 · {len(self.files)} 个文件 · 当前 {self.current_name}"

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class CameraSource:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 {index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap = cap
        self.index = index
        self.current_name = f"camera:{index}"

    @property
    def fps(self) -> float:
        v = self.cap.get(cv2.CAP_PROP_FPS)
        return v if v and 1 <= v <= 240 else 30.0

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self.cap.read()
        return frame if ok else None

    def describe(self) -> str:
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return f"摄像头 {self.index} · {w}x{h}"

    def close(self) -> None:
        self.cap.release()
