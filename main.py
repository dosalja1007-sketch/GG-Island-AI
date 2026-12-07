# -*- coding: utf-8 -*-
"""GG Island AI - robust screen-analysis launcher."""

import importlib.util
import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    if sys._MEIPASS not in sys.path:
        sys.path.insert(0, sys._MEIPASS)

APP_TITLE = "GG Island AI Auto Player"


def app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _ensure_package_importable():
    """PyInstaller 환경에서도 gg_island_ai 패키지를 확실히 불러오도록 보정"""
    roots = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    roots.extend([app_base_dir(), Path(__file__).resolve().parent])

    for root in roots:
        pkg_dir = root / "gg_island_ai"
        if (pkg_dir / "vision.py").is_file() and (pkg_dir / "automation.py").is_file():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return


def find_config() -> Path:
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "config.json")
    candidates.extend([
        app_base_dir() / "config.json",
        Path(__file__).resolve().parent / "config.json",
    ])
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "config.json 파일을 찾지 못했습니다. EXE와 함께 빌드에 포함했는지 확인하세요.\n"
        + "확인한 위치:\n" + "\n".join(str(p) for p in candidates)
    )


def apply_default_config(config: dict) -> dict:
    config.setdefault("monitor", 1)
    config.setdefault("capture_fps", 30)

    config.setdefault("thresholds", {})
    config["thresholds"].setdefault("min_game_confidence", 0.72)
    config["thresholds"].setdefault("green_area_min", 100)
    config["thresholds"].setdefault("orange_area_min", 45)
    config["thresholds"].setdefault("green_light_ratio", 0.45)
    config["thresholds"].setdefault("skill_match_threshold", 0.65)

    config.setdefault("regions", {})
    config["regions"].setdefault("play_area", [0.256, 0.382, 0.488, 0.460])
    config["regions"].setdefault("main_button", [0.35, 0.72, 0.30, 0.16])
    config["regions"].setdefault("answer_area", [0.18, 0.55, 0.64, 0.30])
    config["regions"].setdefault("green_light_area", [0.256, 0.382, 0.488, 0.460])
    config["regions"].setdefault("skill_combo_area", [0.340, 0.520, 0.320, 0.140])

    config.setdefault("skills", {})
    config["skills"].setdefault("allowed_keys", ["q", "w", "e", "r", "a", "s", "d", "f"])
    config["skills"].setdefault("min_slots", 2)
    config["skills"].setdefault("max_slots", 5)
    config["skills"].setdefault("input_delay", 0.022)
    return config


def load_config():
    path = find_config()
    with path.open("r", encoding="utf-8-sig") as f:
        config = json.load(f)
    return apply_default_config(config), path


class App:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("780x590")
        self.root.minsize(680, 500)

        self.running = False
        self.auto_enabled = False
        self.worker = None
        self.stop_event = threading.Event()
        self.ui_queue = queue.Queue()
        self.last_detail = "아직 화면을 분석하지 않았습니다."
        self.frame_count = 0
        self.started_at = None
        self.hotkey_listener = None
        self.player = None
        self.classify = None
        self.dependencies_ok = False

        self._build()
        self._load_components()
        self._start_ui_queue_pump()
        self._start_hotkey()
    
