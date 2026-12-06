
import json
import time
import threading
import tkinter as tk
import sys
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
import mss
from pynput import keyboard

from gg_island_ai.vision import classify
from gg_island_ai.automation import AutoPlayer


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("GG Island AI Auto Player")
        self.root.geometry("760x540")

        base_path = Path(
            getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)
        )
        config_path = base_path / "config.json"

        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.running = False
        self.auto_enabled = False
        self.monitor = None

        self.player = AutoPlayer(self.config, self.log)

        self._build()

        self.hotkey_listener = keyboard.Listener(
            on_press=self._on_key
        )
        self.hotkey_listener.daemon = True
        self.hotkey_listener.start()

        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.log("프로그램 준비 완료")
        self.log("게임 화면을 띄운 뒤 화면 분석을 시작하세요.")
        self.log("F8 키를 누르면 자동 입력이 즉시 중단됩니다.")

    def _build(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="GG Island AI Auto Player",
            font=("맑은 고딕", 17, "bold")
        ).pack(anchor="w")

        ttk.Label(
            outer,
            text="6개 미니게임 화면 감지 · 자동 입력 실험용"
        ).pack(anchor="w", pady=(0, 12))

        row = ttk.Frame(outer)
        row.pack(fill="x", pady=4)

        ttk.Button(
            row,
            text="화면 분석 시작",
            command=self.start
        ).pack(side="left", padx=(0, 6))

        ttk.Button(
            row,
            text="분석 중지",
            command=self.stop
        ).pack(side="left", padx=6)

        self.auto_btn = ttk.Button(
            row,
            text="자동 플레이 켜기",
            command=self.toggle_auto
        )
        self.auto_btn.pack(side="left", padx=6)

        ttk.Button(
            row,
            text="F8 긴급 정지",
            command=self.emergency_stop
        ).pack(side="left", padx=6)

        self.game_var = tk.StringVar(value="감지 대기")

        ttk.Label(
            outer,
            textvariable=self.game_var,
            font=("맑은 고딕", 12, "bold"),
            wraplength=700
        ).pack(anchor="w", pady=8)

        self.status_var = tk.StringVar(
            value="자동 플레이 꺼짐"
        )

        ttk.Label(
            outer,
            textvariable=self.status_var
        ).pack(anchor="w")

        self.logbox = tk.Text(
            outer,
            height=20,
            wrap="word",
            state="disabled"
        )
        self.logbox.pack(
            fill="both",
            expand=True,
            pady=(10, 0)
        )

        ttk.Label(
            outer,
            text="주의: OCR 인식이 불확실하면 자동 입력을 보류합니다."
        ).pack(anchor="w", pady=(8, 0))

    def log(self, msg):
        def write():
            if not self.root.winfo_exists():
                return

            self.logbox.configure(state="normal")
            self.logbox.insert(
                "end",
                time.strftime("[%H:%M:%S] ") + str(msg) + "\n"
            )
            self.logbox.see("end")
            self.logbox.configure(state="disabled")

        try:
            self.root.after(0, write)
        except Exception:
            pass

    def start(self):
        if self.running:
            return

        self.running = True

        threading.Thread(
            target=self.loop,
            daemon=True
        ).start()

        self.log("화면 분석 시작")

    def stop(self):
        self.running = False
        self.auto_enabled = False

        self.player.stop()

        self.auto_btn.configure(
            text="자동 플레이 켜기"
        )
        self.status_var.set("분석 중지")

        self.log("분석 및 자동 입력 중지")

    def toggle_auto(self):
        if not self.running:
            self.log("먼저 화면 분석을 시작하세요.")
            return

        self.auto_enabled = not self.auto_enabled

        if self.auto_enabled:
            self.player.reset()

            self.auto_btn.configure(
                text="자동 플레이 끄기"
            )
            self.status_var.set("자동 플레이 켜짐")

            self.log("자동 입력 활성화")

        else:
            self.player.stop()

            self.auto_btn.configure(
                text="자동 플레이 켜기"
            )
            self.status_var.set("자동 플레이 꺼짐")

            self.log("자동 입력 비활성화")

    def emergency_stop(self):
        self.auto_enabled = False
        self.player.stop()

        self.root.after(
            0,
            lambda: self.auto_btn.configure(
                text="자동 플레이 켜기"
            )
        )

        self.root.after(
            0,
            lambda: self.status_var.set("F8 긴급 정지됨")
        )

        self.log("긴급 정지 - 모든 자동 입력 중단")

    def _on_key(self, key):
        if key == keyboard.Key.f8:
            self.emergency_stop()

    def loop(self):
        try:
            with mss.mss() as sct:
                monitors = sct.monitors

                idx = min(
                    max(1, int(self.config.get("monitor", 1))),
                    len(monitors) - 1
                )

                mon = monitors[idx]
                self.monitor = mon

                while self.running:
                    try:
                        raw = np.array(sct.grab(mon))

                        frame = cv2.cvtColor(
                            raw,
                            cv2.COLOR_BGRA2BGR
                        )

                        game, conf, detail = classify(frame)

                        label = (
                            f"감지: {game} / "
                            f"신뢰도: {conf:.2f}\n"
                            f"분석 내용: {detail[:180]}"
                        )

                        self.root.after(
                            0,
                            lambda s=label: self.game_var.set(s)
                        )

                        min_conf = self.config.get(
                            "thresholds", {}
                        ).get("min_game_confidence", 0.72)

                        if (
                            self.auto_enabled
                            and conf >= min_conf
                        ):
                            self.player.act(
                                game,
                                frame,
                                mon
                            )

                        elif self.auto_enabled:
                            self.log(
                                f"게임 종류 불확실 - 자동 입력 보류 "
                                f"({game}, {conf:.2f})"
                            )

                        fps = float(
                            self.config.get("capture_fps", 12)
                        )

                        time.sleep(
                            max(0.03, 1.0 / fps)
                        )

                    except Exception as e:
                        self.log(f"화면 분석 오류: {e}")
                        time.sleep(0.5)

        except Exception as e:
            self.log(f"화면 캡처 시작 실패: {e}")

        finally:
            self.running = False

    def close(self):
        self.running = False
        self.auto_enabled = False

        self.player.stop()

        try:
            self.hotkey_listener.stop()
        except Exception:
            pass

        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
