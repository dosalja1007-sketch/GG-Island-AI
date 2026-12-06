# -*- coding: utf-8 -*-
"""GG Island AI - robust screen-analysis launcher.

This version makes capture/thread/import errors visible in the GUI instead of
letting the worker thread terminate silently. It remains compatible with the
existing gg_island_ai.vision.classify and AutoPlayer interfaces.
"""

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

APP_TITLE = "GG Island AI Auto Player"


def app_base_dir() -> Path:
    """Directory containing bundled data (PyInstaller) or this source file."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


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


def load_config():
    path = find_config()
    with path.open("r", encoding="utf-8-sig") as f:
        config = json.load(f)
    config.setdefault("monitor", 1)
    config.setdefault("capture_fps", 8)
    config.setdefault("thresholds", {})
    config["thresholds"].setdefault("min_game_confidence", 0.72)
    config["thresholds"].setdefault("green_area_min", 100)
    config["thresholds"].setdefault("orange_area_min", 45)
    return config, path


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
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.log("프로그램 초기화 완료")
        self.log("[중요] '화면 분석 시작'을 누르면 아래 로그에 캡처 성공/실패가 표시됩니다.")
        self.log("F8 키는 자동 입력 긴급 정지입니다.")

    def _build(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text=APP_TITLE, font=("맑은 고딕", 17, "bold")).pack(anchor="w")
        ttk.Label(outer, text="화면 캡처 및 미니게임 감지 진단", font=("맑은 고딕", 9)).pack(anchor="w", pady=(2, 12))

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=(0, 8))
        self.start_btn = ttk.Button(buttons, text="화면 분석 시작", command=self.start)
        self.start_btn.pack(side="left", padx=(0, 6))
        self.stop_btn = ttk.Button(buttons, text="분석 중지", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        self.auto_btn = ttk.Button(buttons, text="자동 플레이 켜기", command=self.toggle_auto, state="disabled")
        self.auto_btn.pack(side="left", padx=6)
        ttk.Button(buttons, text="F8 긴급 정지", command=self.emergency_stop).pack(side="left", padx=6)
        ttk.Button(buttons, text="진단 정보 복사", command=self.copy_diagnostics).pack(side="right")

        self.status_var = tk.StringVar(value="상태: 준비 중")
        ttk.Label(outer, textvariable=self.status_var, font=("맑은 고딕", 10, "bold")).pack(anchor="w", pady=(2, 4))
        self.game_var = tk.StringVar(value="게임 감지: 대기 중")
        ttk.Label(outer, textvariable=self.game_var, font=("맑은 고딕", 12, "bold")).pack(anchor="w", pady=(2, 4))
        self.capture_var = tk.StringVar(value="화면 캡처: 아직 확인되지 않음")
        ttk.Label(outer, textvariable=self.capture_var).pack(anchor="w", pady=(0, 8))

        ttk.Label(outer, text="실행 로그", font=("맑은 고딕", 9, "bold")).pack(anchor="w")
        self.logbox = tk.Text(outer, height=18, wrap="word", state="disabled", font=("Consolas", 9))
        self.logbox.pack(fill="both", expand=True, pady=(5, 8))
        self.logbox.tag_configure("error", foreground="#c00000")
        self.logbox.tag_configure("success", foreground="#087a28")

        ttk.Label(
            outer,
            text="참고: OCR이 없어도 화면 캡처 자체는 시작되어야 합니다. OCR 설치 문제와 캡처 시작 문제를 별도로 표시합니다.",
            wraplength=740,
        ).pack(anchor="w")

    def _load_components(self):
        try:
            self.config, config_path = load_config()
            self.log(f"설정 파일 확인: {config_path}")
        except Exception as exc:
            self.config = {
                "monitor": 1,
                "capture_fps": 8,
                "thresholds": {"min_game_confidence": 0.72, "green_area_min": 100, "orange_area_min": 45},
                "regions": {"play_area": [0.08, 0.12, 0.84, 0.76], "main_button": [0.35, 0.72, 0.3, 0.16], "answer_area": [0.18, 0.55, 0.64, 0.3]},
            }
            self.log(f"설정 파일 오류: {exc}", error=True)

        try:
            import cv2
            import numpy as np
            import mss
            from gg_island_ai.vision import classify
            self.cv2, self.np, self.mss = cv2, np, mss
            self.classify = classify
            self.log(f"화면 분석 모듈 확인: OpenCV {cv2.__version__}", success=True)
            self.dependencies_ok = True
        except Exception as exc:
            self.log("화면 분석 모듈을 불러오지 못했습니다: " + repr(exc), error=True)
            self.log(traceback.format_exc(), error=True)

        try:
            from gg_island_ai.automation import AutoPlayer
            self.player = AutoPlayer(self.config, self.log)
            self.auto_btn.configure(state="normal")
            self.log("자동 입력 모듈 확인 완료", success=True)
        except Exception as exc:
            self.player = None
            self.log("자동 입력 모듈을 불러오지 못했습니다. 화면 분석만 사용할 수 있습니다: " + repr(exc), error=True)

        # OCR is optional for capture; show its status explicitly.
        try:
            has_pytesseract = importlib.util.find_spec("pytesseract") is not None
        except Exception:
            has_pytesseract = False
        if has_pytesseract:
            self.log("pytesseract 패키지: 확인됨 (Tesseract 실행 파일/언어 데이터는 별도 확인 필요)")
        else:
            self.log("pytesseract 패키지: 없음 — OCR 판별은 제한되지만 화면 캡처는 가능", error=True)

    def _start_hotkey(self):
        try:
            from pynput import keyboard
            self.hotkey_listener = keyboard.Listener(on_press=self._on_key)
            self.hotkey_listener.daemon = True
            self.hotkey_listener.start()
            self.log("F8 긴급 정지 키 등록 완료")
        except Exception as exc:
            self.log("F8 키 등록 실패 (창의 긴급 정지 버튼은 사용 가능): " + repr(exc), error=True)

    def _on_key(self, key):
        try:
            from pynput import keyboard
            if key == keyboard.Key.f8:
                self.root.after(0, self.emergency_stop)
        except Exception:
            pass

    def _start_ui_queue_pump(self):
        def pump():
            try:
                while True:
                    kind, payload = self.ui_queue.get_nowait()
                    if kind == "log":
                        msg, tag = payload
                        self.logbox.configure(state="normal")
                        self.logbox.insert("end", time.strftime("[%H:%M:%S] ") + msg + "\n", tag)
                        self.logbox.see("end")
                        self.logbox.configure(state="disabled")
                    elif kind == "status":
                        self.status_var.set(payload)
                    elif kind == "game":
                        self.game_var.set(payload)
                    elif kind == "capture":
                        self.capture_var.set(payload)
                    elif kind == "running":
                        is_running = bool(payload)
                        self.start_btn.configure(state="disabled" if is_running else "normal")
                        self.stop_btn.configure(state="normal" if is_running else "disabled")
            except queue.Empty:
                pass
            if self.root.winfo_exists():
                self.root.after(100, pump)
        self.root.after(100, pump)

    def log(self, msg, error=False, success=False):
        tag = "error" if error else "success" if success else ""
        self.ui_queue.put(("log", (str(msg), tag)))

    def _set_status(self, text):
        self.ui_queue.put(("status", text))

    def start(self):
        if self.running:
            self.log("이미 분석이 실행 중입니다.")
            return
        if not self.dependencies_ok:
            self.log("시작 불가: OpenCV/numpy/mss 모듈 중 하나 이상을 불러오지 못했습니다.", error=True)
            messagebox.showerror("분석 시작 실패", "화면 분석 모듈을 불러오지 못했습니다. 실행 로그의 오류 내용을 확인하세요.")
            return
        self.stop_event.clear()
        self.running = True
        self.frame_count = 0
        self.started_at = time.monotonic()
        self._set_status("상태: 화면 캡처 초기화 중…")
        self.ui_queue.put(("running", True))
        self.ui_queue.put(("capture", "화면 캡처: 초기화 중…"))
        self.log("분석 시작 요청을 받았습니다. 캡처 장치를 여는 중…")
        self.worker = threading.Thread(target=self._capture_loop, name="ScreenCaptureWorker", daemon=True)
        self.worker.start()

    def stop(self):
        if not self.running:
            self.log("현재 분석이 실행 중이 아닙니다.")
            return
        self.running = False
        self.stop_event.set()
        if self.player:
            try:
                self.player.stop()
            except Exception as exc:
                self.log("자동 입력 중지 중 오류: " + repr(exc), error=True)
        self._set_status("상태: 분석 중지됨")
        self.ui_queue.put(("running", False))
        self.log("분석 중지 요청 완료")

    def toggle_auto(self):
        if not self.player:
            self.log("자동 입력 모듈이 준비되지 않았습니다.", error=True)
            return
        if not self.running and not self.auto_enabled:
            self.log("먼저 '화면 분석 시작'을 눌러 주세요.", error=True)
            return
        self.auto_enabled = not self.auto_enabled
        if self.auto_enabled:
            self.player.reset()
            self.auto_btn.configure(text="자동 플레이 끄기")
            self._set_status("상태: 화면 분석 중 · 자동 입력 켜짐")
            self.log("자동 입력 활성화 — F8 또는 버튼으로 즉시 중지 가능")
        else:
            self.player.stop()
            self.auto_btn.configure(text="자동 플레이 켜기")
            self._set_status("상태: 화면 분석 중 · 자동 입력 꺼짐")
            self.log("자동 입력 비활성화")

    def emergency_stop(self):
        self.auto_enabled = False
        if self.player:
            try:
                self.player.stop()
            except Exception as exc:
                self.log("긴급 정지 처리 오류: " + repr(exc), error=True)
        self.auto_btn.configure(text="자동 플레이 켜기")
        self._set_status("상태: 긴급 정지됨 (화면 분석은 계속될 수 있음)")
        self.log("긴급 정지 — 모든 자동 입력 중단", error=True)

    def _capture_loop(self):
        """Worker thread. All capture initialization is inside the exception guard."""
        try:
            with self.mss.mss() as sct:
                monitors = sct.monitors
                if not monitors or len(monitors) < 2:
                    raise RuntimeError("화면 캡처 장치에서 모니터 정보를 가져오지 못했습니다.")

                requested = int(self.config.get("monitor", 1))
                idx = requested if 0 <= requested < len(monitors) else 1
                if idx == 0:
                    # Index 0 is the virtual combined desktop; valid but can be large.
                    self.log("모니터 설정: 전체 가상 화면(모든 모니터)")
                elif requested != idx:
                    self.log(f"설정된 모니터 {requested}번이 없어 {idx}번 모니터를 사용합니다.", error=True)
                mon = monitors[idx]
                self.log(
                    f"화면 캡처 성공: 모니터 {idx} / {mon['width']}x{mon['height']} / "
                    f"좌표 ({mon['left']}, {mon['top']})",
                    success=True,
                )
                self.ui_queue.put(("capture", f"화면 캡처: 정상 ({mon['width']} x {mon['height']})"))
                self._set_status("상태: 화면 분석 실행 중")

                fps = max(1.0, min(30.0, float(self.config.get("capture_fps", 8))))
                delay = 1.0 / fps
                while self.running and not self.stop_event.is_set():
                    tick = time.monotonic()
                    raw = self.np.array(sct.grab(mon))
                    if raw.size == 0:
                        raise RuntimeError("캡처된 화면 이미지가 비어 있습니다.")
                    frame = self.cv2.cvtColor(raw, self.cv2.COLOR_BGRA2BGR)
                    if frame is None or frame.size == 0:
                        raise RuntimeError("화면 이미지를 OpenCV 형식으로 변환하지 못했습니다.")

                    self.frame_count += 1
                    game, conf, detail = self.classify(frame)
                    self.last_detail = str(detail)
                    label = f"게임 감지: {game}  |  신뢰도: {float(conf):.2f}  |  {str(detail)[:100]}"
                    self.ui_queue.put(("game", label))

                    # Avoid flooding the log; report first frame and periodic progress.
                    if self.frame_count == 1:
                        self.log(f"첫 프레임 분석 완료: {frame.shape[1]}x{frame.shape[0]} / {detail}", success=True)
                    elif self.frame_count % 100 == 0:
                        self.log(f"분석 진행 중: {self.frame_count}프레임 / 마지막 결과: {game} ({conf:.2f})")

                    if self.auto_enabled and self.player:
                        min_conf = float(self.config.get("thresholds", {}).get("min_game_confidence", 0.72))
                        if float(conf) >= min_conf:
                            self.player.act(game, frame, mon)
                        elif self.frame_count % 40 == 0:
                            self.log("게임 판별 신뢰도가 낮아 자동 입력을 보류합니다.")

                    elapsed = time.monotonic() - tick
                    wait = max(0.0, delay - elapsed)
                    if wait:
                        self.stop_event.wait(wait)

            if self.stop_event.is_set() or not self.running:
                self.log(f"분석이 정상 종료되었습니다. 총 {self.frame_count}프레임 처리")
        except Exception as exc:
            self.running = False
            self.auto_enabled = False
            self.stop_event.set()
            self.log("화면 분석 시작/실행 실패: " + repr(exc), error=True)
            self.log(traceback.format_exc(), error=True)
            self.ui_queue.put(("capture", "화면 캡처: 실패 — 위 오류 로그 확인"))
            self._set_status("상태: 오류로 분석이 중단됨")
            self.ui_queue.put(("running", False))
        finally:
            if not self.running:
                self.ui_queue.put(("running", False))

    def copy_diagnostics(self):
        info = [
            f"OS: {os.name}",
            f"Python runtime: {sys.version}",
            f"Frozen EXE: {getattr(sys, 'frozen', False)}",
            f"Executable: {sys.executable}",
            f"App directory: {app_base_dir()}",
            f"Running: {self.running}",
            f"Frames: {self.frame_count}",
            f"Last analysis detail: {self.last_detail}",
        ]
        try:
            import cv2
            info.append(f"OpenCV: {cv2.__version__}")
        except Exception as e:
            info.append(f"OpenCV error: {e!r}")
        try:
            import mss
            info.append(f"mss: {getattr(mss, '__version__', 'available')}")
        except Exception as e:
            info.append(f"mss error: {e!r}")
        try:
            import pytesseract
            info.append(f"pytesseract: available; tesseract_cmd={pytesseract.pytesseract.tesseract_cmd}")
            try:
                info.append("Tesseract version: " + str(pytesseract.get_tesseract_version()))
            except Exception as e:
                info.append(f"Tesseract executable error: {e!r}")
        except Exception as e:
            info.append(f"pytesseract error: {e!r}")
        payload = "\n".join(info)
        self.root.clipboard_clear()
        self.root.clipboard_append(payload)
        self.log("진단 정보가 클립보드에 복사되었습니다. 메모장에 붙여넣을 수 있습니다.", success=True)

    def close(self):
        self.running = False
        self.stop_event.set()
        if self.player:
            try:
                self.player.stop()
            except Exception:
                pass
        if self.hotkey_listener:
            try:
                self.hotkey_listener.stop()
            except Exception:
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        App(root)
    except Exception as exc:
        messagebox.showerror("GG Island AI 시작 오류", f"프로그램 초기화 실패:\n{exc}\n\n{traceback.format_exc()}")
        try:
            root.destroy()
        except Exception:
            pass
        return
    root.mainloop()


if __name__ == "__main__":
    main()
