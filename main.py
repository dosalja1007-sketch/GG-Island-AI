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
                    label = f"게임 감지: {game}  |  신뢰도: {float(conf):.2f}"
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
            info.append(
                f"pytesseract: available; "
                f"tesseract_cmd={pytesseract.pytesseract.tesseract_cmd}"
            )
            try:
                info.append(
                    "Tesseract version: "
                    + str(pytesseract.get_tesseract_version())
                )
            except Exception as e:
                info.append(f"Tesseract executable error: {e!r}")
        except Exception as e:
            info.append(f"pytesseract error: {e!r}")

        payload = "\n".join(info)
        self.root.clipboard_clear()
        self.root.clipboard_append(payload)
        self.log(
            "진단 정보가 클립보드에 복사되었습니다. 메모장에 붙여넣을 수 있습니다.",
            success=True,
        )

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
