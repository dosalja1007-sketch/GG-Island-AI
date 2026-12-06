
import time
import threading
import pyautogui
from .vision import orange_targets, green_signal, highlighted_key

class AutoPlayer:
    def __init__(self, config, log):
        self.config = config
        self.log = log
        self.stop_event = threading.Event()
        self.last_action = 0.0
        self.last_target = None
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.02

    def stop(self):
        self.stop_event.set()

    def reset(self):
        self.stop_event.clear()

    def _region(self, monitor, key):
        x, y, w, h = self.config["regions"][key]
        return (int(monitor["left"] + x*monitor["width"]),
                int(monitor["top"] + y*monitor["height"]),
                int(w*monitor["width"]), int(h*monitor["height"]))

    def act(self, game, frame, monitor):
        if self.stop_event.is_set():
            return
        now = time.monotonic()
        if game == "reaction":
            # Only click after a clear green signal appears in the configured play area.
            x, y, w, h = self._region(monitor, "play_area")
            crop = frame[int(y-monitor["top"]):int(y-monitor["top"]+h),
                         int(x-monitor["left"]):int(x-monitor["left"]+w)]
            point = green_signal(crop, self.config["thresholds"]["green_area_min"])
            if point and now - self.last_action > 0.12:
                pyautogui.click(x + point[0], y + point[1])
                self.last_action = now
                self.log("초록 신호 감지 → 클릭")
        elif game in ("aim", "tracking", "aim_or_tracking"):
            x, y, w, h = self._region(monitor, "play_area")
            crop = frame[int(y-monitor["top"]):int(y-monitor["top"]+h),
                         int(x-monitor["left"]):int(x-monitor["left"]+w)]
            targets = orange_targets(crop, self.config["thresholds"]["orange_area_min"])
            if targets and now - self.last_action > (0.035 if game == "tracking" else 0.09):
                tx, ty = targets[0][0], targets[0][1]
                if game == "tracking":
                    pyautogui.moveTo(x+tx, y+ty, duration=0.02)
                else:
                    pyautogui.click(x+tx, y+ty)
                self.last_action = now
                self.log(("주황 타깃 추적" if game == "tracking" else "주황 타깃 클릭"))
        elif game == "skip":
            key = highlighted_key(frame)
            if key and now - self.last_action > 0.18:
                pyautogui.press(key.lower())
                self.last_action = now
                self.log(f"키 감지 → {key}")
        elif game == "spam":
            # Button location is configurable; this is intentionally rate-limited.
            x, y, w, h = self._region(monitor, "main_button")
            if now - self.last_action > 0.055:
                pyautogui.click(x+w//2, y+h//2)
                self.last_action = now
                self.log("연타 클릭")
        elif game == "color":
            self.log_once_color()
        # Unknown/ambiguous color game is deliberately not auto-answered.
    def log_once_color(self):
        if time.monotonic() - self.last_action > 3:
            self.log("색 헷갈림: 정답 판별 미구현 — 오답 입력 방지를 위해 대기")
            self.last_action = time.monotonic()
