"""Game-specific input actions with conservative safety checks."""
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
        self.last_color_notice = 0.0
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.02

    def stop(self):
        self.stop_event.set()
        try:
            pyautogui.mouseUp()
        except Exception:
            pass

    def reset(self):
        self.stop_event.clear()
        self.last_action = 0.0
        self.last_target = None

    def _region(self, monitor, key):
        regions = self.config.get("regions", {})
        if key not in regions or len(regions[key]) != 4:
            raise ValueError(f"config.json regions.{key} 설정이 없습니다.")
        x, y, w, h = regions[key]
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"regions.{key} 값은 화면 비율 0~1이어야 합니다.")
        return (
            int(monitor["left"] + x * monitor["width"]),
            int(monitor["top"] + y * monitor["height"]),
            int(w * monitor["width"]),
            int(h * monitor["height"]),
        )

    @staticmethod
    def _crop(frame, monitor, rect):
        x, y, w, h = rect
        left = max(0, x - monitor["left"])
        top = max(0, y - monitor["top"])
        right = min(frame.shape[1], left + w)
        bottom = min(frame.shape[0], top + h)
        if right <= left or bottom <= top:
            return None
        return frame[top:bottom, left:right]

    def act(self, game, frame, monitor):
        if self.stop_event.is_set() or game not in {
            "reaction", "aim", "tracking", "skip", "spam", "color"
        }:
            return

        now = time.monotonic()
        thresholds = self.config.get("thresholds", {})

        if game == "reaction":
            rect = self._region(monitor, "play_area")
            crop = self._crop(frame, monitor, rect)
            if crop is None:
                return
            point = green_signal(crop, thresholds.get("green_area_min", 120))
            if point and now - self.last_action >= 0.20 and not self.stop_event.is_set():
                pyautogui.click(rect[0] + point[0], rect[1] + point[1])
                self.last_action = now
                self.log("반응 게임: 초록 신호 후보 클릭")

        elif game in ("aim", "tracking"):
            rect = self._region(monitor, "play_area")
            crop = self._crop(frame, monitor, rect)
            if crop is None:
                return
            targets = orange_targets(crop, thresholds.get("orange_area_min", 65))
            if not targets:
                return
            tx, ty = targets[0][0], targets[0][1]
            if now - self.last_action < (0.12 if game == "aim" else 0.05):
                return
            if self.stop_event.is_set():
                return
            if game == "tracking":
                pyautogui.moveTo(rect[0] + tx, rect[1] + ty, duration=0.025)
                self.log("추적 게임: 타깃 위치 추적")
            else:
                pyautogui.click(rect[0] + tx, rect[1] + ty)
                self.log("과녁 게임: 원형 타깃 후보 클릭")
            self.last_action = now

        elif game == "skip":
            key = highlighted_key(frame)
            if key and now - self.last_action >= 0.25 and not self.stop_event.is_set():
                pyautogui.press(key.lower())
                self.last_action = now
                self.log(f"키 입력 게임: {key}")

        elif game == "spam":
            # This is only reached after OCR identifies the spam mini-game with
            # multiple distinct phrases. Keep a moderate rate and use configured
            # button location; do not click anywhere based on orange pixels.
            rect = self._region(monitor, "main_button")
            if now - self.last_action >= 0.10 and not self.stop_event.is_set():
                pyautogui.click(rect[0] + rect[2] // 2, rect[1] + rect[3] // 2)
                self.last_action = now
                self.log("연타 게임: 설정된 버튼 위치 클릭")

        elif game == "color":
            # Color-word rules and answer-button layout are not known from the
            # supplied source/screenshots. Never guess or click a random answer.
            if now - self.last_color_notice >= 3.0:
                self.log("색깔 게임 감지: 정답/선택지 판별은 검증 전이라 입력 보류")
                self.last_color_notice = now
