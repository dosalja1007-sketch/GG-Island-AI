"""Game-specific input with one-click-per-target tracking."""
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
        self.last_color_notice = 0.0
        self._tracks = []
        self._next_track_id = 1
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0

    def stop(self):
        self.stop_event.set()
        try:
            pyautogui.mouseUp()
        except Exception:
            pass

    def reset(self):
        self.stop_event.clear()
        self.last_action = 0.0
        self._tracks.clear()
        self._next_track_id = 1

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

    def _update_tracks(self, detections, now):
        """표적 위치/크기를 프레임 간 연결하고 클릭 여부를 기억한다."""
        for track in self._tracks:
            track["matched"] = False

        # 큰 과녁부터 매칭해 한 검출이 여러 track에 중복 배정되지 않게 한다.
        for x, y, radius in sorted(detections, key=lambda p: p[2], reverse=True):
            best = None
            best_distance = None
            for track in self._tracks:
                if track["matched"]:
                    continue
                dt = max(0.0, now - track["time"])
                dx, dy = x-track["x"], y-track["y"]
                distance = (dx*dx + dy*dy) ** 0.5
                allowed = max(22.0, radius*1.6, track["r"]*1.6)
                # 이동 표적은 프레임 사이 이동량을 조금 더 허용
                allowed += min(45.0, dt*650.0)
                size_ratio = max(radius, track["r"]) / max(1.0, min(radius, track["r"]))
                if distance <= allowed and size_ratio <= 2.8:
                    if best_distance is None or distance < best_distance:
                        best, best_distance = track, distance

            if best is None:
                best = {
                    "id": self._next_track_id,
                    "x": x, "y": y, "r": radius,
                    "time": now, "clicked": False, "matched": True,
                    "vx": 0.0, "vy": 0.0
                }
                self._next_track_id += 1
                self._tracks.append(best)
            else:
                dt = max(0.001, now - best["time"])
                vx = (x - best["x"]) / dt
                vy = (y - best["y"]) / dt
                best["vx"] = max(-1400.0, min(1400.0, vx))
                best["vy"] = max(-1400.0, min(1400.0, vy))
                best.update({"x": x, "y": y, "r": radius, "time": now, "matched": True})

        # 화면에서 한 프레임이라도 사라진 표적은 종료된 것으로 보고
        # 즉시 제거한다. 다음 표적이 바로 나타나도 새 표적으로 재무장된다.
        self._tracks = [t for t in self._tracks if t["matched"]]
        return [t for t in self._tracks if t["matched"]]

    def _aim(self, frame, monitor, now):
        rect = self._region(monitor, "play_area")
        crop = self._crop(frame, monitor, rect)
        if crop is None:
            return
        thresholds = self.config.get("thresholds", {})
        detections = orange_targets(crop, thresholds.get("target_area_min", 28))
        tracks = self._update_tracks(detections, now)

        # 아직 클릭하지 않은 표적만 처리한다.
        ready = [t for t in tracks if not t["clicked"]]
        if not ready or self.stop_event.is_set():
            return

        # 여러 과녁이면 가장 큰 과녁부터 클릭
        target = max(ready, key=lambda t: t["r"])
        # 현재 위치를 우선 사용하고, 캡처/입력 지연만큼 짧게 보정한다.
        lead = 0.025 if (abs(target["vx"]) + abs(target["vy"])) > 80 else 0.0
        px = int(target["x"] + target["vx"] * lead)
        py = int(target["y"] + target["vy"] * lead)
        px = max(0, min(crop.shape[1]-1, px))
        py = max(0, min(crop.shape[0]-1, py))

        # 클릭을 보내기 전에 clicked를 설정해 같은 프레임의 재호출 중복을 방지한다.
        target["clicked"] = True
        sx = max(rect[0], min(rect[0] + rect[2] - 1, rect[0] + px))
        sy = max(rect[1], min(rect[1] + rect[3] - 1, rect[1] + py))
        try:
            pyautogui.click(sx, sy)
            self.last_action = now
            self.log(f"과녁 1회 클릭: 중심=({sx},{sy}), 반지름={target['r']}px")
        except Exception:
            target["clicked"] = False
            raise

    def act(self, game, frame, monitor):
        if self.stop_event.is_set():
            return
        now = time.monotonic()
        thresholds = self.config.get("thresholds", {})

        if game == "aim":
            self._aim(frame, monitor, now)

        elif game == "tracking":
            rect = self._region(monitor, "play_area")
            crop = self._crop(frame, monitor, rect)
            if crop is None:
                return
            targets = orange_targets(crop, thresholds.get("target_area_min", 28))
            if targets:
                x, y, _ = max(targets, key=lambda p: p[2])
                if not self.stop_event.is_set():
                    pyautogui.moveTo(rect[0] + x, rect[1] + y, duration=0)
                    self.last_action = now

        elif game == "reaction":
            rect = self._region(monitor, "play_area")
            crop = self._crop(frame, monitor, rect)
            if crop is None:
                return
            points = green_signal(crop, thresholds.get("green_area_min", 120))
            if points and now - self.last_action >= 0.10 and not self.stop_event.is_set():
                x, y, _ = max(points, key=lambda p: p[2])
                pyautogui.click(rect[0] + x, rect[1] + y)
                self.last_action = now
                self.log("반응 게임: 초록 신호 후보 클릭")

        elif game == "skip":
            key = highlighted_key(frame)
            if key and now - self.last_action >= 0.12 and not self.stop_event.is_set():
                pyautogui.press(key[0].lower())
                self.last_action = now
                self.log(f"키 입력 게임: {key[0]}")

        elif game == "spam":
            rect = self._region(monitor, "main_button")
            if now - self.last_action >= 0.075 and not self.stop_event.is_set():
                pyautogui.click(rect[0] + rect[2]//2, rect[1] + rect[3]//2)
                self.last_action = now

        elif game == "color":
            if now - self.last_color_notice >= 3.0:
                self.log("색깔 게임 감지: 규칙 미검증으로 자동 입력 보류")
                self.last_color_notice = now
