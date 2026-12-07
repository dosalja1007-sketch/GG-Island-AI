import time
import math
import pyautogui

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

try:
    from .vision import red_yellow_targets, green_signal, highlighted_key, combo_keys
except Exception:
    from vision import red_yellow_targets, green_signal, highlighted_key, combo_keys

class AutoPlayer:
    def __init__(self, config, log=print):
        self.config = config or {}
        self.log = log
        self.click_interval = 0.30
        self.last_click_time = 0.0
        self.last_action = 0.0
        self.last_combo_signature = None
        self.tracks = []
        self.next_id = 1
        self.enabled = False

    def reset(self):
        self.tracks.clear()
        self.next_id = 1
        self.last_click_time = 0.0
        self.last_action = 0.0
        self.last_combo_signature = None
        self.enabled = True

    def stop(self):
        self.enabled = False
        self.tracks.clear()
        try:
            pyautogui.mouseUp()
        except Exception:
            pass

    def _screen_point(self, x, y, monitor):
        left = int(monitor.get("left", 0)) if isinstance(monitor, dict) else 0
        top = int(monitor.get("top", 0)) if isinstance(monitor, dict) else 0
        return left + int(x), top + int(y)

    def _update_tracks(self, detections, now):
        unmatched = set(range(len(detections)))
        for tr in self.tracks:
            best, best_cost = None, float("inf")
            for j in unmatched:
                x, y, r, area = detections[j]
                dt = max(0.001, now - tr["time"])
                px, py = tr["x"] + tr["vx"]*dt, tr["y"] + tr["vy"]*dt
                dist = math.hypot(x-px, y-py)
                if dist <= max(12.0, tr["r"]*2.8, r*2.8):
                    cost = dist + abs(r-tr["r"])*1.5
                    if cost < best_cost:
                        best, best_cost = j, cost
            if best is not None:
                x, y, r, area = detections[best]
                dt = max(0.001, now-tr["time"])
                vx, vy = (x-tr["x"])/dt, (y-tr["y"])/dt
                tr["vx"] = 0.55*tr["vx"] + 0.45*vx
                tr["vy"] = 0.55*tr["vy"] + 0.45*vy
                tr.update(x=x, y=y, r=r, area=area, time=now, miss=0)
                unmatched.remove(best)
            else:
                tr["miss"] += 1

        for j in unmatched:
            x, y, r, area = detections[j]
            self.tracks.append({
                "id": self.next_id, "x": x, "y": y, "r": r, "area": area,
                "vx": 0.0, "vy": 0.0, "time": now, "miss": 0, "clicked": False
            })
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t["miss"] <= (2 if t["clicked"] else 1)]

    def act(self, game, frame, monitor):
        if not self.enabled or frame is None or frame.size == 0:
            return
        now = time.monotonic()

        if game in ("aim", "tracking"):
            h, w = frame.shape[:2]

            # Only analyze the central 70% of the captured monitor.
            # This excludes peripheral desktop/browser UI from target detection.
            x1, x2 = int(w*0.15), int(w*0.85)
            y1, y2 = int(h*0.15), int(h*0.85)
            crop = frame[y1:y2, x1:x2]
            detections = red_yellow_targets(crop, int(self.config.get("target_area_min", 2)))
            detections = [(x+x1, y+y1, r, a) for x, y, r, a in detections]
            self._update_tracks(detections, now)

            if game == "tracking":
                active = [t for t in self.tracks if t["miss"] == 0]
                if active:
                    t = max(active, key=lambda z: z["area"])
                    sx, sy = self._screen_point(t["x"], t["y"], monitor)
                    pyautogui.moveTo(sx, sy, duration=0)
                return

            ready = [t for t in self.tracks if not t["clicked"] and t["miss"] == 0]
            if not ready or now-self.last_click_time < self.click_interval:
                return
            t = max(ready, key=lambda z: z["area"])
            px = max(x1, min(x2-1, int(round(t["x"] + t["vx"]*0.025))))
            py = max(y1, min(y2-1, int(round(t["y"] + t["vy"]*0.025))))
            sx, sy = self._screen_point(px, py, monitor)
            t["clicked"] = True
            self.last_click_time = now
            try:
                pyautogui.click(sx, sy)
                self.log(f"중앙 플레이 영역 과녁 1회 클릭: ({sx},{sy})")
            except Exception:
                t["clicked"] = False
                raise
            return

        if game == "combo":
            keys = combo_keys(frame)
            if not 2 <= len(keys) <= 5:
                return
            signature = tuple(keys)
            # One complete input sequence per displayed combo; don't repeat
            # while the same letters remain visible after the last key.
            if signature == self.last_combo_signature:
                return
            self.last_combo_signature = signature
            for index, key in enumerate(keys):
                if not self.enabled:
                    break
                pyautogui.press(key.lower())
                if index < len(keys) - 1:
                    time.sleep(0.25)
            self.last_action = time.monotonic()
            self.log("콤보 입력 완료: " + " → ".join(keys))
            return

        if game == "reaction":
            pts = green_signal(frame, 30)
            if pts and now-self.last_action >= 0.30:
                x, y, _ = max(pts, key=lambda p: p[2])
                sx, sy = self._screen_point(x, y, monitor)
                pyautogui.click(sx, sy)
                self.last_action = now
        elif game == "skip":
            key = highlighted_key(frame)
            if key and now-self.last_action >= 0.30:
                pyautogui.press(key.lower())
                self.last_action = now
        elif game == "spam":
            if now-self.last_action >= 0.30:
                h, w = frame.shape[:2]
                sx, sy = self._screen_point(w//2, h//2, monitor)
                pyautogui.click(sx, sy)
                self.last_action = now
        elif game == "color":
            return
