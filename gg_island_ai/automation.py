import time
import math
import pyautogui

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

try:
    from .vision import red_yellow_targets
except Exception:
    from vision import red_yellow_targets

class AutoPlayer:
    def __init__(self, config, log=print):
        self.config = config or {}
        self.log = log
        self.last_click_time = 0.0
        self.click_interval = 0.30
        self.tracks = []
        self.next_id = 1
        self.last_frame_time = None
        self.enabled = True

    def stop(self):
        self.enabled = False
        self.tracks.clear()

    def start(self):
        self.enabled = True

    def _area(self, frame, monitor):
        h, w = frame.shape[:2]
        roi = self.config.get("play_area")
        if isinstance(roi, dict):
            x1 = max(0, min(w-1, int(roi.get("x", 0))))
            y1 = max(0, min(h-1, int(roi.get("y", 0))))
            x2 = max(x1+1, min(w, int(roi.get("width", w))))
            y2 = max(y1+1, min(h, int(roi.get("height", h))))
            return x1, y1, x2, y2
        return 0, 0, w, h

    def _screen_point(self, x, y, monitor):
        # Captured frame coordinates are relative to the selected monitor.
        left = int(monitor.get("left", 0)) if isinstance(monitor, dict) else 0
        top = int(monitor.get("top", 0)) if isinstance(monitor, dict) else 0
        return left + int(x), top + int(y)

    def _update_tracks(self, detections, now):
        # Match each detection to the closest existing track, using size as a cue.
        unmatched = set(range(len(detections)))
        for tr in self.tracks:
            best = None
            best_cost = 1e9
            for j in list(unmatched):
                x, y, r, area = detections[j]
                dt = max(0.001, now - tr["time"])
                px = tr["x"] + tr["vx"] * dt
                py = tr["y"] + tr["vy"] * dt
                dist = math.hypot(x-px, y-py)
                gate = max(12.0, tr["r"]*2.8, r*2.8)
                size_diff = abs(r-tr["r"])
                cost = dist + size_diff*1.5
                if dist <= gate and cost < best_cost:
                    best, best_cost = j, cost
            if best is not None:
                x, y, r, area = detections[best]
                dt = max(0.001, now - tr["time"])
                vx = (x-tr["x"]) / dt
                vy = (y-tr["y"]) / dt
                # Smooth velocity to avoid noisy jumps from tiny blobs.
                tr["vx"] = 0.55*tr["vx"] + 0.45*vx
                tr["vy"] = 0.55*tr["vy"] + 0.45*vy
                tr["x"], tr["y"], tr["r"], tr["area"], tr["time"] = x, y, r, area, now
                tr["miss"] = 0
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

        # Keep clicked targets as tombstones briefly so a lingering target is
        # never clicked again due to a one-frame detection flicker.
        self.tracks = [t for t in self.tracks if t["miss"] <= (2 if t["clicked"] else 1)]

    def act(self, game, frame, monitor):
        if not self.enabled or frame is None or frame.size == 0:
            return
        now = time.monotonic()

        if game in ("aim", "tracking"):
            x1, y1, x2, y2 = self._area(frame, monitor)
            crop = frame[y1:y2, x1:x2]
            min_area = int(self.config.get("target_area_min", 2))
            detections = red_yellow_targets(crop, min_area)
            detections = [(x+x1, y+y1, r, a) for x, y, r, a in detections]
            self._update_tracks(detections, now)

            if game == "tracking":
                active = [t for t in self.tracks if t["miss"] == 0]
                if active:
                    t = max(active, key=lambda z: z["area"])
                    sx, sy = self._screen_point(t["x"], t["y"], monitor)
                    pyautogui.moveTo(sx, sy, duration=0)
                return

            # Aim: one click per tracked target, and at least 300 ms between clicks.
            candidates = [t for t in self.tracks if not t["clicked"] and t["miss"] == 0]
            if not candidates or now - self.last_click_time < self.click_interval:
                return
            # Choose the clearest/largest target; tiny targets remain eligible.
            t = max(candidates, key=lambda z: (z["area"], -z["miss"]))
            age = max(0.0, now - t["time"])
            lead = min(0.025, age)
            px = int(round(t["x"] + t["vx"] * lead))
            py = int(round(t["y"] + t["vy"] * lead))
            sx, sy = self._screen_point(px, py, monitor)
            # Mark before sending input: prevents duplicate clicks if input is delayed.
            t["clicked"] = True
            self.last_click_time = now
            pyautogui.click(sx, sy)
            return

        if game == "reaction":
            try:
                from .vision import green_signal
            except Exception:
                from vision import green_signal
            signals = green_signal(frame, 30)
            if signals and now - self.last_click_time >= self.click_interval:
                x, y, _ = max(signals, key=lambda p: p[2])
                sx, sy = self._screen_point(x, y, monitor)
                pyautogui.click(sx, sy)
                self.last_click_time = now
        elif game == "skip":
            try:
                from .vision import highlighted_key
            except Exception:
                from vision import highlighted_key
            key = highlighted_key(frame)
            if key and now - self.last_click_time >= self.click_interval:
                pyautogui.press(key.lower())
                self.last_click_time = now
        elif game == "spam":
            if now - self.last_click_time >= self.click_interval:
                h, w = frame.shape[:2]
                sx, sy = self._screen_point(w//2, h//2, monitor)
                pyautogui.click(sx, sy)
                self.last_click_time = now
