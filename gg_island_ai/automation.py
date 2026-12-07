# -*- coding: utf-8 -*-
import ctypes
import time
import cv2
import numpy as np
from pynput.keyboard import Controller as KeyController
from pynput.mouse import Controller as MouseController, Button
from gg_island_ai.vision import find_skill_boxes, is_yellow_box, CANVAS_REGION, SKILL_REGION

_GLYPH_PATTERNS = {
    "q": [
        "..########..",
        ".##......##.",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##....##..##",
        "##.....##.##",
        ".##.....###.",
        "..#######.##",
        "..........##",
    ],
    "w": [
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##...##...##",
        "##...##...##",
        "##..####..##",
        "##..####..##",
        "##.##..##.##",
        "##.##..##.##",
        "####....####",
        "###......###",
        "##........##",
        "##........##",
    ],
    "e": [
        "############",
        "############",
        "##..........",
        "##..........",
        "##..........",
        "##..........",
        "#########...",
        "#########...",
        "##..........",
        "##..........",
        "##..........",
        "##..........",
        "############",
        "############",
    ],
    "r": [
        "##########..",
        "###########.",
        "##.......###",
        "##........##",
        "##........##",
        "##.......###",
        "###########.",
        "##########..",
        "##.....##...",
        "##......##..",
        "##.......##.",
        "##........##",
        "##........##",
        "##........##",
    ],
    "a": [
        "....####....",
        "...######...",
        "..##....##..",
        ".##......##.",
        "##........##",
        "##........##",
        "############",
        "############",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
    ],
    "s": [
        ".##########.",
        "############",
        "##........##",
        "##..........",
        "##..........",
        ".#########..",
        "..#########.",
        "..........##",
        "..........##",
        "..........##",
        "##........##",
        "############",
        ".##########.",
        "............",
    ],
    "d": [
        "#########...",
        "##########..",
        "##......###.",
        "##.......###",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##........##",
        "##.......###",
        "##......###.",
        "##########..",
        "#########...",
    ],
    "f": [
        "############",
        "############",
        "##..........",
        "##..........",
        "##..........",
        "##..........",
        "#########...",
        "#########...",
        "##..........",
        "##..........",
        "##..........",
        "##..........",
        "##..........",
        "##..........",
    ],
}


def _build_glyph_templates():
    templates = {}
    for ch, rows in _GLYPH_PATTERNS.items():
        arr = np.zeros((len(rows), len(rows[0])), dtype=np.uint8)
        for r, line in enumerate(rows):
            for c, val in enumerate(line):
                if val == "#":
                    arr[r, c] = 255
        templates[ch] = cv2.resize(arr, (24, 28), interpolation=cv2.INTER_NEAREST)
    return templates


class AutoPlayer:
    def __init__(self, config: dict, logger=None):
        self.config = config
        self.log = logger or print
        self.kb = KeyController()
        self.mouse = MouseController()
        self.active = True
        self.last_action_time = 0.0
        self.last_skill_signature = None
        self.last_skill_time = 0.0
        self.glyphs = _build_glyph_templates()

    def reset(self):
        self.active = True
        self.last_action_time = 0.0
        self.last_skill_signature = None
        self.last_skill_time = 0.0

    def stop(self):
        self.active = False

    def _crop_ratio(self, frame, rect):
        h, w = frame.shape[:2]
        x1, y1 = int(w * rect[0]), int(h * rect[1])
        x2, y2 = int(w * (rect[0] + rect[2])), int(h * (rect[1] + rect[3]))
        return frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)], (x1, y1)

    def _fast_press_key(self, key_str: str):
        k = key_str.lower()
        vk = ord(k.upper())
        try:
            ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
            time.sleep(0.01)
            ctypes.windll.user32.keybd_event(vk, 0, 2, 0)
        except Exception:
            self.kb.press(k)
            time.sleep(0.01)
            self.kb.release(k)

    def _fast_left_click(self, x: int, y: int):
        self.mouse.position = (int(x), int(y))
        try:
            ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
            time.sleep(0.01)
            ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
        except Exception:
            self.mouse.click(Button.left, 1)

    def _recognize_key_char(self, box_bgr):
        h, w = box_bgr.shape[:2]
        inner = box_bgr[int(h * 0.18):int(h * 0.76), int(w * 0.20):int(w * 0.80)]
        if inner.size == 0:
            return None, 0.0

        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        _, bin_img = cv2.threshold(gray, 115, 255, cv2.THRESH_BINARY_INV)

        coords = cv2.findNonZero(bin_img)
        if coords is None:
            return None, 0.0

        gx, gy, gw, gh = cv2.boundingRect(coords)
        if gw < 4 or gh < 6:
            return None, 0.0

        char_crop = bin_img[gy:gy + gh, gx:gx + gw]
        resized = cv2.resize(char_crop, (24, 28), interpolation=cv2.INTER_AREA)

        best_char = None
        best_score = -1.0
        for ch, tmpl in self.glyphs.items():
            res = cv2.matchTemplate(resized, tmpl, cv2.TM_CCOEFF_NORMED)
            score = float(res[0][0])
            if score > best_score:
                best_score = score
                best_char = ch

        return best_char, best_score

    def act(self, game: str, frame, mon: dict):
        if not self.active:
            return
        now = time.monotonic()

        if game == "skill_combo":
            self._act_skill_combo(frame, now)
        elif game == "green_light":
            self._act_green_light(frame, mon, now)
        elif game == "target":
            self._act_target(frame, mon, now)

    def _act_skill_combo(self, frame, now):
        rect = self.config.get("regions", {}).get("skill_combo_area", list(SKILL_REGION))
        roi, _ = self._crop_ratio(frame, rect)
        if roi.size == 0:
            return

        boxes = find_skill_boxes(roi)
        if not (2 <= len(boxes) <= 5):
            return

        fx, fy, fw, fh = boxes[0]
        if not is_yellow_box(roi[fy:fy + fh, fx:fx + fw]):
            return

        min_score = float(self.config.get("thresholds", {}).get("skill_match_threshold", 0.65))
        sequence = []
        scores = []
        for (bx, by, bw, bh) in boxes:
            box_img = roi[by:by + bh, bx:bx + bw]
            ch, sc = self._recognize_key_char(box_img)
            if ch and sc >= min_score:
                sequence.append(ch)
                scores.append(round(sc, 2))
            else:
                return

        sig = (tuple(sequence), len(boxes))
        if sig == self.last_skill_signature and (now - self.last_skill_time) < 0.28:
            return

        input_delay = float(self.config.get("skills", {}).get("input_delay", 0.022))
        self.last_skill_signature = sig
        self.last_skill_time = now

        self.log(f"[스킬키] {' '.join(k.upper() for k in sequence)} 입력 (신뢰도: {scores})", success=True)
        for key_char in sequence:
            if not self.active:
                break
            self._fast_press_key(key_char)
            time.sleep(input_delay)

    def _act_green_light(self, frame, mon, now):
        """초록불 점등 시 게임 캔버스 정중앙 마우스 좌클릭"""
        if now - self.last_action_time < 0.7:
            return
        rect = self.config.get("regions", {}).get("green_light_area", list(CANVAS_REGION))
        roi, (offset_x, offset_y) = self._crop_ratio(frame, rect)
        if roi.size == 0:
            return

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, np.array([38, 110, 110]), np.array([82, 255, 255]))
        ratio = cv2.countNonZero(green_mask) / max(1, roi.shape[0] * roi.shape[1])
        min_ratio = float(self.config.get("thresholds", {}).get("green_light_ratio", 0.45))

        if ratio >= min_ratio:
            click_x = offset_x + (roi.shape[1] // 2) + mon["left"]
            click_y = offset_y + (roi.shape[0] // 2) + mon["top"]
            self._fast_left_click(click_x, click_y)
            self.last_action_time = now
            self.log(f"[초록불] 마우스 좌클릭 실행 ({click_x}, {click_y} · 비율: {ratio:.2f})", success=True)

    def _act_target(self, frame, mon, now):
        """에임 과녁 맞추기 (게임 캔버스 내 픽셀 원형 과녁 중심 마우스 좌클릭)"""
        if now - self.last_action_time < 0.10:
            return
        rect = self.config.get("regions", {}).get("play_area", list(CANVAS_REGION))
        roi, (offset_x, offset_y) = self._crop_ratio(frame, rect)
        if roi.size == 0:
            return

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        red_mask1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([22, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([170, 120, 120]), np.array([180, 255, 255]))
        target_mask = cv2.bitwise_or(red_mask1, red_mask2)
        green_mask = cv2.inRange(hsv, np.array([38, 110, 110]), np.array([82, 255, 255]))

        min_orange = float(self.config.get("thresholds", {}).get("orange_area_min", 45))
        min_green = float(self.config.get("thresholds", {}).get("green_area_min", 100))

        target_contour = None
        for mask, min_area in [(target_mask, min_orange), (green_mask, min_green)]:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) >= min_area:
                    target_contour = largest
                    break

        if target_contour is None:
            return

        m = cv2.moments(target_contour)
        if m["m00"] > 0:
            cx = int(m["m10"] / m["m00"]) + offset_x + mon["left"]
            cy = int(m["m01"] / m["m00"]) + offset_y + mon["top"]
            self._fast_left_click(cx, cy)
            self.last_action_time = now
            self.log(f"[과녁] 마우스 좌클릭 실행 ({cx}, {cy})", success=True)
