# -*- coding: utf-8 -*-
"""GG Island AI - adaptive target detection and OCR."""
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:
    pytesseract = None


def setup_tesseract():
    if pytesseract is None:
        return False
    paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        str(Path.home() / "AppData/Local/Tesseract-OCR/tesseract.exe"),
    ]
    found = shutil.which("tesseract")
    if found:
        paths.insert(0, found)
    for path in paths:
        if os.path.isfile(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return True
    return False


TESSERACT_READY = setup_tesseract()

# OCR은 게임 유형 판별용으로만 사용하고, 과녁 감지 경로에서는 호출하지 않는다.
_OCR_CACHE = {"time": 0.0, "text": ""}
_OCR_INTERVAL = 0.65


def read_screen_text(frame, force=False):
    if pytesseract is None or not TESSERACT_READY:
        return ""
    now = time.monotonic()
    if not force and now - _OCR_CACHE["time"] < _OCR_INTERVAL:
        return _OCR_CACHE["text"]
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 전체 확대는 처리 지연을 늘리므로 기본은 원본 해상도로 OCR
        try:
            result = pytesseract.image_to_string(
                gray, lang="kor+eng", config="--psm 11"
            )
        except Exception:
            result = pytesseract.image_to_string(
                gray, lang="eng", config="--psm 11"
            )
        _OCR_CACHE["text"] = result.lower().strip()
        _OCR_CACHE["time"] = now
        return _OCR_CACHE["text"]
    except Exception:
        _OCR_CACHE["time"] = now
        return _OCR_CACHE["text"]


GAME_WORDS = {
    "reaction": ["반응", "초록색", "신호", "green signal", "reaction", "반응속도"],
    "aim": ["과녁", "표적", "조준", "target", "aim", "맞추기"],
    "tracking": ["따라가기", "추적", "움직이는", "tracking", "follow"],
    "skip": ["키보드", "키를 누르", "누르세요", "keyboard", "press key"],
    "spam": ["연속 클릭", "빠르게 클릭", "클릭하세요", "spam", "click rapidly"],
    "color": ["색깔", "색상", "글자 색", "color", "colour"],
}


def red_yellow_targets(frame, min_area=28):
    """가변 크기의 빨간색 외곽 + 노란색 중심 과녁을 찾는다.
    반환값은 [(center_x, center_y, radius), ...]이며 입력 frame 기준 좌표다.
    """
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 빨강은 HSV hue의 양 끝에 걸쳐 있어 두 구간을 합친다.
    red_low = cv2.inRange(hsv, np.array([0, 75, 65]), np.array([13, 255, 255]))
    red_high = cv2.inRange(hsv, np.array([167, 75, 65]), np.array([180, 255, 255]))
    red = cv2.bitwise_or(red_low, red_high)

    # 노란 중심의 색상 범위는 화면 밝기 변화에 조금 여유를 둔다.
    yellow = cv2.inRange(hsv, np.array([15, 65, 70]), np.array([45, 255, 255]))

    # 3x3 커널은 작은 표적의 손실을 줄인다.
    kernel = np.ones((3, 3), np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_radius = max(3.0, min(h, w) * 0.002)
    max_radius = max(12.0, min(h, w) * 0.22)
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.28:
            continue

        (fx, fy), radius = cv2.minEnclosingCircle(contour)
        if radius < min_radius or radius > max_radius:
            continue

        cx, cy = int(round(fx)), int(round(fy))
        inner_r = max(2, int(radius * 0.34))
        x1, x2 = max(0, cx-inner_r), min(w, cx+inner_r+1)
        y1, y2 = max(0, cy-inner_r), min(h, cy+inner_r+1)
        patch = yellow[y1:y2, x1:x2]
        if patch.size == 0:
            continue

        yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
        disk = ((xx-(cx-x1))**2 + (yy-(cy-y1))**2) <= inner_r**2
        disk_count = int(np.count_nonzero(disk))
        if disk_count == 0:
            continue
        yellow_ratio = np.count_nonzero((patch > 0) & disk) / disk_count
        if yellow_ratio < 0.20:
            continue

        # 빨간색 테두리가 중심 주변에 실제로 존재하는지도 확인한다.
        outer_r = max(inner_r + 1, int(radius * 0.85))
        xa, xb = max(0, cx-outer_r), min(w, cx+outer_r+1)
        ya, yb = max(0, cy-outer_r), min(h, cy+outer_r+1)
        red_patch = red[ya:yb, xa:xb]
        if red_patch.size == 0 or cv2.countNonZero(red_patch) < max(5, int(area * 0.18)):
            continue

        candidates.append((cx, cy, int(round(radius))))

    # 중복 contour 후보를 중심 거리 기준으로 합친다.
    result = []
    for item in sorted(candidates, key=lambda p: p[2], reverse=True):
        x, y, r = item
        if any((x-px)**2 + (y-py)**2 < max(8, min(r, pr)*0.65)**2
               for px, py, pr in result):
            continue
        result.append(item)
    return result


def orange_targets(frame, min_area=28):
    """기존 automation.py 호출 호환용 이름. 실제 검출은 빨강/노랑 과녁."""
    return red_yellow_targets(frame, min_area=min_area)


def classify(frame):
    # 시각적 과녁 감지는 OCR보다 먼저 수행한다.
    targets = red_yellow_targets(frame)
    if targets:
        return "aim", 0.92, f"빨강/노랑 과녁 감지 {len(targets)}개"

    text = read_screen_text(frame)
    if not text:
        return "unknown", 0.0, "OCR 결과 없음 — 게임 판별 및 자동 입력 보류"

    scores = {
        game: sum(1 for word in words if word.lower() in text)
        for game, words in GAME_WORDS.items()
    }
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    game, score = ranked[0]
    if score < 2:
        return "unknown", 0.0, "게임 판별 단서 부족: " + text[:100]
    if len(ranked) > 1 and score == ranked[1][1]:
        return "unknown", 0.0, "게임 판별이 모호함: " + text[:100]
    confidence = min(0.90, 0.78 + score * 0.04)
    return game, confidence, f"OCR 판별: {game} / {text[:100]}"


def green_signal(frame, min_area=120):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([40, 80, 80]), np.array([90, 255, 255]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    signals = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        m = cv2.moments(contour)
        if m["m00"]:
            signals.append((int(m["m10"]/m["m00"]), int(m["m01"]/m["m00"]), int(area)))
    return signals


def highlighted_key(frame):
    if pytesseract is None or not TESSERACT_READY:
        return None
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(
            gray, lang="eng", config="--psm 11",
            output_type=pytesseract.Output.DICT
        )
        valid = {"Q", "W", "E", "R", "A", "S", "D", "F"}
        for i, word in enumerate(data["text"]):
            word = word.strip().upper()
            try:
                conf = float(data["conf"][i])
            except Exception:
                continue
            if word in valid and conf >= 70:
                x, y = data["left"][i], data["top"][i]
                ww, hh = data["width"][i], data["height"][i]
                return word, x + ww//2, y + hh//2
    except Exception:
        return None
    return None
