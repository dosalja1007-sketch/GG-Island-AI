import os
import time
import cv2
import numpy as np

_OCR_CACHE = ("", 0.0)
_TESSERACT_READY = False

def _setup_tesseract():
    global _TESSERACT_READY
    if _TESSERACT_READY:
        return
    try:
        import pytesseract
        for path in (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ):
            if os.path.isfile(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break
    except Exception:
        pass
    _TESSERACT_READY = True

def _target_candidates(frame, min_area=2):
    if frame is None or not hasattr(frame, "shape") or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red_a = cv2.inRange(hsv, np.array([0, 65, 65]), np.array([13, 255, 255]))
    red_b = cv2.inRange(hsv, np.array([167, 65, 65]), np.array([180, 255, 255]))
    red = cv2.bitwise_or(red_a, red_b)
    yellow = cv2.inRange(hsv, np.array([15, 65, 90]), np.array([42, 255, 255]))
    if min(h, w) >= 3:
        yellow = cv2.medianBlur(yellow, 3)

    count, labels, stats, centers = cv2.connectedComponentsWithStats(yellow, 8)
    results = []
    min_radius = max(2.0, min(h, w) * 0.0012)
    max_radius = min(h, w) * 0.10

    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < max(2, int(min_area)):
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = centers[i]
        radius = max(ww, hh) / 2.0
        if radius < min_radius or radius > max_radius:
            continue

        # The yellow center must be surrounded nearby by red-ring pixels.
        pad = max(2, int(radius * 2.2))
        xa, ya = max(0, x-pad), max(0, y-pad)
        xb, yb = min(w, x+ww+pad), min(h, y+hh+pad)
        red_count = cv2.countNonZero(red[ya:yb, xa:xb])
        if red_count < max(2, int(area * 0.08)):
            continue

        # Reject elongated yellow UI/text shapes; tolerate tiny antialiased targets.
        aspect = max(ww, hh) / max(1, min(ww, hh))
        if aspect > 2.8:
            continue
        results.append((int(round(cx)), int(round(cy)), float(radius), float(area)))
    return results

def red_yellow_targets(frame, min_area=2):
    return _target_candidates(frame, min_area)

def orange_targets(frame, min_area=2):
    return _target_candidates(frame, min_area)

def green_signal(frame, min_area=30):
    if frame is None or frame.size == 0:
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 70, 70]), np.array([90, 255, 255]))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    return [
        (int(centers[i][0]), int(centers[i][1]), int(stats[i, cv2.CC_STAT_AREA]))
        for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]

def _ocr(frame):
    global _OCR_CACHE
    now = time.monotonic()
    if now - _OCR_CACHE[1] < 0.65:
        return _OCR_CACHE[0]
    try:
        _setup_tesseract()
        import pytesseract
        h, w = frame.shape[:2]
        crop = frame[int(h*0.15):int(h*0.90), int(w*0.10):int(w*0.90)]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        result = pytesseract.image_to_string(gray, config="--psm 11")
    except Exception:
        result = ""
    _OCR_CACHE = (result, now)
    return result


def combo_keys(frame):
    """Read 2-5 isolated combo letters, ordered from left to right."""
    if frame is None or frame.size == 0:
        return []
    try:
        _setup_tesseract()
        import pytesseract
        from pytesseract import Output
        h, w = frame.shape[:2]
        crop = frame[int(h*0.15):int(h*0.90), int(w*0.10):int(w*0.90)]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        # OCR only the allowed key alphabet; data keeps each key's x-position.
        data = pytesseract.image_to_data(
            gray, config="--psm 11 -c tessedit_char_whitelist=QWERASDF",
            output_type=Output.DICT
        )
        found = []
        for i, raw in enumerate(data["text"]):
            token = raw.strip().upper()
            try:
                conf = float(data["conf"][i])
            except Exception:
                conf = -1
            if len(token) == 1 and token in "QWERASDF" and conf >= 35:
                found.append((int(data["left"][i]), int(data["top"][i]), token))
        if not 2 <= len(found) <= 5:
            return []
        # Require the letters to form one horizontal row, not scattered UI text.
        found.sort(key=lambda item: item[0])
        ys = [item[1] for item in found]
        if max(ys) - min(ys) > max(18, int(gray.shape[0] * 0.12)):
            return []
        return [item[2] for item in found]
    except Exception:
        return []

def highlighted_key(frame):
    import re
    match = re.search(r"\b([A-Z])\b", _ocr(frame).upper())
    return match.group(1) if match else None

def classify(frame):
    if frame is None or frame.size == 0:
        return "unknown", 0.0, "화면 프레임 없음"

    # Target-game classification only examines the central play area.
    h, w = frame.shape[:2]
    x1, x2 = int(w * 0.15), int(w * 0.85)
    y1, y2 = int(h * 0.15), int(h * 0.85)
    center = frame[y1:y2, x1:x2]
    targets = _target_candidates(center, 2)
    if targets:
        return "aim", 0.94, f"중앙 플레이 영역 과녁 {len(targets)}개 감지"

    keys = combo_keys(frame)
    if 2 <= len(keys) <= 5:
        return "combo", 0.91, "콤보 키 감지: " + " ".join(keys)

    text = _ocr(frame).lower()
    if any(k in text for k in ("track", "따라", "추적")):
        return "tracking", 0.82, "추적 게임 OCR"
    if any(k in text for k in ("click", "클릭", "target", "과녁")):
        return "aim", 0.80, "과녁 게임 OCR"
    if any(k in text for k in ("space", "press", "누르", "키")):
        return "skip", 0.78, "키 입력 게임 OCR"
    if any(k in text for k in ("green", "초록", "시작")):
        return "reaction", 0.76, "반응 게임 OCR"
    if any(k in text for k in ("spam", "연타")):
        return "spam", 0.75, "연타 게임 OCR"
    return "unknown", 0.0, "게임 판별 단서 부족"
