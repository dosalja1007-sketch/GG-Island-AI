import os
import time
import cv2
import numpy as np

_TESSERACT_READY = False
_OCR_CACHE = ("", 0.0)

def _setup_tesseract():
    global _TESSERACT_READY
    if _TESSERACT_READY:
        return
    try:
        import pytesseract
        candidates = [
            os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Tesseract-OCR", "tesseract.exe"),
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for path in candidates:
            if os.path.isfile(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break
    except Exception:
        pass
    _TESSERACT_READY = True

def _target_candidates(frame, min_area=5):
    """Return [(x, y, radius, score)] using yellow centers constrained by nearby red ring pixels."""
    if frame is None or not hasattr(frame, "shape") or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Red ring wraps around hue 0/180; yellow center is detected separately.
    red1 = cv2.inRange(hsv, np.array([0, 65, 65]), np.array([13, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([167, 65, 65]), np.array([180, 255, 255]))
    red = cv2.bitwise_or(red1, red2)
    yellow = cv2.inRange(hsv, np.array([15, 65, 90]), np.array([42, 255, 255]))

    # A very light blur suppresses single-pixel noise without erasing tiny targets.
    yellow = cv2.medianBlur(yellow, 3) if min(h, w) >= 3 else yellow
    count, labels, stats, cents = cv2.connectedComponentsWithStats(yellow, 8)
    found = []
    frame_min = max(3.0, min(h, w) * 0.0015)
    frame_max = max(frame_min + 2.0, min(h, w) * 0.12)

    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < max(2, int(min_area)):
            continue
        x0 = int(stats[i, cv2.CC_STAT_LEFT])
        y0 = int(stats[i, cv2.CC_STAT_TOP])
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = cents[i]
        radius = max(ww, hh) * 0.5

        if radius < frame_min or radius > frame_max:
            continue

        # Require red pixels around the yellow center, but use a forgiving
        # expanded box so antialiasing and very small targets still pass.
        pad = max(2, int(radius * 1.8))
        xa, ya = max(0, x0-pad), max(0, y0-pad)
        xb, yb = min(w, x0+ww+pad), min(h, y0+hh+pad)
        red_crop = red[ya:yb, xa:xb]
        red_pixels = cv2.countNonZero(red_crop)
        if red_pixels < max(2, int(area * 0.10)):
            continue

        # Prefer the actual yellow center centroid, not the red ring bounding-box center.
        found.append((int(round(cx)), int(round(cy)), float(radius), float(area)))
    return found

def red_yellow_targets(frame, min_area=5):
    return _target_candidates(frame, min_area)

def orange_targets(frame, min_area=5):
    # Backward-compatible function name used by the original main.py.
    return _target_candidates(frame, min_area)

def green_signal(frame, min_area=30):
    if frame is None or frame.size == 0:
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 70, 70]), np.array([90, 255, 255]))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out.append((int(centers[i][0]), int(centers[i][1]), int(stats[i, cv2.CC_STAT_AREA])))
    return out

def highlighted_key(frame):
    text, _ = _ocr(frame)
    import re
    m = re.search(r"\b([A-Z])\b", text.upper())
    return m.group(1) if m else None

def _ocr(frame):
    global _OCR_CACHE
    now = time.monotonic()
    if now - _OCR_CACHE[1] < 0.65:
        return _OCR_CACHE[0], _OCR_CACHE[1]
    try:
        _setup_tesseract()
        import pytesseract
        h, w = frame.shape[:2]
        crop = frame[int(h*0.15):int(h*0.90), int(w*0.10):int(w*0.90)]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        text = pytesseract.image_to_string(gray, config="--psm 11")
    except Exception:
        text = ""
    _OCR_CACHE = (text, now)
    return text, now

def classify(frame):
    if frame is None or frame.size == 0:
        return "unknown", 0.0, "화면 프레임 없음"
    targets = _target_candidates(frame, 5)
    if targets:
        return "aim", 0.94, f"노랑 중심 과녁 {len(targets)}개 감지"
    text, _ = _ocr(frame)
    t = text.lower()
    if any(k in t for k in ("track", "따라", "추적")):
        return "tracking", 0.82, "추적 게임 OCR"
    if any(k in t for k in ("click", "클릭", "target", "과녁")):
        return "aim", 0.80, "과녁 게임 OCR"
    if any(k in t for k in ("space", "press", "누르", "키")):
        return "skip", 0.78, "키 입력 게임 OCR"
    if any(k in t for k in ("green", "초록", "시작")):
        return "reaction", 0.76, "반응 게임 OCR"
    if any(k in t for k in ("click rapidly", "spam", "연타")):
        return "spam", 0.75, "연타 게임 OCR"
    return "unknown", 0.0, "게임 판별 단서 부족"
