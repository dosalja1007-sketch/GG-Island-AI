
import re
import cv2
import numpy as np
import sys
from pathlib import Path

def _configure_tesseract(pytesseract):
    """Use the bundled Tesseract runtime in a PyInstaller one-file build."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    bundled = base / "tesseract" / "tesseract.exe"
    if bundled.exists():
        pytesseract.pytesseract.tesseract_cmd = str(bundled)

GAME_KEYWORDS = {
    "reaction": ["초록불", "반응", "빨간불", "초록"],
    "aim": ["에임", "과녁", "타겟", "표적"],
    "tracking": ["트래킹", "추적", "따라"],
    "skip": ["스킵", "스킵키", "누르", "키"],
    "color": ["색", "헷갈림", "글자", "색깔"],
    "spam": ["연타", "10초", "클릭"]
}

def _ocr_text(img):
    try:
        import pytesseract
        _configure_tesseract(pytesseract)
        return pytesseract.image_to_string(img, lang="kor+eng").lower()
    except Exception:
        return ""

def classify(img):
    text = _ocr_text(img)
    scores = {k: sum(1 for word in words if word in text) for k, words in GAME_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    total = sum(scores.values())
    if total:
        confidence = min(0.98, 0.58 + 0.14 * scores[best])
        if scores[best] > 0:
            return best, confidence, text.strip().replace("\n", " ")[:160]

    # Conservative visual fallback: recognize strong orange target activity.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, np.array([5, 100, 100]), np.array([28, 255, 255]))
    orange_count = cv2.countNonZero(orange)
    if orange_count > max(180, img.shape[0] * img.shape[1] * 0.001):
        return "aim_or_tracking", 0.62, "orange target-like pixels"

    return "unknown", 0.0, "화면 문구 인식 실패 — OCR 없이 자동 판별할 수 없습니다."

def orange_targets(img, min_area=45):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([5, 100, 100]), np.array([28, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    targets = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        (x, y), radius = cv2.minEnclosingCircle(c)
        if radius >= 4:
            targets.append((int(x), int(y), float(area), float(radius)))
    return sorted(targets, key=lambda t: t[2], reverse=True)

def green_signal(img, min_area=100):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 70, 70]), np.array([90, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    count = cv2.countNonZero(mask)
    if count < min_area:
        return None
    moments = cv2.moments(mask)
    if moments["m00"] <= 0:
        return None
    return int(moments["m10"]/moments["m00"]), int(moments["m01"]/moments["m00"])

def highlighted_key(img):
    # OCR word boxes are only used when Tesseract is available.
    try:
        import pytesseract
        _configure_tesseract(pytesseract)
        data = pytesseract.image_to_data(img, lang="eng", output_type=pytesseract.Output.DICT)
        for i, raw in enumerate(data["text"]):
            key = re.sub(r"[^A-Z]", "", raw.upper())
            if key in list("QWERASDF") and int(data["conf"][i]) >= 45:
                return key[0]
    except Exception:
        pass
    return None
