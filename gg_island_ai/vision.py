"""Conservative OCR-first game recognition for GG Island.

Color alone is never used to decide which mini-game is active. This prevents
orange UI decorations from triggering target clicks. Unknown/ambiguous screens
are returned as unknown and must not generate input.
"""
from __future__ import annotations

import re
from typing import Optional

import cv2
import numpy as np

# Distinctive phrases only. Generic words such as '키', '색', or '클릭' are
# deliberately excluded because they occur in unrelated UI text.
GAME_PHRASES = {
    "reaction": ("초록불", "빨간불", "반응속도", "초록 신호", "초록색이 되면"),
    "aim": ("과녁", "표적", "에임", "타깃", "타겟 맞추"),
    "tracking": ("트래킹", "움직이는 표적", "표적을 따라", "타깃을 따라", "추적 게임"),
    "skip": ("스킵키", "나타나는 키", "키를 입력", "키를 누르", "키보드 입력"),
    "color": ("글자 색", "글씨 색", "글자색", "색깔 고르", "색을 고르", "글씨의 색"),
    "spam": ("연타", "빠르게 클릭", "여러 번 클릭", "반복 클릭", "클릭 횟수"),
}


def _prepare_ocr(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    scale = 2 if max(h, w) < 1800 else 1
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    # Keep both light and dark text reasonably legible.
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 11
    )


def _ocr_text(img: np.ndarray) -> str:
    try:
        import pytesseract
        prepared = _prepare_ocr(img)
        text = pytesseract.image_to_string(
            prepared, lang="kor+eng", config="--oem 3 --psm 6"
        )
        return re.sub(r"\s+", " ", text).strip().lower()
    except Exception:
        return ""


def classify(img: np.ndarray):
    """Return (game, confidence, evidence). Never guess from color alone."""
    if img is None or not isinstance(img, np.ndarray) or img.size == 0:
        return "unknown", 0.0, "화면 이미지가 비어 있습니다."

    text = _ocr_text(img)
    if not text:
        return "unknown", 0.0, "OCR 결과 없음 — 게임 판별 및 자동 입력 보류"

    matches = {}
    for game, phrases in GAME_PHRASES.items():
        found = [phrase for phrase in phrases if phrase in text]
        if found:
            matches[game] = found

    if not matches:
        return "unknown", 0.0, f"인식 문구: {text[:180]} / 판별 근거 부족"

    # A single distinctive phrase is only a candidate. Require two separate
    # phrases before enabling automated actions.
    ranked = sorted(matches.items(), key=lambda item: len(item[1]), reverse=True)
    best_game, best_hits = ranked[0]
    if len(ranked) > 1 and len(ranked[1][1]) == len(best_hits):
        return "unknown", 0.0, f"복수 게임 후보 충돌: {matches}"
    if len(best_hits) < 2:
        return "unknown", 0.0, f"후보 {best_game}: 근거 1개뿐이라 자동 입력 보류 ({best_hits})"

    confidence = min(0.95, 0.78 + 0.06 * (len(best_hits) - 2))
    return best_game, confidence, f"OCR 근거 {best_hits} / 전체 문구: {text[:140]}"


def orange_targets(img: np.ndarray, min_area: int = 45):
    if img is None or img.size == 0:
        return []
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([5, 125, 110]), np.array([24, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    targets = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(45, int(min_area)):
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        (x, y), radius = cv2.minEnclosingCircle(contour)
        # Ignore elongated orange bars, text fragments, and tiny highlights.
        if radius >= 6 and circularity >= 0.48:
            targets.append((int(x), int(y), float(area), float(radius)))
    return sorted(targets, key=lambda target: target[2], reverse=True)


def green_signal(img: np.ndarray, min_area: int = 100):
    if img is None or img.size == 0:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([38, 95, 90]), np.array([88, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count = cv2.countNonZero(mask)
    if count < max(100, int(min_area)):
        return None
    moments = cv2.moments(mask)
    if moments["m00"] <= 0:
        return None
    return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])


def highlighted_key(img: np.ndarray) -> Optional[str]:
    try:
        import pytesseract
        data = pytesseract.image_to_data(
            _prepare_ocr(img), lang="eng",
            config="--oem 3 --psm 11", output_type=pytesseract.Output.DICT
        )
        allowed = set("QWERASDF")
        for i, raw in enumerate(data.get("text", [])):
            key = re.sub(r"[^A-Z]", "", str(raw).upper())
            try:
                confidence = float(data["conf"][i])
            except (ValueError, TypeError, KeyError):
                continue
            if len(key) == 1 and key in allowed and confidence >= 70:
                return key
    except Exception:
        return None
    return None
