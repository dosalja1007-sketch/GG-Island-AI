
# -*- coding: utf-8 -*-
"""GG Island AI - Screen Recognition and OCR"""

import os
import shutil
from pathlib import Path

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:
    pytesseract = None


# ==================================================
# TESSERACT 자동 경로 설정
# ==================================================

def setup_tesseract():
    if pytesseract is None:
        return False

    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        str(Path.home() / "AppData/Local/Tesseract-OCR/tesseract.exe"),
    ]

    found = shutil.which("tesseract")

    if found:
        candidates.insert(0, found)

    for path in candidates:
        if os.path.isfile(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return True

    return False


TESSERACT_READY = setup_tesseract()


# ==================================================
# OCR 화면 글자 읽기
# ==================================================

def read_screen_text(frame):
    if pytesseract is None or not TESSERACT_READY:
        return ""

    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        enlarged = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(enlarged)

        try:
            text = pytesseract.image_to_string(
                enhanced,
                lang="kor+eng",
                config="--psm 11"
            )
        except Exception:
            text = pytesseract.image_to_string(
                enhanced,
                lang="eng",
                config="--psm 11"
            )

        return text.lower().strip()

    except Exception:
        return ""


# ==================================================
# 게임 종류 판별
# ==================================================

GAME_WORDS = {
    "reaction": [
        "반응", "초록색", "신호",
        "green signal", "reaction", "반응속도"
    ],

    "aim": [
        "과녁", "표적", "조준",
        "target", "aim", "맞추기"
    ],

    "tracking": [
        "따라가기", "추적", "움직이는",
        "tracking", "follow"
    ],

    "skip": [
        "키보드", "키를 누르", "누르세요",
        "keyboard", "press key"
    ],

    "spam": [
        "연속 클릭", "빠르게 클릭",
        "클릭하세요", "spam", "click rapidly"
    ],

    "color": [
        "색깔", "색상", "글자 색",
        "color", "colour"
    ],
}


def classify(frame):
    text = read_screen_text(frame)

    # 빨간색 테두리 + 노란색 중앙 과녁 우선 확인
    targets = red_yellow_targets(frame)

    if len(targets) >= 1:
        return (
            "aim",
            0.82,
            f"빨간색/노란색 과녁 시각 감지: {len(targets)}개"
        )

    if not text:
        return (
            "unknown",
            0.0,
            "OCR 결과 없음 — 게임 판별 및 자동 입력 보류"
        )

    scores = {}

    for game, words in GAME_WORDS.items():
        matched = [
            word for word in words
            if word.lower() in text
        ]

        scores[game] = len(matched)

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_game, best_score = ranked[0]

    if best_score < 2:
        return (
            "unknown",
            0.0,
            "게임 판별 단서 부족: " + text[:100]
        )

    if len(ranked) > 1 and best_score == ranked[1][1]:
        return (
            "unknown",
            0.0,
            "게임 판별이 모호함: " + text[:100]
        )

    confidence = min(0.95, 0.78 + best_score * 0.04)

    return (
        best_game,
        confidence,
        f"OCR 판별: {best_game} / {text[:100]}"
    )


# ==================================================
# 빨간색 테두리 + 노란색 중앙 과녁 탐색
# ==================================================

def red_yellow_targets(frame, min_area=65):
    if frame is None or frame.size == 0:
        return []

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    # 빨간색 범위 1
    red1 = cv2.inRange(
        hsv,
        np.array([0, 90, 70]),
        np.array([12, 255, 255])
    )

    # 빨간색 범위 2
    red2 = cv2.inRange(
        hsv,
        np.array([168, 90, 70]),
        np.array([180, 255, 255])
    )

    red_mask = cv2.bitwise_or(red1, red2)

    # 노란색 중앙 범위
    yellow_mask = cv2.inRange(
        hsv,
        np.array([18, 80, 80]),
        np.array([42, 255, 255])
    )

    kernel = np.ones((3, 3), np.uint8)

    red_mask = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    targets = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:
            continue

        circularity = (
            4.0 * np.pi * area /
            (perimeter * perimeter)
        )

        if circularity < 0.45:
            continue

        (x, y), radius = cv2.minEnclosingCircle(
            contour
        )

        if radius < 5 or radius > 100:
            continue

        cx = int(x)
        cy = int(y)

        # 중앙 노란색 검사 영역
        inner_radius = max(
            2,
            int(radius * 0.40)
        )

        y1 = max(0, cy - inner_radius)
        y2 = min(frame.shape[0], cy + inner_radius + 1)

        x1 = max(0, cx - inner_radius)
        x2 = min(frame.shape[1], cx + inner_radius + 1)

        yellow_crop = yellow_mask[y1:y2, x1:x2]

        if yellow_crop.size == 0:
            continue

        yy, xx = np.ogrid[
            :yellow_crop.shape[0],
            :yellow_crop.shape[1]
        ]

        center_x = cx - x1
        center_y = cy - y1

        center_circle = (
            (xx - center_x) ** 2 +
            (yy - center_y) ** 2
        ) <= inner_radius ** 2

        total_pixels = np.count_nonzero(center_circle)

        if total_pixels == 0:
            continue

        yellow_pixels = np.count_nonzero(
            (yellow_crop > 0) & center_circle
        )

        yellow_ratio = yellow_pixels / total_pixels

        # 중앙 노란색이 충분하지 않으면 제외
        if yellow_ratio < 0.25:
            continue

        targets.append((
            cx,
            cy,
            int(radius)
        ))

    return targets


# 기존 자동화 코드와의 호환성 유지
def orange_targets(frame, min_area=65):
    return red_yellow_targets(
        frame,
        min_area=min_area
    )


# ==================================================
# 초록색 신호 탐색
# ==================================================

def green_signal(frame, min_area=120):
    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    lower = np.array([40, 80, 80])
    upper = np.array([90, 255, 255])

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    signals = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        moments = cv2.moments(contour)

        if moments["m00"] == 0:
            continue

        x = int(
            moments["m10"] / moments["m00"]
        )

        y = int(
            moments["m01"] / moments["m00"]
        )

        signals.append((
            x,
            y,
            int(area)
        ))

    return signals


# ==================================================
# 화면에 표시된 키 인식
# ==================================================

def highlighted_key(frame):
    if pytesseract is None or not TESSERACT_READY:
        return None

    try:
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        data = pytesseract.image_to_data(
            gray,
            lang="eng",
            config="--psm 11",
            output_type=pytesseract.Output.DICT
        )

        valid_keys = {
            "Q", "W", "E", "R",
            "A", "S", "D", "F"
        }

        for i, word in enumerate(data["text"]):
            word = word.strip().upper()

            try:
                confidence = float(data["conf"][i])
            except Exception:
                continue

            if word in valid_keys and confidence >= 70:
                x = data["left"][i]
                y = data["top"][i]
                w = data["width"][i]
                h = data["height"][i]

                return (
                    word,
                    x + w // 2,
                    y + h // 2
                )

    except Exception:
        return None

    return None
