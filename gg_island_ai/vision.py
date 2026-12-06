
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np


GAME_KEYWORDS = {
    "reaction": ["초록불", "반응", "빨간불", "초록 신호", "green light"],
    "aim": ["에임", "과녁", "타겟", "표적", "aim"],
    "tracking": ["트래킹", "추적", "따라가기", "tracking"],
    "skip": ["스킵", "스킵키", "누르세요", "키를 누", "press key"],
    "color": ["색", "헷갈림", "글자", "색깔", "color"],
    "spam": ["연타", "10초", "클릭", "빠르게 누", "spam"],
}


def _base_dir():
    return Path(
        getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])
    )


def _configure_tesseract(pytesseract):
    base = _base_dir()
    bundled = base / "tesseract" / "tesseract.exe"

    if bundled.exists():
        pytesseract.pytesseract.tesseract_cmd = str(bundled)
        tessdata = base / "tesseract"
        os.environ["TESSDATA_PREFIX"] = str(tessdata)


def _prepare_images(img):
    height, width = img.shape[:2]

    scale = 2 if max(width, height) < 1600 else 1

    if scale > 1:
        enlarged = cv2.resize(
            img,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        enlarged = img

    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)

    gray = cv2.convertScaleAbs(
        gray,
        alpha=1.35,
        beta=10,
    )

    threshold = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )[1]

    return [enlarged, gray, threshold]


def _ocr_text(img):
    try:
        import pytesseract

        _configure_tesseract(pytesseract)

        images = _prepare_images(img)
        results = []

        for prepared in images:
            try:
                text = pytesseract.image_to_string(
                    prepared,
                    lang="kor+eng",
                    config="--oem 3 --psm 11",
                )
                if text.strip():
                    results.append(text.lower())
            except Exception:
                try:
                    text = pytesseract.image_to_string(
                        prepared,
                        lang="eng",
                        config="--oem 3 --psm 11",
                    )
                    if text.strip():
                        results.append(text.lower())
                except Exception:
                    pass

        if results:
            return max(results, key=len), "OCR 정상"

        return "", "OCR 결과 없음: 화면 글자 또는 언어 데이터를 확인하세요."

    except Exception as e:
        return "", f"OCR 오류: {type(e).__name__}: {e}"


def orange_targets(img, min_area=45):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([5, 100, 100]),
        np.array([28, 255, 255]),
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    targets = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        (x, y), radius = cv2.minEnclosingCircle(contour)

        if radius < 4:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter <= 0:
            continue

        circularity = (
            4 * np.pi * area / (perimeter * perimeter)
        )

        targets.append(
            (
                int(x),
                int(y),
                float(area),
                float(radius),
                float(circularity),
            )
        )

    return sorted(
        targets,
        key=lambda item: item[2],
        reverse=True,
    )


def green_signal(img, min_area=100):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([35, 70, 70]),
        np.array([90, 255, 255]),
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((5, 5), np.uint8),
    )

    count = cv2.countNonZero(mask)

    if count < min_area:
        return None

    moments = cv2.moments(mask)

    if moments["m00"] <= 0:
        return None

    return (
        int(moments["m10"] / moments["m00"]),
        int(moments["m01"] / moments["m00"]),
    )


def _visual_classify(img):
    height, width = img.shape[:2]
    total_pixels = height * width

    # 주황색 원형 타깃 후보
    targets = orange_targets(img, min_area=45)

    valid_targets = [
        target for target in targets
        if target[4] >= 0.35
    ]

    if valid_targets:
        return (
            "aim",
            0.74,
            f"주황색 타깃 후보 {len(valid_targets)}개 감지",
        )

    # 초록색 신호 후보
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(
        hsv,
        np.array([35, 70, 90]),
        np.array([90, 255, 255]),
    )

    green_count = cv2.countNonZero(green_mask)
    green_ratio = green_count / max(1, total_pixels)

    if green_count >= 120 and 0.0003 <= green_ratio <= 0.04:
        point = green_signal(img, min_area=100)

        if point:
            return (
                "reaction",
                0.74,
                "초록색 신호 후보 감지",
            )

    return None


def classify(img):
    if img is None or img.size == 0:
        return "unknown", 0.0, "화면 이미지가 비어 있습니다."

    text, ocr_status = _ocr_text(img)

    scores = {}

    for game, words in GAME_KEYWORDS.items():
        scores[game] = sum(
            1 for word in words
            if word.lower() in text
        )

    best = max(scores, key=scores.get)
    best_score = scores[best]

    if best_score > 0:
        second_score = sorted(
            scores.values(),
            reverse=True,
        )[1]

        confidence = min(
            0.96,
            0.72 + 0.06 * (best_score - 1),
        )

        if best_score == second_score:
            confidence = min(confidence, 0.70)

        detail = (
            f"OCR: {best} / 점수 {best_score} / "
            f"인식 문구: {text.strip().replace(chr(10), ' ')[:100]}"
        )

        return best, confidence, detail

    visual_result = _visual_classify(img)

    if visual_result:
        game, confidence, detail = visual_result
        return game, confidence, detail

    return (
        "unknown",
        0.0,
        f"{ocr_status} / 화면 유형을 확정하지 못했습니다.",
    )


def highlighted_key(img):
    try:
        import pytesseract

        _configure_tesseract(pytesseract)

        for prepared in _prepare_images(img):
            try:
                data = pytesseract.image_to_data(
                    prepared,
                    lang="eng",
                    config="--oem 3 --psm 11",
                    output_type=pytesseract.Output.DICT,
                )

                for i, raw in enumerate(data["text"]):
                    key = re.sub(
                        r"[^A-Z]",
                        "",
                        raw.upper(),
                    )

                    try:
                        confidence = float(data["conf"][i])
                    except (ValueError, TypeError):
                        continue

                    if key in list("QWERASDF") and confidence >= 45:
                        return key[0]

            except Exception:
                continue

    except Exception:
        return None

    return None
