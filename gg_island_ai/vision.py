# -*- coding: utf-8 -*-
import cv2
import numpy as np

CANVAS_REGION = (0.256, 0.382, 0.488, 0.460)
SKILL_REGION = (0.340, 0.520, 0.320, 0.140)


def _crop_ratio(frame, rect):
    h, w = frame.shape[:2]
    x1 = int(w * rect[0])
    y1 = int(h * rect[1])
    x2 = int(w * (rect[0] + rect[2]))
    y2 = int(h * (rect[1] + rect[3]))
    return frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]


def find_skill_boxes(roi_bgr):
    """스킬키 영역에서 짙은 테두리의 키캡 사각형(2~5개)을 X좌표 순으로 검출"""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    _, dark_mask = cv2.threshold(gray, 75, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_roi, _ = gray.shape
    min_side = int(h_roi * 0.42)
    max_side = int(h_roi * 0.92)

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if min_side <= w <= max_side and min_side <= h <= max_side:
            aspect = w / float(h)
            if 0.80 <= aspect <= 1.25:
                boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])
    return boxes


def is_yellow_box(box_bgr) -> bool:
    """키캡 내부가 노란색(현재 입력 대상)인지 판별"""
    hsv = cv2.cvtColor(box_bgr, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv, np.array([15, 95, 160]), np.array([35, 255, 255]))
    ratio = cv2.countNonZero(yellow_mask) / max(1, box_bgr.shape[0] * box_bgr.shape[1])
    return ratio >= 0.25


def detect_skill_combo(frame, region=SKILL_REGION):
    """스킬키 미니게임 판별 (2~5개 키캡 + 첫 칸 노란색 강조 확인)"""
    roi = _crop_ratio(frame, region)
    if roi.size == 0:
        return 0.0, ""

    boxes = find_skill_boxes(roi)
    if 2 <= len(boxes) <= 5:
        fx, fy, fw, fh = boxes[0]
        if is_yellow_box(roi[fy:fy + fh, fx:fx + fw]):
            return 0.96, f"스킬키 활성 감지 ({len(boxes)}칸 · 입력 대기)"
        return 0.80, f"스킬키 UI 감지 ({len(boxes)}칸 · 전환 중)"
    return 0.0, ""


def detect_green_light(frame, region=CANVAS_REGION):
    """초록불 미니게임 판별 (게임 캔버스 전체 크기 기준)"""
    roi = _crop_ratio(frame, region)
    if roi.size == 0:
        return 0.0, ""

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, np.array([38, 110, 110]), np.array([82, 255, 255]))
    red_mask1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([10, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([170, 110, 110]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)

    total = max(1, roi.shape[0] * roi.shape[1])
    g_ratio = cv2.countNonZero(green_mask) / total
    r_ratio = cv2.countNonZero(red_mask) / total

    # 캔버스 전체의 40% 이상이 초록색/빨간색으로 채워진 경우에만 초록불 게임으로 판별
    if g_ratio >= 0.40:
        return 0.95, f"초록불 점등 (비율: {g_ratio:.2f}) -> 좌클릭"
    if r_ratio >= 0.40:
        return 0.85, f"초록불 대기 중 (빨간불 비율: {r_ratio:.2f})"
    return 0.0, ""


def detect_target_game(frame, region=CANVAS_REGION):
    """기존 에임 과녁 맞추기 게임 판별 (게임 캔버스 내부 표적 검출)"""
    roi = _crop_ratio(frame, region)
    if roi.size == 0:
        return 0.0, ""

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 픽셀 과녁의 붉은색/주황색 링 검출
    red_mask1 = cv2.inRange(hsv, np.array([0,
