# boxmot/boxmot/addons/visual/telemetry_hud.py
"""
Telemetry and HUD visual overlays for the Vehicle Tracking Pipeline.
Renders lane boundaries, risk-color-coded vehicle badges, and a telemetry dashboard.
"""

import cv2
import numpy as np

# Risk color palette (BGR)
COLOR_LOW_RISK = (50, 205, 50)       # Emerald Green
COLOR_MED_RISK = (0, 215, 255)       # Amber / Yellow
COLOR_HIGH_RISK = (34, 34, 238)      # Crimson Red
COLOR_DEFAULT = (200, 200, 200)      # Light Gray
COLOR_PANEL_BG = (22, 22, 26)        # Dark Charcoal Slate
COLOR_CYAN = (240, 200, 0)           # Tech Cyan-ish Blue in BGR


def get_risk_color(risk_level):
    """Return BGR color tuple for a given risk level."""
    if risk_level == "HIGH":
        return COLOR_HIGH_RISK
    elif risk_level == "MEDIUM":
        return COLOR_MED_RISK
    elif risk_level == "LOW":
        return COLOR_LOW_RISK
    return COLOR_DEFAULT


def draw_lane_guides(img, num_lanes=3):
    """
    Draw subtle, semi-transparent vertical lane guides and lane labels.
    """
    h, w = img.shape[:2]
    if num_lanes <= 1 or w <= 0:
        return img

    overlay = img.copy()
    lane_w = w / num_lanes

    # Draw dashed lane divider lines
    for i in range(1, num_lanes):
        x = int(i * lane_w)
        # Dashed line
        dash_len = 15
        gap_len = 10
        y = 50
        while y < h:
            y_end = min(y + dash_len, h)
            cv2.line(overlay, (x, y), (x, y_end), (255, 255, 255), 1, cv2.LINE_AA)
            y += dash_len + gap_len

    # Add lane headers near top
    for i in range(num_lanes):
        cx = int((i + 0.5) * lane_w)
        text = f"LANE {i + 1}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        thick = 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        # Background pill for label
        rx1, ry1 = cx - tw // 2 - 6, 8
        rx2, ry2 = cx + tw // 2 + 6, 8 + th + 6
        cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (30, 30, 35), -1)
        cv2.putText(
            overlay,
            text,
            (cx - tw // 2, 8 + th + 1),
            font,
            scale,
            (180, 220, 255),
            thick,
            cv2.LINE_AA
        )

    # Blend overlay with original image (35% opacity)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    return img


def draw_vehicle_badges(img, vehicle_states):
    """
    Draw color-coded bounding boxes and informative status badges for vehicles.

    Args:
        img: np.ndarray BGR image
        vehicle_states: dict of track_id -> {
            'bbox': (x1, y1, x2, y2),
            'lane': int,
            'speed': float,
            'behavior': str,
            'risk_level': str,
            'advisory': str,
            'is_jump': bool
        }
    """
    h_img, w_img = img.shape[:2]

    for tid, info in vehicle_states.items():
        x1, y1, x2, y2 = info["bbox"]
        risk = info.get("risk_level", "LOW")
        color = get_risk_color(risk)
        lane = info.get("lane", 0) + 1  # 1-indexed for display
        speed = info.get("speed", 0.0)
        behavior = info.get("behavior", "KEEP_LANE")
        is_jump = info.get("is_jump", False)

        # Draw risk-coded outer bounding box
        box_thickness = 3 if risk == "HIGH" else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thickness, cv2.LINE_AA)

        # Draw corner accents for high tech look
        corner_len = min(12, (x2 - x1) // 4, (y2 - y1) // 4)
        if corner_len > 2:
            cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, 3, cv2.LINE_AA)
            cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, 3, cv2.LINE_AA)
            cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, 3, cv2.LINE_AA)
            cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, 3, cv2.LINE_AA)

        # Badge text: ID | Lane | Risk
        badge_text = f"ID:{tid} | L{lane} | {risk}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(badge_text, font, font_scale, thickness)

        # Badge rectangle coordinates
        by1 = max(0, y1 - th - 10)
        by2 = max(th + 10, y1)
        bx1 = x1
        bx2 = x1 + tw + 10

        # Draw dark badge background with colored border
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (20, 20, 25), -1)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), color, 1, cv2.LINE_AA)

        # Text inside badge
        cv2.putText(
            img,
            badge_text,
            (bx1 + 5, by2 - 5),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

        # If lane jump violation detected, draw alert tag
        if is_jump:
            jump_text = "LANE JUMP !"
            (jtw, jth), _ = cv2.getTextSize(jump_text, font, 0.45, 1)
            jby1 = max(0, by1 - jth - 8)
            jby2 = by1
            cv2.rectangle(img, (bx1, jby1), (bx1 + jtw + 8, jby2), (0, 0, 220), -1)
            cv2.putText(
                img,
                jump_text,
                (bx1 + 4, jby2 - 4),
                font,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    return img


def draw_telemetry_panel(img, frame_idx, active_count, occluded_ids, high_risk_count):
    """
    Renders a semi-transparent HUD telemetry dashboard in the top-right corner.
    """
    h, w = img.shape[:2]
    panel_w = 260
    panel_h = 135
    margin = 15

    x1 = w - panel_w - margin
    y1 = margin
    x2 = w - margin
    y2 = margin + panel_h

    # Create semi-transparent dark slate backdrop
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_PANEL_BG, -1)
    # Blend overlay with original (75% opacity)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)

    # Accent top border (Cyan / Blue)
    cv2.line(img, (x1, y1), (x2, y1), (255, 180, 0), 2, cv2.LINE_AA)
    # Subtle side and bottom borders
    cv2.rectangle(img, (x1, y1), (x2, y2), (80, 80, 90), 1, cv2.LINE_AA)

    # Header
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        img,
        "TRAFFIC TELEMETRY",
        (x1 + 12, y1 + 22),
        font,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    # Live pulsing indicator dot
    cv2.circle(img, (x2 - 18, y1 + 18), 4, (50, 220, 50), -1, cv2.LINE_AA)

    # Divider line
    cv2.line(img, (x1 + 10, y1 + 30), (x2 - 10, y1 + 30), (60, 60, 70), 1)

    # Row 1: Frame & Active Count
    row1_y = y1 + 52
    cv2.putText(
        img,
        f"Frame: #{frame_idx}",
        (x1 + 14, row1_y),
        font,
        0.42,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"Active: {active_count}",
        (x1 + 140, row1_y),
        font,
        0.42,
        (100, 230, 255),
        1,
        cv2.LINE_AA,
    )

    # Row 2: Occluded Vehicles
    row2_y = y1 + 76
    occ_str = ", ".join(map(str, sorted(occluded_ids)[:4])) if occluded_ids else "None"
    if len(occluded_ids) > 4:
        occ_str += f" +{len(occluded_ids) - 4}"

    cv2.putText(
        img,
        f"Occluded ({len(occluded_ids)}):",
        (x1 + 14, row2_y),
        font,
        0.42,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    occ_color = (0, 165, 255) if occluded_ids else (150, 150, 150)
    cv2.putText(
        img,
        f"[{occ_str}]",
        (x1 + 130, row2_y),
        font,
        0.40,
        occ_color,
        1,
        cv2.LINE_AA,
    )

    # Row 3: Risk Level Warning
    row3_y = y1 + 102
    risk_color = (40, 40, 240) if high_risk_count > 0 else (50, 205, 50)
    risk_msg = f"{high_risk_count} High Risk" if high_risk_count > 0 else "All Normal"
    cv2.putText(
        img,
        f"Safety Alert:",
        (x1 + 14, row3_y),
        font,
        0.42,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        risk_msg,
        (x1 + 120, row3_y),
        font,
        0.44,
        risk_color,
        1,
        cv2.LINE_AA,
    )

    # Bottom status bar
    row4_y = y1 + 124
    cv2.putText(
        img,
        "System: Active | OC-SORT + Addons",
        (x1 + 14, row4_y),
        font,
        0.33,
        (130, 140, 150),
        1,
        cv2.LINE_AA,
    )

    return img
