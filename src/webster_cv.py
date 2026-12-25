"""YOLOv8 + BYTETracker vehicle flow extractor and 4-leg Webster signal timing optimizer."""

from __future__ import annotations

import argparse
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

VEHICLE_CLASSES: Dict[int, str] = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def process_approach(
    video_path: str,
    model: YOLO,
    sat_headway_threshold: float = 2.0,
    min_sat_vehicles: int = 5,
) -> Tuple[float, Optional[float], int]:
    """Track vehicles crossing frame midpoint and compute normal (q) and saturation (s) flows."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_y = height // 2

    frame_index = 0
    counted_ids = set()
    previous_positions: Dict[int, int] = {}
    crossing_frames = []
    vehicle_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_index += 1

        results = model.track(frame, persist=True, verbose=False, tracker="bytetrack.yaml")
        if not results or results[0].boxes is None or results[0].boxes.id is None:
            continue

        boxes = results[0].boxes.xyxy
        ids = results[0].boxes.id
        classes = results[0].boxes.cls

        for box, track_id, cls in zip(boxes, ids, classes):
            cls_id = int(cls)
            tid = int(track_id)
            if cls_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box)
            center_y = (y1 + y2) // 2
            prev_y = previous_positions.get(tid)

            if prev_y is not None and prev_y < line_y <= center_y and tid not in counted_ids:
                counted_ids.add(tid)
                vehicle_count += 1
                crossing_frames.append(frame_index)

            previous_positions[tid] = center_y

    cap.release()

    duration_hours = max((total_frames / fps) / 3600.0, 1e-6)
    normal_flow = vehicle_count / duration_hours

    saturation_flow: Optional[float] = None
    if len(crossing_frames) >= 2:
        headways = np.diff(crossing_frames) / fps
        sat_headways = headways[headways <= sat_headway_threshold]
        if len(sat_headways) >= min_sat_vehicles:
            avg_headway = float(np.mean(sat_headways))
            saturation_flow = 3600.0 / max(avg_headway, 0.1)

    return normal_flow, saturation_flow, vehicle_count


def compute_webster_timings(
    flows: Dict[str, Dict[str, float]],
    lost_time_per_phase: float = 2.0,
    yellow_time: float = 3.0,
) -> Tuple[pd.DataFrame, float, str]:
    """Compute Webster cycle length C and green/red phase splits across 4 approaches."""
    approaches = ["North", "South", "East", "West"]
    y_vals = {}
    for app in approaches:
        q = float(flows[app]["q"])
        s = float(flows[app]["s"] or 1800.0)
        y_vals[app] = q / max(s, 1.0)

    y_sum_real = sum(y_vals.values())
    lost_total = lost_time_per_phase * len(approaches)

    if y_sum_real <= 0:
        raise ValueError("Total flow ratio Y_SUM is 0 — no vehicles detected across approaches.")

    if y_sum_real >= 1.0:
        scale = 0.9 / y_sum_real
        y_scaled = {k: v * scale for k, v in y_vals.items()}
        y_sum = 0.9
        status = "OVERSATURATED (Scaled to 0.9)"
    else:
        y_scaled = dict(y_vals)
        y_sum = y_sum_real
        status = "UNDERSATURATED"

    cycle_len = (1.5 * lost_total + 5.0) / (1.0 - y_sum)
    g_effective = cycle_len - lost_total

    rows = []
    for app in approaches:
        g_time = (y_scaled[app] / y_sum) * g_effective
        rows.append(
            {
                "Approach": app,
                "Normal_Flow_q": round(flows[app]["q"], 2),
                "Saturation_Flow_s": round(flows[app]["s"] or 1800.0, 2),
                "Flow_Ratio_Y": round(y_vals[app], 4),
                "Green_Time_s": round(g_time, 2),
                "Yellow_Time_s": yellow_time,
                "Red_Time_s": round(cycle_len - g_time - yellow_time, 2),
                "Cycle_Length_s": round(cycle_len, 2),
                "Y_SUM": round(y_sum_real, 4),
                "Lost_Time_L": lost_total,
                "Intersection_Status": status,
            }
        )

    return pd.DataFrame(rows), round(cycle_len, 2), status


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8 + BYTETracker 4-Leg Webster Timing Calculator")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--north", required=True)
    parser.add_argument("--south", required=True)
    parser.add_argument("--east", required=True)
    parser.add_argument("--west", required=True)
    parser.add_argument("--output", default="webster_4leg_results.xlsx")
    args = parser.parse_args()

    model = YOLO(args.weights)
    video_map = {"North": args.north, "South": args.south, "East": args.east, "West": args.west}
    flows: Dict[str, Dict[str, float]] = {}

    for approach, path in video_map.items():
        q, s, count = process_approach(path, model)
        flows[approach] = {"q": q, "s": s if s else 1800.0}
        print(f"{approach}: count={count}, q={q:.2f} veh/hr, s={flows[approach]['s']:.2f} veh/hr")

    df, cycle_len, status = compute_webster_timings(flows)
    df.to_excel(args.output, index=False)
    print(f"\nCycle={cycle_len}s | Status={status} | Saved -> {args.output}")
    print(df[["Approach", "Green_Time_s", "Yellow_Time_s", "Red_Time_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
