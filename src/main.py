import os
import cv2

from detector import HumanDetector
from counter import CrowdCounter
from tracker import MovementTracker
from movement import MovementAnalyzer
from density import DensityAnalyzer
from heatmap import HeatmapGenerator
from analytics import AnalyticsManager


INPUT_VIDEO = "data/crowd_sense.mp4"
OUTPUT_VIDEO = "outputs/crowd_analysis.mp4"

MODEL_PATH = "models/yolov8n.pt"

WIDTH = 640
HEIGHT = 360

GRID_SIZE = 10


def main():

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    # ----------------------------------
    # INITIALIZE COMPONENTS
    # ----------------------------------

    detector = HumanDetector(
        model_path=MODEL_PATH,
        confidence=0.4
    )

    counter = CrowdCounter()

    tracker = MovementTracker(
        max_age=30,
        max_path_length=30
    )

    movement = MovementAnalyzer()

    density = DensityAnalyzer(
        grid_size=GRID_SIZE
    )

    heatmap = HeatmapGenerator(
        grid_size=GRID_SIZE
    )

    analytics = AnalyticsManager()

    # ----------------------------------
    # OPEN VIDEO
    # ----------------------------------

    cap = cv2.VideoCapture(
        INPUT_VIDEO
    )

    if not cap.isOpened():

        print(
            f"ERROR: Could not open {INPUT_VIDEO}"
        )

        return

    original_fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if original_fps <= 0:
        original_fps = 10

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        original_fps,
        (WIDTH, HEIGHT)
    )

    frame_number = 0

    # ----------------------------------
    # PROCESS VIDEO
    # ----------------------------------

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        frame = cv2.resize(
            frame,
            (WIDTH, HEIGHT)
        )

        # --------------------------------
        # 1. HUMAN DETECTION
        # --------------------------------

        detections = detector.detect(
            frame
        )

        # --------------------------------
        # 2. PEOPLE COUNT
        # --------------------------------

        detection_count = counter.count_detections(
            detections
        )

        # --------------------------------
        # 3. MOVEMENT TRACKING
        # --------------------------------

        tracked_people = tracker.update(
            detections,
            frame
        )

        tracked_count = counter.count_tracks(
            tracked_people
        )

        # --------------------------------
        # 4. MOVEMENT ANALYSIS
        # --------------------------------

        movement_data = movement.analyze(
            tracked_people,
            original_fps
        )

        # --------------------------------
        # 5. DENSITY ANALYSIS
        # --------------------------------

        density_map = density.calculate_density(
            frame,
            tracked_people
        )

        density_level = density.get_density_level(
            density_map
        )

        hotspot, hotspot_density = density.get_hotspot(
            density_map
        )

        # --------------------------------
        # 6. LIVE HEATMAP
        # --------------------------------

        live_heatmap = heatmap.generate_live(
            density_map,
            frame
        )

        # --------------------------------
        # 7. ACCUMULATED HEATMAP
        # --------------------------------

        heatmap.update_accumulated(
            density_map
        )

        # --------------------------------
        # 8. OVERLAY
        # --------------------------------

        output_frame = heatmap.overlay(
            frame,
            live_heatmap
        )

        # --------------------------------
        # 9. DRAW TRACKED PEOPLE
        # --------------------------------

        for person in movement_data:

            x1, y1, x2, y2 = person["bbox"]

            track_id = person["id"]

            speed = person["speed"]

            direction = person["direction"]

            # Bounding box
            cv2.rectangle(
                output_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # ID
            cv2.putText(
                output_frame,
                f"ID: {track_id}",
                (x1, max(y1 - 25, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

            # Speed
            cv2.putText(
                output_frame,
                f"Speed: {speed:.1f}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 0),
                1
            )

            # Movement path
            path = person["path"]

            for i in range(
                1,
                len(path)
            ):

                cv2.line(
                    output_frame,
                    path[i - 1],
                    path[i],
                    (255, 0, 0),
                    2
                )

        # --------------------------------
        # 10. DISPLAY STATISTICS
        # --------------------------------

        cv2.putText(
            output_frame,
            f"Detected: {detection_count}",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output_frame,
            f"Tracked: {tracked_count}",
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            output_frame,
            f"Density: {density_level}",
            (15, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # --------------------------------
        # 11. ANALYTICS RECORD
        # --------------------------------

        timestamp = frame_number / original_fps

        analytics.add_record(
            frame_number=frame_number,
            timestamp=round(timestamp, 2),
            detection_count=detection_count,
            tracked_count=tracked_count,
            density_level=density_level,
            hotspot=hotspot,
            hotspot_density=hotspot_density
        )

        # --------------------------------
        # 12. SAVE FRAME
        # --------------------------------

        out.write(
            output_frame
        )

    # ----------------------------------
    # CLEANUP
    # ----------------------------------

    cap.release()
    out.release()

    analytics.save_csv(
        "outputs/crowd_analytics.csv"
    )

    print("\nProcessing completed.")
    print(
        f"Video: {OUTPUT_VIDEO}"
    )
    print(
        "Analytics: outputs/crowd_analytics.csv"
    )


if __name__ == "__main__":
    main()