from collections import defaultdict
from deep_sort_realtime.deepsort_tracker import DeepSort


class MovementTracker:

    def __init__(self, max_age=30, max_path_length=30):

        self.tracker = DeepSort(
            max_age=max_age
        )

        self.paths = defaultdict(list)

        self.max_path_length = max_path_length

    def update(self, detections, frame):

        tracks = self.tracker.update_tracks(
            detections,
            frame=frame
        )

        tracked_people = []

        for track in tracks:

            if not track.is_confirmed():
                continue

            track_id = track.track_id

            x1, y1, x2, y2 = map(
                int,
                track.to_ltrb()
            )

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            center = (
                center_x,
                center_y
            )

            self.paths[track_id].append(center)

            if len(self.paths[track_id]) > self.max_path_length:
                self.paths[track_id].pop(0)

            tracked_people.append(
                {
                    "id": track_id,
                    "bbox": (x1, y1, x2, y2),
                    "center": center,
                    "path": list(self.paths[track_id])
                }
            )

        return tracked_people