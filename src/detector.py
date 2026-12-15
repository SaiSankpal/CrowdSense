from ultralytics import YOLO


class HumanDetector:

    def __init__(self, model_path="models/yolov8n.pt", confidence=0.4):
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame):

        results = self.model(
            frame,
            conf=self.confidence,
            verbose=False
        )

        detections = []

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])

                # YOLO COCO class 0 = person
                if class_id != 0:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                confidence = float(box.conf[0])

                width = x2 - x1
                height = y2 - y1

                detections.append(
                    (
                        [x1, y1, width, height],
                        confidence,
                        "person"
                    )
                )

        return detections