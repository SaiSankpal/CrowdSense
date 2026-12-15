class CrowdCounter:

    def count_detections(self, detections):
        """
        Number of people detected in the current frame.
        """
        return len(detections)

    def count_tracks(self, tracked_people):
        """
        Number of confirmed people currently being tracked.
        """
        return len(tracked_people)
        