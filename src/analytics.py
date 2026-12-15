import pandas as pd


class AnalyticsManager:

    def __init__(self):

        self.records = []

    def add_record(
        self,
        frame_number,
        timestamp,
        detection_count,
        tracked_count,
        density_level,
        hotspot,
        hotspot_density
    ):

        if hotspot is None:
            hotspot_x = None
            hotspot_y = None

        else:
            hotspot_x, hotspot_y = hotspot

        self.records.append(
            {
                "frame": frame_number,
                "timestamp": timestamp,
                "detected_people": detection_count,
                "tracked_people": tracked_count,
                "density_level": density_level,
                "hotspot_x": hotspot_x,
                "hotspot_y": hotspot_y,
                "hotspot_density": hotspot_density
            } 
        )

    def save_csv(self, path):

        dataframe = pd.DataFrame(
            self.records
        )

        dataframe.to_csv(
            path,
            index=False
        )

        return dataframe