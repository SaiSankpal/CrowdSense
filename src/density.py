import numpy as np


class DensityAnalyzer:

    def __init__(self, grid_size=10):

        self.grid_size = grid_size

    def calculate_density(
        self,
        frame,
        tracked_people
    ):

        height, width = frame.shape[:2]

        density_map = np.zeros(
            (self.grid_size, self.grid_size),
            dtype=np.float32
        )

        cell_height = height / self.grid_size
        cell_width = width / self.grid_size

        for person in tracked_people:

            center_x, center_y = person["center"]

            grid_x = int(
                center_x / cell_width
            )

            grid_y = int(
                center_y / cell_height
            )

            grid_x = min(
                max(grid_x, 0),
                self.grid_size - 1
            )

            grid_y = min(
                max(grid_y, 0),
                self.grid_size - 1
            )

            density_map[
                grid_y,
                grid_x
            ] += 1

        return density_map

    def get_density_level(self, density_map):

        maximum_density = np.max(
            density_map
        )

        if maximum_density <= 2:
            return "LOW"

        elif maximum_density <= 5:
            return "MEDIUM"

        else:
            return "HIGH"

    def get_hotspot(self, density_map):

        max_value = np.max(
            density_map
        )

        if max_value == 0:
            return None, 0

        y, x = np.unravel_index(
            np.argmax(density_map),
            density_map.shape
        )

        return (x, y), int(max_value)