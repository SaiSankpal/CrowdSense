import cv2
import numpy as np


class HeatmapGenerator:

    def __init__(self, grid_size=10):

        self.grid_size = grid_size

        self.accumulated_map = np.zeros(
            (grid_size, grid_size),
            dtype=np.float32
        )

    def generate_live(
        self,
        density_map,
        frame
    ):

        height, width = frame.shape[:2]

        normalized = cv2.normalize(
            density_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        normalized = normalized.astype(
            np.uint8
        )

        heatmap = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_JET
        )

        heatmap = cv2.resize(
            heatmap,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        return heatmap

    def update_accumulated(
        self,
        density_map
    ):

        self.accumulated_map += density_map

        return self.accumulated_map.copy()

    def generate_accumulated(
        self,
        frame
    ):

        height, width = frame.shape[:2]

        normalized = cv2.normalize(
            self.accumulated_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        normalized = normalized.astype(
            np.uint8
        )

        heatmap = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_JET
        )

        heatmap = cv2.resize(
            heatmap,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        return heatmap

    def overlay(
        self,
        frame,
        heatmap,
        frame_weight=0.7,
        heatmap_weight=0.3
    ):

        return cv2.addWeighted(
            frame,
            frame_weight,
            heatmap,
            heatmap_weight,
            0
        ) 