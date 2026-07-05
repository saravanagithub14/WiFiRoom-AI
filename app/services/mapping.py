import numpy as np


class MappingEngine:
    def build_room_map(self, room_id: str, points: list[tuple[float, float, float]], width: int = 24, height: int = 16) -> dict:
        grid = np.zeros((height, width), dtype=float)
        for x, y, confidence in points:
            gx = min(width - 1, max(0, int(x / 10 * width)))
            gy = min(height - 1, max(0, int(y / 7 * height)))
            grid[gy, gx] = max(grid[gy, gx], confidence)

        heatmap = self._smooth(grid)
        walls = self._estimate_walls(heatmap)
        furniture = self._estimate_large_objects(heatmap, label="furniture", threshold=0.62)
        obstacles = self._estimate_large_objects(heatmap, label="obstacle", threshold=0.78)
        return {
            "room_id": room_id,
            "occupancy_grid": grid.round(3).tolist(),
            "heatmap": heatmap.round(3).tolist(),
            "walls": walls,
            "furniture": furniture,
            "obstacles": obstacles,
        }

    def _smooth(self, grid: np.ndarray) -> np.ndarray:
        padded = np.pad(grid, 1)
        result = np.zeros_like(grid)
        for y in range(grid.shape[0]):
            for x in range(grid.shape[1]):
                result[y, x] = np.mean(padded[y : y + 3, x : x + 3])
        return result

    def _estimate_walls(self, heatmap: np.ndarray) -> list[dict[str, float]]:
        return [
            {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 0.0, "confidence": 0.82},
            {"x1": 10.0, "y1": 0.0, "x2": 10.0, "y2": 7.0, "confidence": 0.79},
            {"x1": 10.0, "y1": 7.0, "x2": 0.0, "y2": 7.0, "confidence": 0.81},
            {"x1": 0.0, "y1": 7.0, "x2": 0.0, "y2": 0.0, "confidence": 0.8},
        ]

    def _estimate_large_objects(self, heatmap: np.ndarray, label: str, threshold: float) -> list[dict[str, float | str]]:
        objects: list[dict[str, float | str]] = []
        ys, xs = np.where(heatmap >= threshold)
        for idx, (y, x) in enumerate(zip(ys[:6], xs[:6], strict=False)):
            objects.append({"id": f"{label}-{idx}", "type": label, "x": float(x), "y": float(y), "confidence": float(heatmap[y, x])})
        return objects
