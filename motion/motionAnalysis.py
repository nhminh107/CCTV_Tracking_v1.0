import torch
import numpy as np
from collections import defaultdict, deque


class MotionAnalyzer:

    def __init__(self, max_history=10, movement_threshold=1.5, yolo_track = None ):
        self.track_history = defaultdict(lambda: deque(maxlen=max_history))
        self.movement_threshold = movement_threshold

    def _compute_motion(self, track_id):
        history = self.track_history[track_id]

        if len(history) < 2:
            return {
                "instant_velocity": 0,
                "avg_velocity": 0,
                "path_length": 0,
                "direction": (0, 0)
            }

        (x_prev, y_prev) = history[-2]
        (x_curr, y_curr) = history[-1]

        dx = x_curr - x_prev
        dy = y_curr - y_prev

        instant_velocity = np.sqrt(dx ** 2 + dy ** 2)

        if instant_velocity == 0:
            direction = (0, 0)
        else:
            direction = (dx / instant_velocity, dy / instant_velocity)

        (x_first, y_first) = history[0]

        dx_total = x_curr - x_first
        dy_total = y_curr - y_first

        total_displacement = np.sqrt(dx_total ** 2 + dy_total ** 2)

        avg_velocity = total_displacement / (len(history) - 1)

        path_length = 0

        for i in range(1, len(history)):
            (x1, y1) = history[i - 1]
            (x2, y2) = history[i]

            dx_seg = x2 - x1
            dy_seg = y2 - y1

            path_length += np.sqrt(dx_seg ** 2 + dy_seg ** 2)

        return {
            "instant_velocity": instant_velocity,
            "avg_velocity": avg_velocity,
            "path_length": path_length,
            "direction": direction
        }

    def update(self, tracks):
        """yolo_track : Sau khi convert bằng convert.py"""

        motion_results = []

        for obj in tracks:
            track_id = obj["id"]
            x1, y1, x2, y2 = obj["bbox"]

            center_x = int((x1 + x2)/2)
            center_y = int((y1+y2)/2)

            self.track_history[track_id].append((center_x, center_y))

            motion = self._compute_motion(track_id)

            instant_v = motion["instant_velocity"]
            avg_v = motion["avg_velocity"]
            path = motion["path_length"]
            direc = motion["direction"]


            if path < 5:
                is_moving = False
            elif instant_v > self.movement_threshold:
                is_moving = True
            elif avg_v > self.movement_threshold:
                is_moving = True
            else:
                is_moving = False
            motion_results.append({
                "id": track_id,
                "center": (center_x, center_y),
                "velocity": avg_v,
                "direction": direc,
                "is_moving": is_moving
            })

        return motion_results




if __name__ == "__main__":
    motion = MotionAnalyzer()

    # giả lập track từ YOLO
    tracks = [
        {"id": 1, "bbox": [100, 100, 200, 200]},
    ]

    results = motion.update(tracks)

    print(results)