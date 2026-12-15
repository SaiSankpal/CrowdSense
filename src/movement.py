import math


class MovementAnalyzer:

    def calculate_speed(self, path, fps):

        if len(path) < 2:
            return 0.0

        previous = path[-2]
        current = path[-1]

        dx = current[0] - previous[0]
        dy = current[1] - previous[1]

        distance = math.sqrt(
            dx ** 2 + dy ** 2
        )

        speed = distance * fps

        return round(speed, 2)

    def calculate_direction(self, path):

        if len(path) < 2:
            return "Stationary"

        previous = path[-2]
        current = path[-1]

        dx = current[0] - previous[0]
        dy = current[1] - previous[1]

        threshold = 2

        if abs(dx) < threshold and abs(dy) < threshold:
            return "Stationary"

        if abs(dx) > abs(dy):

            if dx > 0:
                return "Right"

            return "Left"

        else:

            if dy > 0:
                return "Down"

            return "Up"

    def analyze(self, tracked_people, fps):

        results = []

        for person in tracked_people:

            speed = self.calculate_speed(
                person["path"],
                fps
            )

            direction = self.calculate_direction(
                person["path"]
            )

            results.append(
                {
                    **person,
                    "speed": speed,
                    "direction": direction
                }
            )

        return results