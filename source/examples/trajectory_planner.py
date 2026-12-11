"""Weight-free planner to verify the plugin interface on a synthetic case."""


class StraightLinePlanner:
    diagnostic = True

    def __init__(self, settings):
        self.acceleration = float(settings.get('acceleration_mps2', -0.5))

    def predict(self, request):
        # Replace this part with image preprocessing and model inference.
        # Convert the resulting points to meters, x forward and y left.
        speed = request['ego']['speed_mps']
        return {'waypoints': [
            {'time_s': t, 'x_m': max(0., speed*t + .5*self.acceleration*t*t), 'y_m': 0.}
            for t in (.25, .5, .75, 1.)
        ]}


def create_planner(settings):
    return StraightLinePlanner(settings)
