"""A custom world-model factory with a weight-free renderer for integration."""

from closed_loop.evaluation.multiview import GeometricWorldModel


class ExampleWorldModel:
    name = 'world_model_factory_example'
    generated = False  # Keep false while returning diagnostic images.

    def __init__(self, settings):
        self.renderer = GeometricWorldModel(settings)

    def reset(self, metadata):
        # Load your model and start from the calibrated source images here.
        self.renderer.reset(metadata)

    def generate(self, executed_states, cameras):
        # Replace the delegate with your renderer. Return a MultiViewObservation
        # with one synchronized, calibrated view per requested camera.
        return self.renderer.generate(executed_states, cameras)

    def close(self):
        self.renderer.close()


def create_world_model(settings):
    return ExampleWorldModel(settings)
