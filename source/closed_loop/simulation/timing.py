"""Clock defaults for newly designed scenarios; recorded episodes keep their clocks."""
CONTROL_PERIOD_S = 8 / 30
PHYSICS_PERIOD_S = 1 / 30
ACTOR_PERIOD_S = 32 / 30
DIRECTOR_PERIOD_S = 48 / 30
CONDITION_PERIOD_S = 1 / 30


def configure_generation(config):
    config['scenario'].update(dt_s=CONTROL_PERIOD_S, physics_dt_s=PHYSICS_PERIOD_S)
    config.setdefault('world_model', {})['condition_period_s'] = CONDITION_PERIOD_S
    config['world_model']['history_frames'] = 16


def aligned_horizon(duration_s, control_period_s):
    """Keep the Harness maneuver horizon on complete decision ticks."""
    import math
    return max(1,math.ceil(duration_s/control_period_s-1e-8))*control_period_s
