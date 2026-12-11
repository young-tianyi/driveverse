"""Replay the first standalone HarnessDrive experiments without a model call.

Those experiments saved a single native pedal/steering envelope and used the
original NativeActuator, before the multi-Actor native runtime was introduced.
Keep that actuator and its integration clock for these archived episodes.
"""
from types import SimpleNamespace


def legacy_actor_id(episode):
    return next((r['actor_action']['actor_id'] for r in episode.get('records', [])
        if (r.get('actor_action') or {}).get('schema_version') == 'harness.native_actor.v1'), None)


def attach(core, actor_id):
    import sys
    from closed_loop.compatibility.native_control import policy_spec, dynamics, ENGINE
    from closed_loop.compatibility.native_actor import NativeActuator
    # NativeActuator's archived envelope validator imports harness.control.
    # Loading an actuator must not initialize candidate search or an API client.
    if str(ENGINE) not in sys.path:sys.path.insert(0,str(ENGINE))
    spec = policy_spec(actor_id, 'historical', 'historical')
    engine=dynamics(spec['dynamics_path'], spec['dynamics_sha256'])
    if core.config.physics_dt_s < .05-1e-9:
        # Camera conditions need real 30 Hz samples. Keep calibrated 20 Hz
        # native endpoints and interpolate only between them, as in the modern
        # runtime; do not run the calibrated model at a different tick period.
        import math
        from closed_loop.compatibility.native_control import NativeTickClock
        clock=NativeTickClock(spec)
        def advance(state,control,model,dt):
            augmented=dict(state,orientation_xyzw=[0.,0.,math.sin(-state['yaw']/2),math.cos(-state['yaw']/2)],
                dimensions_lwh_m=[2*state['half_length'],2*state['half_width'],1.5])
            result=clock.advance(augmented,control,dt)
            return {k:result[k] for k in state}
        engine=SimpleNamespace(advance=advance)
    actuator = NativeActuator(SimpleNamespace(core=core), actor_id,engine,spec['model'])
    core._legacy_native_actuator = actuator
    return actuator
