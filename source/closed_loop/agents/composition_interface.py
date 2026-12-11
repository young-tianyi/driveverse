"""Family-neutral, executable interface catalog for Director composition.

This describes existing operators, not event recipes or calibrated plans.
The Director selects a subset and constructs arguments from intent/geometry.
"""

def composition_interface():
    return {
        'schema': 'scenic.composition.v1',
        'top_level': {
            'horizon_s':'positive number <= baseline clip duration',
            'variables':'object mapping names to nonempty finite numeric lists',
            'stages':'list of stage objects described below',
            'require':'list of {id:unique string,op:catalog key,args:object,hard:true}',
            'max_candidates':'positive integer <=1024; default128; ordered Cartesian-product search',
            'threat_gap_bounds_m':'optional [lower,upper] within [0,15]; minimum positive along-route center gap; applies to every event in final audit'
        },
        'stage': {
            'stage_id':'unique string', 'actor_id':'real same-direction baseline actor ID',
            'trigger':'{type:time|clip_start,not_before_s:number} or {type:after_completion,after_stage:stage ID or list,delay_s:optional number,not_before_s:optional number}',
            'motion':'{primitive:catalog key,parameters:object,path_sequence:only needed for turn}',
            'completion_condition':'{type:predicate catalog key,...predicate arguments}'
        },
        'motion_catalog': {
            'change_to_path':'complete adjacent lane/parking-edge entry to ego lane; parameters duration_s,initial_route_s_m,initial_speed_mps,target_lateral_m',
            'partial_change_to_path':'smooth approach, hold, then retreat without complete entry; parameters duration_s,amplitude_m,hold_s,approach_s(optional straight acceleration interval before steering),initial_route_s_m,initial_speed_mps,pressure_level; amplitude >0 and <=abs(source_lateral-ego_lateral)-1.8; hold_s+approach_s<duration_s',
            'turn_to_path':'follow provided real connection geometry; path_sequence=[source_lane,connecting_lane,target_lane]; parameters connection_id,duration_s,initial_speed_mps,cruise_speed_mps,acceleration_duration_s,continuation_speed_windows(optional). Starts at measured connection entrance, no invented points or paths. Pick speeds accounting for path curvature',
            'decelerate':'ego-lane lead braking+recovery; parameters duration_s,brake_duration_s,recovery_duration_s,speed_drop_mps; brake+recovery<=duration',
            'yield':'stay in measured lane and smoothly reduce speed; duration_s,speed_drop_mps',
            'follow_path':'hold measured lane with optional speed commands; duration_s'
        },
        'shared_speed_interface': {
            'speed_windows':'all primitives accept [{start_s:number,duration_s:number,target_mps:number}]; nonoverlapping smooth quintic ramps, chronological order',
            'speed_time_reference':'stage(default): times relative to nominal clip start and shifted by actual trigger delay; clip: absolute clip times, never shift',
            'variables':'{variable:name} may substitute duration, initial station/speed, amplitude/hold/approach, and ramp numeric values. Actor ID, not_before_s, connection/path and target lateral must be concrete',
            'default_initial_state':'measured actor station/speed; source lateral always measured',
            'background_controls':'optional [{actor_id:distinct existing same-direction ID,initial_speed_mps:optional,speed_windows:[...]}]; initial station and lateral remain measured',
            'ego_control':'optional {speed_windows:[...]}; ego initial state always measured; no guessed pose',
            'parked_initial_state':'a parked actor stays at measured station, lateral and zero speed before activation; do not turn a parked actor into an already cruising actor'
        },
        'constraint_catalog': {
            'bindings':'args={}; all physical IDs exist and are unique; automatic',
            'within':'args={end_margin_s:optional}; motion/ramp windows inside horizon; automatic',
            'initial_shift':'args={max_m:number}; automatic maximum35m; setup shifts occur before clip, never mid-video',
            'kinematics':'args={speed_mps:optional [min,max],max_accel_mps2:optional,max_jerk_mps3:optional}; automatic [0,14],6,8; never loosen',
            'before':'args={first:stage ID,second:stage ID,first_endpoint:start|end|recovery_start_s|recovery_end_s,min_delay_s:number}; gap between second start and first endpoint. For observed corridor clearance use after_completion trigger, not nominal end',
            'overlap':'args={first:stage ID,second:stage ID,min_s:number}; stage motion-window overlap',
            'start_delta':'args={first:stage ID,second:stage ID,max_s:number}',
            'duration':'args={event:stage ID,bounds_s:[lower,upper]}',
            'completion_count':'args={min:integer,max:integer}; number of complete lateral entries',
            'gap':'args={actor:stage ID or actor ID,reference:other stage/actor or ego,bounds_m:[lower,upper],positive_only:optional boolean,scope:maneuver|clip}; minimum signed or minimum positive center gap',
            'slot_clear':'args={front:stage or actor ID,back:stage or actor ID,lateral_reference:optional ego or stage,lateral_distance_m:optional,min_m:number}; front-back clearance while back near reference lane',
            'same_path':'args={lane_id:actual lane ID}; all event actors originate in that lane',
            'lateral_intent':'args={pressure_min_target_offset_m:optional}; complete reaches ego lane; pressure is >=.35m and remains >=1.8m from ego center; yield keeps lane; automatic',
            'yield_before':'args={actor:stage ID,pass_margin_m:optional,min_speed_drop_mps:optional}; ego actually passes yielding actor',
            'pavement':'args={start_station_m:number,end_station_m:number,side:left|right,lane_width_m:optional,edge_allowance_m:optional,end_margin_m:optional}; taper only, requires baseline taper geometry',
            'collision_screen':'args={include_background:true,lateral_m:optional,longitudinal_m:optional}; automatic controlled-vs-ego/background checks; default conservative lateral2.55m/longitudinal6.5m. Uncontrolled traffic predicted at measured constant initial speed; junction paths also screen opposing traffic with signed velocity; real baseline Executor may differ',
            'excluded':'args={regions:[typed audit exclusion regions]}; reserved for actual failed candidates'
        },
        'completion_predicates': {
            'phase_complete':'no arguments; entire motion duration elapsed (includes retreat/recovery)',
            'occupies_lane':'lateral_m optional(default motion target),tolerance_m optional(default.1)',
            'pressure_reached':'min_lateral_intrusion_m:number,max_gap_m:optional; lateral intrusion and ego proximity at same time; does not include subsequent retreat',
            'speed_reduced':'speed_drop_mps:number',
            'yielded':'min_speed_drop_mps optional,pass_margin_m optional',
            'occupies_conflict_region':'station_bounds_m:[lower,upper],lateral_bounds_m:[lower,upper],body_padding_m:optional(default2.5)',
            'clears_conflict_region':'same geometry arguments; must first occupy then leave the stated region; distinguishes clearing ego corridor from completing the whole turn',
            'shared':'min_duration_s:optional nonnegative dwell duration'
        },
        'qualitative_semantics': {
            'pressure':'partial_change_to_path approaches then returns; strong pressure requires meaningful lateral intrusion near ego, not distant steering; use pressure_reached to measure proximity and phase_complete to observe entire retreat as appropriate',
            'pressure_level_ranges_from_existing_actor_semantics':'solver_contracts pressure amplitude ranges in meters: mild[.35,.9], moderate[.7,1.25], strong[1.1,1.8], high[1.25,2.0]; intersect with geometric amplitude bound. Existing lateral-event perceptibility bound is ego forward gap<=12m; measure proximity during actual intrusion rather than before it',
            'parked_pullout':'reuse partial/complete path-change primitive with measured parked initial state, bounded acceleration and optional straight approach before steering',
            'ordering':'derive dependencies from language; choose an observed completion predicate matching what must finish before a later action'
        },
        'universal_guards':'baseline topology/connection geometry immutable; no dynamic actor spawning; no backwards progress; preserve unrelated/opposing traffic; OBB+swept audit independently checks actual whole-clip trajectories; no collision repairs',
        'unsupported':'no English-expression eval, no invented operators, no arbitrary code, no PET/visibility/until temporal logic; one combined motion per physical actor'
    }
