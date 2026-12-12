"""Driving quality total score; the supplied formula and weights are unchanged."""
import math

STANDARD_ID = 'X-PPO-ROAD-v5'
FORMULA = '100*C*D*M*H*(5*P+5*T+4*E+2*K)/16'


def aggregate(m):
    gate_ids=('no_ego_at_fault_collisions','drivable_area_compliance',
              'ego_is_making_progress','driving_direction_compliance')
    # A measured failed multiplicative gate fixes the total exactly, even if
    # another component is unavailable. The missing component stays missing.
    if any(m.get(key) == 0 for key in gate_ids):
        return 0.
    if any(m.get(key) is None for key in (*gate_ids,'ego_progress_along_expert_route',
               'time_to_collision_within_bound','arrival_efficiency','ego_is_comfortable')):
        return None
    gates = math.prod(m[key] for key in (
        'no_ego_at_fault_collisions',
        'drivable_area_compliance',
        'ego_is_making_progress',
        'driving_direction_compliance',
    ))
    quality = (
        5 * m['ego_progress_along_expert_route']
        + 5 * m['time_to_collision_within_bound']
        + 4 * m['arrival_efficiency']
        + 2 * m['ego_is_comfortable']
    )
    return float(100 * gates * quality / 16)
