"""Descriptive same-direction car-following requirement, not a safety certificate.

Uses current/past states only. It predicts constant lead acceleration and a constant
ego deceleration for a fixed two-second horizon, with both vehicles clamped at rest.
No target outcomes or VLM-generated numerical acceleration enter this calculator.
"""
import math

MODEL_ID = 'following_constant_acceleration_h2_d1_v1'
HORIZON_S = 2.0
MIN_GAP_M = 1.0
MAX_DECEL_MPS2 = 12.0


def _number(x, name):
    if isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x):
        raise ValueError(name + ' must be finite numeric')
    return float(x)


def displacement(v, a, t):
    v, a, t = _number(v, 'speed'), _number(a, 'acceleration'), _number(t, 'time')
    if v < 0 or t < 0:
        raise ValueError('speed/time must be nonnegative')
    if a < 0:
        t = min(t, v / -a)
    return v * t + 0.5 * a * t * t


def minimum_gap(gap, ego_speed, lead_speed, lead_accel, ego_decel, horizon=HORIZON_S):
    vals = [gap, ego_speed, lead_speed, lead_accel, ego_decel, horizon]
    gap, ve, vl, al, b, h = [_number(v, str(i)) for i, v in enumerate(vals)]
    if gap < 0 or ve < 0 or vl < 0 or b < 0 or h <= 0:
        raise ValueError('invalid gap/speed/deceleration/horizon')
    cuts = {0.0, h}
    ego_stop = ve / b if b > 0 else math.inf
    lead_stop = vl / -al if al < 0 else math.inf
    cuts.update(t for t in [ego_stop, lead_stop] if 0 < t < h)
    cuts = sorted(cuts)
    times = list(cuts)
    for left, right in zip(cuts, cuts[1:]):
        mid = (left + right) / 2
        active_al = al if mid < lead_stop else 0.0
        active_ae = -b if mid < ego_stop else 0.0
        relative_a = active_al - active_ae
        relative_v_left = max(0.0, vl + al * left) - max(0.0, ve - b * left)
        if relative_a > 0:
            t = left - relative_v_left / relative_a
            if left < t < right:
                times.append(t)
    measured = [(gap + displacement(vl, al, t) - displacement(ve, -b, t), t) for t in times]
    value, when = min(measured)
    return {'minimum_gap_m': value, 'time_of_min_s': when}


def required_deceleration(gap_m, ego_speed_mps, lead_speed_mps, lead_accel_mps2,
                          *, horizon_s=HORIZON_S, min_gap_m=MIN_GAP_M):
    gap = _number(gap_m, 'gap')
    min_gap = _number(min_gap_m, 'min_gap')
    if min_gap < 0:
        raise ValueError('minimum gap must be nonnegative')
    metadata = {'calculator_id': MODEL_ID, 'horizon_s': horizon_s, 'min_gap_m': min_gap,
                'assumptions': 'same-direction fixed corridor; constant current lead acceleration; non-reversing vehicles'}
    args = (gap, ego_speed_mps, lead_speed_mps, lead_accel_mps2)
    zero = minimum_gap(*args, 0.0, horizon_s)
    if gap < min_gap - 1e-9:
        return dict(metadata, valid=False, required_mps2=None, reason='initial_margin_already_violated')
    if zero['minimum_gap_m'] >= min_gap:
        return dict(metadata, valid=True, required_mps2=0.0, reason='no_deceleration_needed_under_model')
    hi = MAX_DECEL_MPS2
    high = minimum_gap(*args, hi, horizon_s)
    if high['minimum_gap_m'] < min_gap - 1e-9:
        return dict(metadata, valid=False, required_mps2=None, lower_bound_mps2=hi,
                    reason='requirement_exceeds_calculator_cap')
    lo = 0.0
    for _ in range(48):
        mid = (lo + hi) / 2
        if minimum_gap(*args, mid, horizon_s)['minimum_gap_m'] >= min_gap:
            hi = mid
        else:
            lo = mid
    return dict(metadata, valid=True, required_mps2=hi, reason='computed_constant_deceleration')


def following_geometry(ego, actor):
    """Conservative local eligibility; VLM context approval remains separately required."""
    for name, obj in [('ego', ego), ('actor', actor)]:
        for key in ['x', 'y', 'heading', 'length', 'width']:
            _number(obj[key], name + '.' + key)
        if obj['length'] <= 0 or obj['width'] <= 0:
            raise ValueError('actor extents must be positive')
    heading = float(ego['heading'])
    dx, dy = actor['x'] - ego['x'], actor['y'] - ego['y']
    longitudinal = dx * math.cos(heading) + dy * math.sin(heading)
    lateral = -dx * math.sin(heading) + dy * math.cos(heading)
    dh = abs(math.atan2(math.sin(actor['heading'] - heading), math.cos(actor['heading'] - heading)))
    lat_limit = (ego['width'] + actor['width']) / 2 + 0.4
    eligible = 0 < longitudinal <= 60 and abs(lateral) <= lat_limit and dh <= math.radians(20)
    projected_actor_length = actor['length'] * abs(math.cos(dh)) + actor['width'] * abs(math.sin(dh))
    gap = longitudinal - (ego['length'] + projected_actor_length) / 2
    return {'eligible': eligible and gap >= 0, 'gap_m': gap, 'lateral_m': lateral,
            'longitudinal_m': longitudinal, 'heading_difference_rad': dh}
