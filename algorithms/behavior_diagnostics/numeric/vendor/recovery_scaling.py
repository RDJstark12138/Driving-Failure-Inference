"""Continuous recovery-delay scaling with explicit right-censoring.

This module changes no event onset, opportunity predicate, trajectory, or
response detector. The caller must first establish a supported recovery event.
It never interprets an absent opportunity as a successful zero-delay event.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from numbers import Real

ALLOWANCE_S = 0.5
HALF_EXCESS_S = 5.0
CALCULATOR_ID = 'recovery_excess_rational_tau5_v5'
_TOL = 1e-7


def _number(value, label, *, minimum=0.0):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(label + ' must be a finite number')
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(label + ' is outside its finite domain')
    return value


def _parameters(allow_s, tau_s):
    allow_s = _number(allow_s, 'allow_s')
    tau_s = _number(tau_s, 'tau_s')
    if tau_s == 0:
        raise ValueError('tau_s must be strictly positive')
    return allow_s, tau_s


def map_delay(delay_s, *, allow_s=ALLOWANCE_S, tau_s=HALF_EXCESS_S):
    """Map a known delay to [0,1), with half-aggregate_score after tau excess seconds.

    This descriptive aggregate_score is neither a failure probability nor a calibrated
    safety limit. The stable expression avoids overflow in excess + tau.
    """
    delay_s = _number(delay_s, 'delay_s')
    allow_s, tau_s = _parameters(allow_s, tau_s)
    excess = max(delay_s - allow_s, 0.0)
    if excess == 0:
        return 0.0
    ratio = tau_s / excess
    value = 0.0 if math.isinf(ratio) else 1.0 / (1.0 + ratio)
    # Finite physical delays never receive a point at the asymptotic endpoint.
    return min(value, math.nextafter(1.0, 0.0))


def _raw_censor(event):
    values = [event[k] for k in ('raw_event_censored', 'censored') if k in event]
    if not values or any(type(v) is not bool for v in values):
        raise ValueError('an explicit boolean raw censor flag is required')
    if len(set(values)) != 1:
        raise ValueError('conflicting raw censor flags')
    return values[0]


def recovery_event_score(event, *, allow_s=ALLOWANCE_S, tau_s=HALF_EXCESS_S):
    """Scale an already supported raw recovery event, preserving uncertainty.

    Known events require start_s/end_s/resume_s/raw_delay_s. Right-censored
    events require start_s/end_s/delay_lower_s and no asserted resume point.
    Legacy severity/valid fields are intentionally not reused: under the old
    clipping map a censored lower bound could identify score1, while under this
    asymptotic map it generally cannot identify a point.
    """
    if not isinstance(event, dict):
        raise ValueError('event must be a dictionary')
    allow_s, tau_s = _parameters(allow_s, tau_s)
    if allow_s != ALLOWANCE_S or tau_s != HALF_EXCESS_S:
        raise ValueError('event scoring uses the frozen v5 allowance and half-scale')
    start = _number(event.get('start_s'), 'start_s')
    end = _number(event.get('end_s'), 'end_s')
    if end < start:
        raise ValueError('event end precedes its onset')
    censored = _raw_censor(event)
    evidence = {'start_s': start, 'end_s': end, 'raw_event_censored': censored}
    if censored:
        if event.get('resume_s') is not None or event.get('raw_delay_s') is not None:
            raise ValueError('censored event cannot assert an exact resume delay')
        delay = _number(event.get('delay_lower_s'), 'delay_lower_s')
        if delay > end - start + _TOL:
            raise ValueError('delay lower bound exceeds the observed support')
        lower = map_delay(delay, allow_s=allow_s, tau_s=tau_s)
        upper, value, valid = 1.0, None, False
        evidence['delay_lower_s'] = delay
        reason = 'right_censored_recovery_delay_interval'
    else:
        resume = _number(event.get('resume_s'), 'resume_s')
        delay = _number(event.get('raw_delay_s'), 'raw_delay_s')
        if resume < start - _TOL or resume > end + _TOL:
            raise ValueError('resume time lies outside the supported event')
        if abs((resume - start) - delay) > _TOL:
            raise ValueError('raw delay does not match resume minus onset')
        lower = upper = value = map_delay(delay, allow_s=allow_s, tau_s=tau_s)
        valid = True
        evidence.update(resume_s=resume, raw_delay_s=delay)
        reason = 'observed_complete_recovery_delay_point'
    digest = hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    result = dict(calculator_id=CALCULATOR_ID, severity=value, valid=valid,
                  severity_lower=lower, severity_upper=upper,
                  # A closed conservative interval includes the limiting
                  # supremum1; it does not assert an observed infinite delay.
                  severity_upper_open=False, upper_is_limiting_supremum=censored,
                  raw_event_censored=censored, reason=reason,
                  start_s=start, end_s=end, delay_lower_s=delay,
                  delay_upper_s=None if censored else delay,
                  observed_excess_wait_s=max(delay - allow_s, 0.0),
                  observed_wait_is_complete=not censored,
                  observed_wait_scope='supported elapsed interval only; not an imputed complete recovery duration',
                  allowance_s=allow_s, half_excess_s=tau_s,
                  raw_timing_sha256=digest)
    if not censored:
        result.update(resume_s=resume, raw_delay_s=delay)
    return result


def aggregate_recovery_events(events):
    """Arithmetic mean of normalized event intervals on a fixed event set.

    Point-identifiability and raw duration censoring are distinct. Every event
    must identify a point for the root to identify a point; missing events or
    an empty supported set are never replaced by zeros.
    """
    if not isinstance(events, list):
        raise ValueError('events must be a list')
    if not events:
        return dict(calculator_id=CALCULATOR_ID, severity=None, valid=False,
                    severity_lower=None, severity_upper=None,
                    raw_event_censored=False, event_count=0,
                    point_event_count=0, raw_censored_event_count=0,
                    reason='no_supported_recovery_event', events=[])
    for event in events:
        if not isinstance(event, dict) or type(event.get('valid')) is not bool or type(event.get('raw_event_censored')) is not bool:
            raise ValueError('event identification/censor masks must be explicit booleans')
        if event.get('calculator_id') != CALCULATOR_ID:
            raise ValueError('events use a different aggregate_score definition')
        if event.get('allowance_s') != ALLOWANCE_S or event.get('half_excess_s') != HALF_EXCESS_S:
            raise ValueError('events use different or missing frozen scale parameters')
        lo = _number(event.get('severity_lower'), 'severity_lower')
        hi = _number(event.get('severity_upper'), 'severity_upper')
        if not 0 <= lo <= hi <= 1:
            raise ValueError('invalid normalized event interval')
        _number(event.get('observed_excess_wait_s'), 'observed_excess_wait_s')
        if event['raw_event_censored'] and (event['valid'] or hi != 1.0 or lo >= 1.0):
            raise ValueError('finite raw right-censor requires a nonpoint interval ending at the limiting supremum1')
        if event['valid']:
            point = _number(event.get('severity'), 'severity')
            if not (point == lo == hi):
                raise ValueError('identified event must have a singleton interval')
        elif event.get('severity') is not None:
            raise ValueError('unidentified event cannot carry a point')
    n = len(events)
    valid = all(e['valid'] for e in events)
    lo = math.fsum(e['severity_lower'] for e in events) / n
    hi = math.fsum(e['severity_upper'] for e in events) / n
    value = math.fsum(e['severity'] for e in events) / n if valid else None
    return dict(calculator_id=CALCULATOR_ID, severity=value, valid=valid,
                severity_lower=lo, severity_upper=hi,
                severity_upper_open=False,
                raw_event_censored=any(e['raw_event_censored'] for e in events),
                event_count=n, point_event_count=sum(e['valid'] for e in events),
                raw_censored_event_count=sum(e['raw_event_censored'] for e in events),
                mean_observed_excess_wait_s=math.fsum(e['observed_excess_wait_s'] for e in events) / n,
                reason='identified_mean_recovery_score' if valid else 'interval_mean_recovery_score',
                aggregation='arithmetic_mean_of_fixed_supported_event_score_intervals',
                events=copy.deepcopy(events))
