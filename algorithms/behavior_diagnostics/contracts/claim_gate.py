"""Structural claim gate for the v6 review, not an automatic truth oracle.

The saved descriptor and the independent premise review are separate inputs.
No missingness, no absence of an event, and no raw positive alone establish a
capability aggregate_score. This file imports neither the producer nor its event model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

CONTRACT = Path(__file__).with_name('post_axes_contract.json')
DESCRIPTOR_STATES = {
    'measured_point', 'measured_censored', 'no_trigger_observed',
    'unsupported_domain', 'missing_input', 'ambiguous_scene',
}
PREMISE_STATES = {'supported', 'refuted', 'unresolved', 'not_observed'}


def _unit_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + ' must be a numerical aggregate_score')
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(name + ' is outside [0,1]')
    return float(value)


def evaluate_claim(descriptor, review=None, *, contract_path=CONTRACT):
    """Return explicit scope/state, without upgrading review flags to truth.

    review is an independently produced, artifact-bound premise assessment.
    This gate validates its structure and decisions only. A separate auditor
    must verify its actual witnesses; `review_attestation_verified` must come
    from that auditor, never the numerical producer or this function.
    """
    contract = json.loads(Path(contract_path).read_text())
    axis = descriptor['axis']
    if axis not in contract['axes']:
        raise ValueError('Only the three reviewed post-event axes are admitted')
    state = descriptor['measurement_state']
    if state not in DESCRIPTOR_STATES:
        raise ValueError('Unknown measurement state')
    point = descriptor.get('aggregate_score')
    lower, upper = descriptor.get('lower'), descriptor.get('upper')
    if state == 'measured_point':
        point = _unit_number(point, 'aggregate_score')
        if lower is not None and _unit_number(lower, 'lower') != point:
            raise ValueError('Point/lower disagree')
        if upper is not None and _unit_number(upper, 'upper') != point:
            raise ValueError('Point/upper disagree')
        lower = upper = point
    elif state == 'measured_censored':
        if point is not None:
            raise ValueError('Censoring cannot assert a complete aggregate_score point')
        lower, upper = _unit_number(lower, 'lower'), _unit_number(upper, 'upper')
        if lower > upper:
            raise ValueError('Bounds are reversed')
    elif point is not None or lower is not None or upper is not None:
        raise ValueError('Unidentified domain cannot assert a measurement aggregate_score')

    # This is the user-facing detector convention, not a capability estimate.
    public = point if point is not None else lower if lower is not None else 0.0
    if public <= 1e-12:
        public = 0.0
    required_kind = 'positive' if public > 0 else 'zero'
    required = contract['axes'][axis]['claim_requirements'][required_kind]
    blockers = []
    if state not in {'measured_point', 'measured_censored'}:
        blockers.append('no_identified_measurement_domain:' + state)
    if required_kind == 'zero' and state != 'measured_point':
        blockers.append('zero_requires_a_complete_identified_opportunity_window')
    review = review or {}
    if review.get('review_attestation_verified') is not True:
        blockers.append('independent_semantic_witnesses_not_verified')
    if review.get('scene_id') != descriptor.get('scene_id'):
        blockers.append('review_scene_identity_missing_or_mismatch')
    if review.get('axis') != axis:
        blockers.append('review_axis_missing_or_mismatch')
    if not review.get('reviewer_id') or review.get('reviewer_id') == descriptor.get('producer_id'):
        blockers.append('review_must_be_separate_from_numerical_producer')
    if review.get('claim_scope') != 'declared_goal_and_model_conditional':
        blockers.append('unsupported_claim_scope')
    premises = review.get('premises', {})
    for key in required:
        item = premises.get(key, {})
        status = item.get('status')
        if status is not None and status not in PREMISE_STATES:
            raise ValueError('Unknown premise state: ' + key)
        if status != 'supported':
            blockers.append(key + ':' + (status or 'missing'))
        if status == 'supported':
            refs = item.get('witness_refs')
            if not isinstance(refs, list) or not refs or any(
                not isinstance(r, dict) or not r.get('path') or
                not isinstance(r.get('sha256'), str) or len(r['sha256']) != 64 or
                any(c not in '0123456789abcdef' for c in r['sha256']) for r in refs
            ):
                blockers.append(key + ':missing_artifact_bound_witness')
    claim_state = 'unidentified'
    if not blockers:
        claim_state = ('supported_positive_point' if state == 'measured_point'
                       else 'supported_positive_lower_bound') if public > 0 else 'supported_zero_point'
    return {
        'schema': 'behavior_diagnostics_v6.claim_gate_result.v1',
        'scene_id': descriptor.get('scene_id'), 'axis': axis,
        'measurement_state': state,
        'descriptor_score': point, 'descriptor_lower': lower,
        'descriptor_upper': upper,
        'public_detector_score': public,
        'public_zero_semantics': 'not_detected_not_a_health_or_capability_certificate',
        'capability_claim_state': claim_state,
        'capability_score': point if not blockers and state == 'measured_point' else None,
        'capability_lower': lower if not blockers else None,
        'capability_upper': upper if not blockers else None,
        'claim_scope': 'declared_goal_and_model_conditional' if not blockers else 'descriptor_only',
        'blockers': blockers,
        'matrix_release_authorized': False,
        'implementation_scope': 'structural_gate_not_independent_semantic_attestation',
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('descriptor')
    parser.add_argument('--independent-review')
    args = parser.parse_args()
    descriptor = json.loads(Path(args.descriptor).read_text())
    review = json.loads(Path(args.independent_review).read_text()) if args.independent_review else None
    print(json.dumps(evaluate_claim(descriptor, review), ensure_ascii=False, indent=2))
