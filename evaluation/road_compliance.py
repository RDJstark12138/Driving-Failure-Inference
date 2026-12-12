"""Audit native road events without altering the recorded physical trajectory."""
import numpy as np
from shapely.geometry import Point

from head_engine.maps.driving_surface import driving_surface, MAX_SEAM_WIDTH_M, SEAM_POLICY


def audit_road_events(features, dataset, offset, observations):
    """Clear only events provably caused by the previous assumed-lane seams.

    Unknown native events and real road/island departures remain failures. The
    complete physical record is checked, including frames outside the 10 Hz
    metric grid; coordinates are transformed using the recording's own offset.
    """
    events = [row for row in observations if row['out_of_road']]
    audit = dict(policy=SEAM_POLICY, max_seam_width_m=MAX_SEAM_WIDTH_M,
                 recorded_out_of_road_frames=len(events), corrected_frames=0,
                 remaining_out_of_road_frames=len(events), corrected_stamps_s=[],
                 terminal_event_corrected=False)
    if not events:
        return False, audit
    previous = driving_surface(features, dataset, repair_assumed_lane_seams=False)
    current = driving_surface(features, dataset)
    added = current.difference(previous)
    if added.is_empty:
        return True, audit
    corrected = []
    for row in events:
        xy = np.asarray(row['xy'], dtype=float) - np.asarray(offset, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('道路合规检查的录制位置无效。')
        point = Point(xy)
        if not previous.covers(point) and current.covers(point):
            corrected.append(row)
    audit.update(corrected_frames=len(corrected),
                 remaining_out_of_road_frames=len(events)-len(corrected),
                 corrected_stamps_s=[row['stamp'] for row in corrected],
                 repaired_surface_area_m2=float(added.area),
                 terminal_event_corrected=bool(corrected and observations and
                     corrected[-1] is observations[-1] and observations[-1].get('done') and
                     not observations[-1].get('arrive_dest')))
    return audit['remaining_out_of_road_frames'] > 0, audit
