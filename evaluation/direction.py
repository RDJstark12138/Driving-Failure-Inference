"""Conservative correction of opposing, overlapping nuScenes lane connectors.

Only direction's map association is changed. Native lane geometry and graph,
signed projection/window and user-defined binary <=16m scoring, and actual ego poses are kept.
Ordinary lane assignments (including actual opposing lanes) are never relabelled.
"""
from functools import lru_cache
import math,warnings
import numpy as np
from shapely.geometry import Point
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
from nuplan.planning.metrics.utils.route_extractor import get_route
from nuplan.planning.metrics.evaluation_metrics.common.driving_direction_compliance import DrivingDirectionComplianceStatistics as Direction

MATCH_PARAMETERS=dict(min_geometry_improvement_m=.5,max_aligned_angle_deg=60.,min_opposing_angle_deg=120.,min_step_m=.01,anchor_horizon_frames=30,connector_graph_hops=4,graph_support_tiebreak_m=.25)

def angle(a,b):return abs(math.degrees(math.atan2(math.sin(a-b),math.cos(a-b))))

def feature(edge,point,previous,yaw,motion):
    try:
        path=edge.baseline_path;coords=np.asarray(path.linestring.coords)
        if len(coords)<2 or not np.isfinite(coords).all() or not np.isfinite(path.length) or path.length<=1e-6:return None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            tangent=path.get_nearest_pose_from_position(point).heading
            along=path.get_nearest_arc_length_from_position(point)-path.get_nearest_arc_length_from_position(previous)
            distance=path.linestring.distance(Point(point.x,point.y))
        if not np.isfinite([tangent,along,distance]).all():return None
        return dict(id=edge.id,layer=edge.layer.name,distance_m=float(distance),heading_error_deg=angle(tangent,yaw),
                    motion_error_deg=None if motion is None else angle(tangent,motion),projected_step_m=float(along))
    except (ValueError,AssertionError,IndexError):return None

def direction_score(worst_window_m):
    worst=abs(float(worst_window_m))
    if not math.isfinite(worst):raise ValueError('Direction window must be finite')
    return 1. if worst<=16. else 0.

def window_score(points,route,n_horizon, times=None):
    """Integrate signed motion over exactly one second, including lane seams."""
    times = np.arange(len(points), dtype=float) / n_horizon if times is None else np.asarray(times)
    progress = [0.]
    for i in range(1, len(points)):
        if not route[i] or not route[i-1]:
            progress.append(0.)
            continue
        previous, current = route[i-1][0], route[i][0]
        if previous.id == current.id:
            baseline = current.baseline_path
            step = baseline.get_nearest_arc_length_from_position(points[i]) - baseline.get_nearest_arc_length_from_position(points[i-1])
        else:
            # Lane-local arc coordinates reset at each boundary. Integrate the
            # observed displacement using the adjoining baseline directions;
            # never drop the transition frame or add a whole lane's length.
            headings = [edge.baseline_path.get_nearest_pose_from_position(point).heading
                        for edge, point in ((previous, points[i-1]), (current, points[i]))]
            tangent = np.mean([[math.cos(h), math.sin(h)] for h in headings], axis=0)
            delta = np.array([points[i].x-points[i-1].x, points[i].y-points[i-1].y])
            step = float(np.dot(delta, tangent))
        progress.append(step)
    cumulative = np.cumsum(progress)
    values = cumulative - np.interp(times-1., times, cumulative, left=0.)
    worst=abs(float(min(values)))
    # User-defined binary credit: at most16m is full credit; above16m is zero.
    score=direction_score(worst)
    index=min(range(len(values)),key=lambda i:values[i])
    return score,values,index

def repair(states,api):
    points=[s.center.point for s in states];xy=np.array([[p.x,p.y] for p in points]);yaw=np.array([s.center.heading for s in states])
    times=np.asarray([s.time_point.time_us for s in states],float)/1e6
    dt=np.mean(np.diff(times))*1e6;n_horizon=max(1,round(1e6/dt))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        old=get_route(api,points)
    original_progress=Direction._extract_metric(points,old,n_horizon)
    original_worst=int(np.argmin(original_progress));original_score=direction_score(min(original_progress))
    fresh=[];lanes=[];invalid=set()
    for i,p in enumerate(points):
        objects=api.get_all_map_objects(p,Layer.LANE)+api.get_all_map_objects(p,Layer.LANE_CONNECTOR)
        fresh.append({o.id:o for o in objects})
        valid=[]
        for o in objects:
            if o.layer!=Layer.LANE:continue
            f=feature(o,p,points[max(0,i-1)],yaw[i],None)
            if f is None:invalid.add(o.id)
            else:valid.append((f['distance_m'],o.id))
        # Spatial lane anchors do not use heading; a real opposing lane stays an opposing anchor.
        lanes.append(min(valid)[1] if valid else None)

    @lru_cache(maxsize=None)
    def connected(edge_id,lane_id):
        if edge_id==lane_id:return True
        if not lane_id:return False
        # Both directions are considered. This does not assume the car obeys traffic flow.
        for attribute in ['incoming_edges','outgoing_edges']:
            todo=[(edge_id,0)];seen={edge_id}
            while todo:
                ident,depth=todo.pop()
                if depth>=MATCH_PARAMETERS['connector_graph_hops']:continue
                for neighbor in getattr(api.edges[ident],attribute):
                    if neighbor.id==lane_id:return True
                    if neighbor.id not in seen and neighbor.layer==Layer.LANE_CONNECTOR:
                        seen.add(neighbor.id);todo.append((neighbor.id,depth+1))
        return False

    def support(edge_id,i):
        anchor_ids=[]
        for direction in [-1,1]:
            for j in range(i,i+direction*(MATCH_PARAMETERS['anchor_horizon_frames']+1),direction):
                if not 0<=j<len(points):break
                if lanes[j]:anchor_ids.append(lanes[j]);break
        return sum(connected(edge_id,lane_id) for lane_id in set(anchor_ids)),sorted(set(anchor_ids))

    corrected=[list(r) for r in old];changes=[];remaining=[]
    for i,route in enumerate(old):
        if not route:continue
        chosen=route[0]
        # Keep true lane occupancy, regardless of heading or score.
        if chosen.layer!=Layer.LANE_CONNECTOR:continue
        prev=points[max(0,i-1)];delta=xy[i]-xy[max(0,i-1)];step=float(np.linalg.norm(delta))
        if step<=MATCH_PARAMETERS['min_step_m']:continue
        motion=math.atan2(delta[1],delta[0])
        # A car reversing on its actual lane must not be relabelled onto another direction.
        if angle(motion,yaw[i])>=MATCH_PARAMETERS['max_aligned_angle_deg']:continue
        f=feature(chosen,points[i],prev,yaw[i],motion)
        if f is None:invalid.add(chosen.id);continue
        opposing=f['motion_error_deg']>MATCH_PARAMETERS['min_opposing_angle_deg'] and f['projected_step_m']<-.01
        if not opposing:continue
        old_support,anchors=support(chosen.id,i);options=[]
        for edge in fresh[i].values():
            if edge.id==chosen.id:continue
            g=feature(edge,points[i],prev,yaw[i],motion)
            if g is None:invalid.add(edge.id);continue
            aligned=g['motion_error_deg']<60. and g['heading_error_deg']<60. and g['projected_step_m']>.01
            if not aligned:continue
            gain=f['distance_m']-g['distance_m'];new_support,_=support(edge.id,i)
            # Strong spatial evidence is mandatory. Graph continuity is a bounded
            # tie-break, since a real lane change need not follow the old connector.
            # Native LANE membership has priority over a broad connector polygon.
            if gain<.5:continue
            g.update(geometry_improvement_m=gain,graph_support=new_support)
            options.append((edge,g))
        if not options:
            remaining.append(dict(frame=i,selected=f,reason='No geometrically closer, aligned, graph-supported containing alternative'))
            continue
        edge,g=min(options,key=lambda item:(item[0].layer!=Layer.LANE,item[1]['distance_m']-.25*item[1]['graph_support'],item[1]['heading_error_deg'],item[0].id))
        corrected[i]=[edge]
        changes.append(dict(frame=i,time_s=round(i*dt/1e6,3),xy=xy[i].tolist(),old=f,new=g,old_graph_support=old_support,
                            lane_anchors=anchors,reason='Opposing overlapping connector replaced by closer containing native lane/connector; native graph is bounded supporting evidence, permitting physical lane changes'))
    score,values,worst=window_score(points,corrected,n_horizon,times)
    unmatched = [i for i, route in enumerate(corrected) if not route]
    if unmatched and score != 0.:
        score = None
    audit=dict(original_direction_score=original_score,corrected_direction_score=score,changed_frames=len(changes),changes=changes,
        original_worst_window_m=float(original_progress[original_worst]),original_worst_frame=original_worst,
        corrected_worst_window_m=float(values[worst]),corrected_worst_frame=worst,
        original_route_ids=[[o.id for o in r] for r in old],corrected_route_ids=[[o.id for o in r] for r in corrected],
        invalid_baseline_ids=sorted(invalid),remaining_opposing_connector_frames=remaining,unmatched_frames=unmatched,
        native_lane_assignments_preserved=all([o.id for o in a]==[o.id for o in b] for a,b in zip(old,corrected) if a and a[0].layer==Layer.LANE),
        thresholds=dict(window_seconds=1.,full_score_at_or_below_m=16.,zero_score_above_m=16.),matching_parameters=MATCH_PARAMETERS)
    assert audit['native_lane_assignments_preserved']
    return score,audit
