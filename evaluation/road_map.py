"""Expose saved simulation lane polygons and topology to nuPlan metrics."""
import math
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree
from shapely.affinity import translate
from head_engine.maps.driving_surface import driving_surface

from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.abstract_map_objects import Lane, LaneConnector
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer


class Baseline:
    def __init__(self, points):
        self.linestring = LineString(points)
        self.length = self.linestring.length
        self.discrete_path = [StateSE2(float(x), float(y), 0.) for x, y in points]

    def get_nearest_arc_length_from_position(self, point):
        return self.linestring.project(Point(point.x, point.y))

    def get_nearest_pose_from_position(self, point):
        distance = self.get_nearest_arc_length_from_position(point)
        p = self.linestring.interpolate(distance)
        a = self.linestring.interpolate(max(0., distance - .01))
        b = self.linestring.interpolate(min(self.length, distance + .01))
        return StateSE2(p.x, p.y, math.atan2(b.y-a.y, b.x-a.x))


class Surface:
    def __init__(self, identity, polygon):
        self.id, self.polygon = str(identity), polygon

    def contains_point(self, point):
        return self.polygon.covers(Point(point.x, point.y))


class SavedEdge(Surface):
    def __init__(self, api, identity, feature, offset):
        self.api, self.feature = api, feature
        points = np.asarray(feature['polyline'], float)[:, :2] + offset
        self.baseline_path = Baseline(points)
        polygon = Polygon(np.asarray(feature['polygon'], float)[:, :2] + offset,
                          [np.asarray(ring, float)[:, :2] + offset for ring in feature.get('holes', [])])
        if not polygon.is_valid or polygon.is_empty:
            raise ValueError('评测车道多边形无效：' + str(identity))
        super().__init__(identity, polygon)

    def _neighbors(self, key):
        return [self.api.edges[str(identity)] for identity in self.feature.get(key, [])
                if str(identity) in self.api.edges]

    @property
    def incoming_edges(self):
        return self._neighbors('entry_lanes')

    @property
    def outgoing_edges(self):
        return self._neighbors('exit_lanes')

    @property
    def speed_limit_mps(self):
        return None  # The selected score does not use an assumed speed limit.

    def get_roadblock_id(self):
        return self.id

    def parent(self):
        return self


class SavedLane(SavedEdge):
    layer = Layer.LANE


class SavedConnector(SavedEdge):
    layer = Layer.LANE_CONNECTOR


Lane.register(SavedLane)
LaneConnector.register(SavedConnector)


class RoadMap:
    def __init__(self, features, offset=(0., 0.), dataset=None):
        self.map_name = 'head_saved_simulation_map'
        self.edges = {}
        intersections = []
        for identity, feature in features.items():
            if (feature.get('source_layer') == 'intersection' or feature.get('type') == 'INTERSECTION') and 'polygon' in feature:
                polygon = Polygon(np.asarray(feature['polygon'], float)[:, :2] + offset,
                                  [np.asarray(ring, float)[:, :2] + offset for ring in feature.get('holes', [])])
                if polygon.is_empty or not polygon.is_valid:
                    raise ValueError('评测交叉口多边形无效：' + str(identity))
                intersections.append(Surface(identity, polygon))
            if feature.get('type', '').startswith('LANE_') and 'polyline' in feature and 'polygon' in feature:
                connector = feature.get('source_layer') == 'lane_connector' or feature.get('type') == 'LANE_CONNECTOR'
                edge = (SavedConnector if connector else SavedLane)(self, identity, feature, np.asarray(offset))
                self.edges[edge.id] = edge
        if not self.edges:
            raise ValueError('评测缺少带多边形及中心线的车道。')
        lanes = [edge for edge in self.edges.values() if edge.layer == Layer.LANE]
        connectors = [edge for edge in self.edges.values() if edge.layer == Layer.LANE_CONNECTOR]
        surface = translate(driving_surface(features, dataset), xoff=float(offset[0]), yoff=float(offset[1]))
        self.layers = {Layer.LANE: lanes, Layer.LANE_CONNECTOR: connectors, Layer.ROADBLOCK: lanes,
                       Layer.ROADBLOCK_CONNECTOR: connectors, Layer.INTERSECTION: intersections,
                       Layer.DRIVABLE_AREA: [Surface('drivable', surface)]}
        self.indices = {layer: STRtree([obj.polygon for obj in objects]) for layer, objects in self.layers.items()}

    def reference_route_map(self, reference):
        """Bind an independent reference to a continuous lane-baseline chain.

        East500's generator permits coincident, tangent-compatible lane ends
        (0.15 m / 45 degrees), while exporting the original unmodified topology.
        Recover those geometric continuations in a progress-only map. A crossing
        or overlapping polygon is never sufficient evidence for a new edge.
        Global sequence matching avoids choosing a random overlapping turn from
        the spatial index before the reference's intended branch becomes clear.
        """
        reference = np.asarray(reference, float)
        graph, joins = {}, {}
        for identity, edge in self.edges.items():
            points = np.asarray(edge.baseline_path.linestring.coords)
            u = points[-1] - points[-2]
            graph[identity] = set()
            for target, other in self.edges.items():
                if identity == target:
                    continue
                following = np.asarray(other.baseline_path.linestring.coords)
                v = following[1] - following[0]
                if min(np.linalg.norm(u), np.linalg.norm(v)) <= 1e-8:
                    continue
                gap = float(np.linalg.norm(points[-1] - following[0]))
                angle = abs(math.degrees(math.atan2(u[0]*v[1]-u[1]*v[0], float(u@v))))
                if gap > .15 or angle >= 45.:
                    continue
                graph[identity].add(target)
                joins[identity, target] = dict(from_lane=identity, to_lane=target,
                    gap_m=gap, heading_change_deg=angle,
                    kind='source_declared' if target in {e.id for e in edge.outgoing_edges}
                         else 'endpoint_geometry_supported')

        # Minimize total squared centerline distance subject to forward lane
        # continuity. No observed ego trajectory is used to choose this chain.
        costs, parents = {}, []
        motion = np.gradient(reference, axis=0)
        for index, xy in enumerate(reference):
            p = Point(*xy)
            point = StateSE2(float(xy[0]), float(xy[1]), 0.)
            candidates = self.get_all_map_objects(point, Layer.LANE) + self.get_all_map_objects(point, Layer.LANE_CONNECTOR)
            next_costs, previous = {}, {}
            for edge in candidates:
                heading = edge.baseline_path.get_nearest_pose_from_position(point).heading
                if np.linalg.norm(motion[index]) > 1e-5 and float(motion[index] @ [math.cos(heading), math.sin(heading)]) < 0.:
                    continue
                distance = edge.baseline_path.linestring.distance(p)
                if index == 0:
                    next_costs[edge.id], previous[edge.id] = distance**2, None
                    continue
                options = [(cost, identity) for identity, cost in costs.items()
                           if identity == edge.id or edge.id in graph[identity]]
                if options:
                    cost, identity = min(options)
                    next_costs[edge.id], previous[edge.id] = cost + distance**2, identity
            if not next_costs:
                return None, dict(status='no_supported_reference_chain', first_unmatched_frame=index)
            costs = next_costs
            parents.append(previous)
        identity = min(costs, key=lambda key: (costs[key], key))
        sequence = []
        for previous in reversed(parents):
            sequence.append(identity)
            identity = previous[identity]
        sequence.reverse()
        chain = [identity for index, identity in enumerate(sequence) if not index or identity != sequence[index-1]]
        if len(chain) != len(set(chain)):
            return None, dict(status='repeated_lane_requires_occurrence_mapping', lane_ids=chain)

        # Clone only the matched route objects. The source map and the map used
        # for collision, TTC, road and direction checks remain untouched.
        result = object.__new__(RoadMap)
        result.map_name = self.map_name + '_reference_route'
        result.edges = {}
        for index, identity in enumerate(chain):
            edge = self.edges[identity]
            clone = object.__new__(type(edge))
            clone.__dict__ = dict(edge.__dict__)
            clone.api = result
            clone.feature = dict(edge.feature, entry_lanes=chain[index-1:index] if index else [],
                                 exit_lanes=chain[index+1:index+2])
            result.edges[identity] = clone
        lanes = [edge for edge in result.edges.values() if edge.layer == Layer.LANE]
        connectors = [edge for edge in result.edges.values() if edge.layer == Layer.LANE_CONNECTOR]
        result.layers = dict(self.layers)
        result.layers.update({Layer.LANE: lanes, Layer.ROADBLOCK: lanes,
                              Layer.LANE_CONNECTOR: connectors, Layer.ROADBLOCK_CONNECTOR: connectors})
        result.indices = {layer: STRtree([obj.polygon for obj in objects]) for layer, objects in result.layers.items()}
        return result, dict(status='reference_chain_recovered', lane_ids=chain,
            joins=[joins[a,b] for a,b in zip(chain, chain[1:])],
            max_reference_centerline_distance_m=max(self.edges[identity].baseline_path.linestring.distance(Point(*xy))
                for identity, xy in zip(sequence, reference)),
            endpoint_tolerance_m=.15, maximum_join_heading_deg=45.,
            source_map_modified=False, scope='progress_metrics_only', turn_permission_inferred=False)

    def get_all_map_objects(self, point, layer):
        p = Point(point.x, point.y)
        return [self.layers[layer][int(index)] for index in self.indices[layer].query(p)
                if self.layers[layer][int(index)].polygon.covers(p)]

    def get_one_map_object(self, point, layer):
        objects = self.get_all_map_objects(point, layer)
        return objects[0] if objects else None

    def get_map_object(self, identity, layer):
        return next(obj for obj in self.layers[layer] if obj.id == identity)

    def is_in_layer(self, point, layer):
        return bool(self.get_all_map_objects(point, layer))

    def get_distance_to_nearest_map_object(self, point, layer):
        p = Point(point.x, point.y)
        obj = min(self.layers[layer], key=lambda obj: obj.polygon.distance(p))
        return obj.id, obj.polygon.distance(p)
