"""SI-unit IDM speed targets; steering stays in the existing trajectory controller."""
import bisect
import math

from algorithms.planning.common.interface import Planner


class RuleExpertPlanner(Planner):
    def __init__(self,config=None):
        self.config=dict(target_speed_mps=3.,time_headway_s=1.5,minimum_gap_m=2.,
                         acceleration_mps2=1.5,comfortable_braking_mps2=2.,
                         maximum_braking_mps2=6.,maximum_jerk_mps3=2.,lateral_margin_m=.3,
                         lateral_acceleration_mps2=1.5,spacing_m=.5,horizon_m=30.,
                         route_end_margin_m=.2)
        self.config.update(config or {})
        for key,value in self.config.items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError('rule_expert.'+key+' must be finite and nonnegative')
        for key in ('target_speed_mps','time_headway_s','acceleration_mps2','comfortable_braking_mps2',
                    'maximum_braking_mps2','maximum_jerk_mps3','lateral_acceleration_mps2','spacing_m','horizon_m'):
            if self.config[key]<=0:raise ValueError('rule_expert.'+key+' must be positive')
        if self.config['spacing_m']<.1 or not 5<=self.config['horizon_m']<=100:
            raise ValueError('rule_expert requires spacing >= 0.1 m and horizon between 5 and 100 m')
        self.reset(None)

    def reset(self,observation):
        self._source=None;self._points=[];self._segments=[];self._distance=[];self._progress=None
        self._acceleration=0.

    def _route(self,route):
        if route is self._source:return
        points=[]
        for p in route:
            point=(float(p['x']),float(p['y']))
            if not all(math.isfinite(v) for v in point):raise ValueError('rule_expert route must be finite')
            if not points or math.dist(point,points[-1])>1e-6:points.append(point)
        if len(points)<2:raise ValueError('rule_expert needs at least two distinct route points')
        self._source=route;self._points=points;self._segments=[];self._distance=[0.];self._progress=None
        for a,b in zip(points,points[1:]):
            length=math.dist(a,b);dx=(b[0]-a[0])/length;dy=(b[1]-a[1])/length
            self._segments.append((a,dx,dy,length,math.atan2(dy,dx)))
            self._distance.append(self._distance[-1]+length)

    def _project(self,x,y,low=0.,high=math.inf,yaw=None):
        best=None
        for i,(a,dx,dy,length,heading) in enumerate(self._segments):
            start=self._distance[i]
            if start+length<low or start>high:continue
            along=max(0.,min(length,(x-a[0])*dx+(y-a[1])*dy))
            px,py=a[0]+along*dx,a[1]+along*dy
            distance=math.hypot(x-px,y-py)
            score=distance**2+(4*(1-math.cos(heading-yaw)) if yaw is not None else 0.)
            if best is None or score<best[0]:best=(score,start+along,distance,heading)
        if best is None:raise ValueError('rule_expert cannot locate the vehicle on the saved route')
        return best[1:]

    def _point(self,s):
        i=min(len(self._segments)-1,max(0,bisect.bisect_right(self._distance,s)-1))
        a,dx,dy,length,yaw=self._segments[i];d=max(0.,min(length,s-self._distance[i]))
        return a[0]+d*dx,a[1]+d*dy,yaw

    def plan(self,frame):
        self._route(frame['route']);ego=frame['ego'];cfg=self.config
        speed=max(0.,float(ego['speed']));dt=float(frame['dt'])
        if not math.isfinite(dt) or not 0<dt<=1:raise ValueError('rule_expert requires dt in (0, 1] seconds')
        low=max(0.,self._progress-2.) if self._progress is not None else 0.
        high=self._progress+max(15.,speed*dt*3+5.) if self._progress is not None else math.inf
        progress,_,_=self._project(ego['x'],ego['y'],low,high,ego['yaw']);self._progress=progress
        remaining=max(0.,self._distance[-1]-progress-cfg['route_end_margin_m'])
        desired=cfg['target_speed_mps']
        # Slow for bends before the tracker reaches them, using the saved geometry.
        for i in range(1,len(self._segments)):
            if not progress<=self._distance[i]<=progress+max(8.,speed*2.):continue
            angle=abs(math.remainder(self._segments[i][4]-self._segments[i-1][4],2*math.pi))
            curvature=angle/max(.5,(self._segments[i][3]+self._segments[i-1][3])/2)
            if curvature>1e-6:desired=min(desired,math.sqrt(cfg['lateral_acceleration_mps2']/curvature))
        acceleration=cfg['acceleration_mps2']*(1-(speed/max(desired,.01))**4)
        leader=None;gap=math.inf;leader_speed=0.
        for obj in frame.get('objects',[]):
            if obj.get('id')==ego.get('id'):continue
            s,lateral,heading=self._project(obj['x'],obj['y'],progress,min(self._distance[-1],progress+max(50.,speed*5.)))
            yaw=obj.get('yaw',heading);angle=yaw-heading
            half_length=(abs(math.cos(angle))*obj.get('length',4.5)+abs(math.sin(angle))*obj.get('width',1.8))/2
            half_width=(abs(math.sin(angle))*obj.get('length',4.5)+abs(math.cos(angle))*obj.get('width',1.8))/2
            if s<=progress or lateral>ego.get('width',1.8)/2+half_width+cfg['lateral_margin_m']:continue
            clearance=s-progress-ego.get('length',4.5)/2-half_length
            if clearance<gap:
                gap=clearance;leader=obj.get('id')
                vx=obj.get('velocity_x',obj.get('speed',0.)*math.cos(yaw))
                vy=obj.get('velocity_y',obj.get('speed',0.)*math.sin(yaw))
                leader_speed=vx*math.cos(heading)+vy*math.sin(heading)
        if leader is not None:
            desired_gap=cfg['minimum_gap_m']+max(0.,speed*cfg['time_headway_s']+
                speed*(speed-leader_speed)/(2*math.sqrt(cfg['acceleration_mps2']*cfg['comfortable_braking_mps2'])))
            acceleration-=cfg['acceleration_mps2']*(desired_gap/max(.01,gap))**2
        stopping_speed=math.sqrt(2*cfg['comfortable_braking_mps2']*remaining)
        acceleration=min(acceleration,(stopping_speed-speed)/dt)
        acceleration=max(-cfg['maximum_braking_mps2'],min(cfg['acceleration_mps2'],acceleration))
        # A lower bend/limit speed is a goal, not an instantaneous state change.
        # Keep normal acceleration continuous, including the very first command.
        change=cfg['maximum_jerk_mps3']*dt
        acceleration=max(self._acceleration-change,min(self._acceleration+change,acceleration))
        target=max(0.,speed+acceleration*dt)
        # Immediate stop requests still take priority for a close obstacle/goal.
        if gap<=cfg['minimum_gap_m'] or remaining<=.05:target=0.
        self._acceleration=max(-cfg['maximum_braking_mps2'],min(cfg['acceleration_mps2'],(target-speed)/dt))
        count=max(1,math.ceil(min(cfg['horizon_m'],self._distance[-1]-progress)/cfg['spacing_m']))
        extent=min(cfg['horizon_m'],self._distance[-1]-progress)
        trajectory=[]
        for i in range(count+1):
            distance=extent*i/count;x,y,yaw=self._point(progress+distance)
            # The shared tracker selects a point ahead of the vehicle center.
            # Apply this frame's speed command uniformly, as the SPI adapter does;
            # putting a future zero at the endpoint would stop the center early.
            trajectory.append(dict(x=x,y=y,yaw=yaw,speed=target,time=max(i*dt,distance/max(target,.5))))
        return dict(trajectory=trajectory,diagnostics=dict(algorithm='rule_expert',longitudinal='IDM',
            lateral='shared_trajectory_tracking',target_speed_mps=target,idm_acceleration_mps2=acceleration,
            leader_id=leader,leader_gap_m=gap if leader is not None else None,route_progress_m=progress,remaining_m=remaining))
