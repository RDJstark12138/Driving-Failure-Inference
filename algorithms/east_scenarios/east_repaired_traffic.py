"""Explicit opt-in conservative unsignalized traffic, with native IDM cars.

All actors exist at reset. Walkers follow continuous arc length, accept gaps,
and can wait; no time-indexed replay teleportation. Cars retain native physics
and IDM steering/following with conflict braking. This is a synthetic interaction
rule, not a certification of real intersection right of way.
"""
import math
import numpy as np

from .idm_traffic import AllMovingIDMManager
from metadrive.envs.scenario_env import ScenarioEnv
from metadrive.policy.base_policy import BasePolicy
from metadrive.policy.idm_policy import TrajectoryIDMPolicy
from metadrive.scenario.parse_object_state import get_idm_route

VERSION='east-conservative-interaction-v3'
DT=.1


def route_data(points):
    p=np.asarray(points,float)[:,:2]
    p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-4]]
    if len(p)<2:raise ValueError('Repaired traffic requires a nonzero continuous route')
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return p,s


def interpolate(route, progress):
    p,s=route
    return np.column_stack([np.interp(progress,s,p[:,i]) for i in (0,1)])


def projected_progress(route, position):
    p,s=route
    d=p[1:]-p[:-1]
    f=np.clip(np.sum((np.asarray(position)-p[:-1])*d,axis=1)/np.sum(d*d,axis=1),0,1)
    q=p[:-1]+f[:,None]*d
    index=int(np.argmin(np.sum((q-position)**2,axis=1)))
    return float(s[index]+f[index]*(s[index+1]-s[index]))


def conflict_distance(a,b):
    """Spatial path conflict with overlapping arrival intervals, metres ahead.

    Ego is extrapolated from actual velocity, never its future model trajectory.
    Native IDM following is supplemented for merging paths. Stationary real
    obstacles and actual lateral tracking error remain in the forecast.
    """
    horizon=6.
    if a['vru'] and a['progress']<1.5:
        horizon=min(35.,max(6.,(a['route'][1][-1]-a['progress'])/max(a['desired'],.5)+2.))
    times=np.arange(0,horizon+.01,.3 if horizon<=6 else .5)
    def future(x, initiating=False):
        speed=x['speed'] if x['ego'] or not initiating else max(.8,x['speed'],x['desired']*.65)
        if x['ego']:
            points=x['position']+times[:,None]*x['velocity']
            headings=np.full(len(times),x['heading'])
        elif speed<.1:
            points=np.tile(x['position'],(len(times),1))
            headings=np.full(len(times),x['heading'])
        else:
            points=interpolate(x['route'],x['progress']+times*speed)
            ahead=interpolate(x['route'],x['progress']+times*speed+.2)
            d=ahead-points;headings=np.arctan2(d[:,1],d[:,0])
            offset=x['position']-interpolate(x['route'],[x['progress']])[0]
            points+=np.exp(-times[:,None]/3.)*offset
            headings[0]=x['heading']
        return points,speed,headings
    pa,va,ha=future(a,True);pb,vb,hb=future(b)
    # Vehicle boxes are long; circles conservatively enclose them with a margin.
    radius=math.hypot(a['length'],a['width'])/2+math.hypot(b['length'],b['width'])/2+.8
    delta=pa[:,None,:]-pb[None,:,:]
    close=np.sum(delta*delta,axis=2)<radius*radius
    # Confirm with oriented boxes: adjacent lanes should not deadlock merely
    # because their circumscribed circles intersect.
    ua=np.column_stack([np.cos(ha),np.sin(ha)]);ub=np.column_stack([np.cos(hb),np.sin(hb)])
    na=np.column_stack([-ua[:,1],ua[:,0]]);nb=np.column_stack([-ub[:,1],ub[:,0]])
    for axis in (ua[:,None,:],na[:,None,:],ub[None,:,:],nb[None,:,:]):
        extent=(np.abs(np.sum(axis*ua[:,None,:],axis=-1))*(a['length']+1.)/2+
                np.abs(np.sum(axis*na[:,None,:],axis=-1))*(a['width']+1.)/2+
                np.abs(np.sum(axis*ub[None,:,:],axis=-1))*(b['length']+1.)/2+
                np.abs(np.sum(axis*nb[None,:,:],axis=-1))*(b['width']+1.)/2)
        close &= np.abs(np.sum(delta*axis,axis=-1))<extent
    close &= np.abs(times[:,None]-times[None,:])<=1.2
    hits=np.argwhere(close)
    if not len(hits):return None
    i,j=min(hits,key=lambda ij: (max(times[ij[0]],times[ij[1]]),sum(ij)))
    return float(times[i]*va),float(times[j]*vb),float(times[i]),float(times[j])


def should_yield(a,b,conflict):
    da,db,ta,tb=conflict
    # A stationary obstacle cannot be treated as if it will give way.
    if b['speed']<.3:return True
    if not a['vru'] and not b['vru'] and math.cos(a['heading']-b['heading'])>.9:
        forward=np.array([math.cos(a['heading']),math.sin(a['heading'])])
        return float((b['position']-a['position'])@forward)>0
    # Pedestrians/cyclists already crossing get protection; waiting actors
    # accept a safe gap rather than entering in front of an approaching car.
    if a['vru'] and a['progress']<1.5:return True
    if b['vru'] and b['progress']>=1.5:return True
    if b['vru'] and b['progress']<1.5:return False
    # Earlier arrival first, deterministic tie-break independent of model aggregate_score.
    if abs(ta-tb)>.6:return ta>tb
    # Yield to an actor approaching from one's right; equal geometry uses IDs.
    delta=b['position']-a['position']
    right=np.array([math.sin(a['heading']),-math.cos(a['heading'])])
    side=float(delta@right)
    if abs(side)>1.5:return side>0
    return a['id']>b['id']


def hold_standstill(obj,action,cap,speed):
    """Zero-speed hold after braking; don't alternate throttle/brake at rest.

    Native brake commands can produce small residual creep when the desired
    speed is almost zero. No position change or kinematic vehicle teleport is
    used; moving cars still brake normally and retain native collision_event physics.
    """
    if cap<.05 and speed<.3:
        obj.set_velocity([0.,0.])
        action[1]=0.
    return action


class ContinuousWalker(BasePolicy):
    def __init__(self,obj,track):
        super().__init__(obj)
        valid=np.asarray(track['state']['valid'],bool)
        self.route=route_data(track['state']['position'][valid])
        self.progress=0.;self.speed=0.;self.finished=False
        obj.set_static(True)

    def advance(self,cap):
        old=self.progress
        self.speed=max(0.,min(self.speed+1.*DT,max(self.speed-2.*DT,cap)))
        self.progress=min(self.route[1][-1],old+self.speed*DT)
        p=interpolate(self.route,[old,self.progress,self.progress+.1])
        heading=math.atan2(*(p[2]-p[1])[::-1])
        self.control_object.set_position(p[1])
        self.control_object.set_heading_theta(heading)
        self.control_object.set_velocity((p[1]-p[0])/DT)
        self.finished=self.progress>=self.route[1][-1]-.05


class ConservativeTrafficManager(AllMovingIDMManager):
    def before_reset(self):
        super().before_reset()
        self.routes={};self.desired={};self.release={};self.motion={};self.caps={}
        self.audit=dict(version=VERSION,late_spawn_attempts=[],blocked_births=[],yield_steps={},
                        vru_wait_steps={},travelled_m={},policy_note='Conservative gap acceptance; not mapped legal right of way')

    def _birth_check(self,identity,track):
        if identity in self.finished_ids:return False
        valid=np.asarray(track['state']['valid'],bool)
        if not valid[self.episode_step]:return False
        if self.episode_step!=0:
            self.audit['late_spawn_attempts'].append(str(identity))
            self.finished_ids.add(identity)
            return False
        pos=np.asarray(track['state']['position'][0,:2])
        heading=float(track['state']['heading'][0])
        length=float(track['state']['length'][0]);width=float(track['state']['width'][0])
        # Reject malformed reset layouts instead of silently removing traffic.
        for obj in self.engine.get_objects().values():
            if not hasattr(obj,'LENGTH') or not hasattr(obj,'WIDTH') or not hasattr(obj,'heading_theta'):continue
            delta=np.asarray(obj.position[:2])-pos
            directions=[np.array([math.cos(h),math.sin(h)]) for h in (heading,float(obj.heading_theta))]
            sides=[np.array([-v[1],v[0]]) for v in directions]
            overlap=True
            for axis in directions+sides:
                radius=(abs(axis@directions[0])*(length+.5)/2+abs(axis@sides[0])*(width+.5)/2+
                        abs(axis@directions[1])*(float(obj.LENGTH)+.5)/2+abs(axis@sides[1])*(float(obj.WIDTH)+.5)/2)
                if abs(delta@axis)>=radius:overlap=False;break
            if overlap:
                self.audit['blocked_births'].append(str(identity))
                raise ValueError('Repaired scene reset overlap: '+str(identity)+' / '+str(obj.id))
        return True

    def _register(self,identity,track):
        name=self._scenario_id_to_obj_id.get(identity)
        if name is None:return
        obj=self.engine.get_objects([name])[name]
        valid=np.asarray(track['state']['valid'],bool)
        behavior=self.engine.data_manager.current_scenario['metadata']['traffic_repair']['actors'][identity]
        origin=self.engine.data_manager.current_scenario['metadata'].get('old_origin_in_current_coordinate',[0.,0.])
        self.routes[identity]=route_data(np.asarray(behavior['route_points'])+np.asarray(origin)[:2])
        policy=self.engine.get_policy(name)
        if isinstance(policy,ContinuousWalker):
            policy.route=self.routes[identity]
        elif isinstance(policy,TrajectoryIDMPolicy):
            policy.traj_to_follow=get_idm_route(self.routes[identity][0])
            policy.routing_target_lane=policy.traj_to_follow
            policy.destination=np.asarray(policy.traj_to_follow.end)
        self.desired[identity]=float(behavior['speed_mps'])
        self.release[identity]=float(behavior['release_s'])
        self.motion[identity]=np.array(obj.position[:2])
        self.audit['travelled_m'][identity]=0.

    def spawn_vehicle(self,identity,track):
        if not self._birth_check(identity,track):return
        super().spawn_vehicle(identity,track)
        self._register(identity,track)

    def _spawn_walker(self,identity,track,kind):
        if not self._birth_check(identity,track):return
        getattr(super(),kind)(identity,track)
        name=self._scenario_id_to_obj_id.get(identity)
        if name is None:return
        obj=self.engine.get_objects([name])[name]
        self.engine.get_policy(name).destroy()
        self.add_policy(name,ContinuousWalker,obj,track)
        self._register(identity,track)
        self.assignment_evidence[identity]=dict(policy='continuous_gap_accepting_walker',version=VERSION)

    def spawn_pedestrian(self,identity,track):self._spawn_walker(identity,track,'spawn_pedestrian')
    def spawn_cyclist(self,identity,track):self._spawn_walker(identity,track,'spawn_cyclist')

    def _states(self):
        result=[]
        ego=self.ego_vehicle
        for identity,obj in [('ego',ego)]+[(i,self.engine.get_objects([n])[n]) for i,n in self._scenario_id_to_obj_id.items()]:
            is_ego=obj is ego
            policy=self.engine.get_policy(obj.name)
            vru=isinstance(policy,ContinuousWalker)
            route=None if is_ego else self.routes[identity]
            progress=0 if is_ego else policy.progress if vru else projected_progress(route,obj.position[:2])
            result.append(dict(id=identity,object=obj,policy=policy,ego=is_ego,vru=vru,route=route,progress=progress,
                desired=0 if is_ego else self.desired[identity],position=np.asarray(obj.position[:2]),
                velocity=np.asarray(obj.velocity[:2]),speed=float(np.linalg.norm(obj.velocity[:2])),
                length=float(obj.LENGTH),width=float(obj.WIDTH),heading=float(obj.heading_theta)))
        return result

    def before_step(self,*args,**kwargs):
        self._obj_to_clean_this_frame=[]
        states=self._states()
        for a in states:
            if a['ego']:continue
            identity=a['id'];p=a['policy'];cap=a['desired'];yielding=False
            if self.episode_step*DT<self.release[identity]:cap=0.
            for b in states:
                if b['id']==identity:continue
                c=conflict_distance(a,b)
                if c is None:continue
                if should_yield(a,b,c) or (c[2]<1.5 and (b['speed']<.3 or c[3]<1.5)):
                    stopping=max(0.,c[0]-2.0)
                    cap=min(cap,math.sqrt(2*1.8*stopping))
                    if a['vru'] and a['progress']<1.5:cap=0.
                    yielding=True
            self.caps[identity]=cap
            if yielding:self.audit['yield_steps'][identity]=self.audit['yield_steps'].get(identity,0)+1
            if a['vru']:
                if cap<.05:self.audit['vru_wait_steps'][identity]=self.audit['vru_wait_steps'].get(identity,0)+1
                if p.finished:self._obj_to_clean_this_frame.append(identity)
            elif isinstance(p,TrajectoryIDMPolicy):
                if p.arrive_destination:self._obj_to_clean_this_frame.append(identity);continue
                p.target_speed=max(cap,.01)*3.6
                action=p.act(True)
                if yielding and a['speed']>cap+.25:action[1]=min(action[1],-.6)
                if cap<.05:action[1]=-1.
                action=hold_standstill(a['object'],action,cap,a['speed'])
                a['object'].before_step(action)
        self.finished_ids.update(self._obj_to_clean_this_frame)

    def after_step(self,*args,**kwargs):
        # Advance existing walkers only; never jump to the script's wall-clock frame.
        for identity,name in list(self._scenario_id_to_obj_id.items()):
            p=self.engine.get_policy(name)
            if isinstance(p,ContinuousWalker) and identity not in self._obj_to_clean_this_frame:
                p.advance(self.caps.get(identity,0.))
            obj=self.engine.get_objects([name])[name]
            self.audit['travelled_m'][identity]+=float(np.linalg.norm(obj.position[:2]-self.motion[identity]))
            self.motion[identity]=np.asarray(obj.position[:2]).copy()
        result=super().after_step(*args,**kwargs)
        self.assignment_evidence['_traffic_quality']=self.audit
        return result


class ConservativeTrafficEnv(ScenarioEnv):
    def setup_engine(self):
        super().setup_engine()
        self.engine.update_manager('traffic_manager',ConservativeTrafficManager())
