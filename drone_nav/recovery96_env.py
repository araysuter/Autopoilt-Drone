"""Versioned capture/hold simulator task and privileged recovery demonstrations.

Student inputs remain causal rendered RGB/depth and noisy local odometry. The
teacher, goal qualification and scenario safety checks alone use simulator pose.
Low-drift VIO is a declared simulated sensor assumption, not real SLAM evidence.
"""
import numpy as np
from .slam96_env import SlamEnv
from .slam96_observation import SimulatedSlam, SlamConfig
from .recovery96_model import MODEL_CONTRACT
from .velocity_control import (VelocityEnv, VelocityExpert, physical_velocity_action,
    normalized_velocity_action, heading_to_world, world_to_heading, segment_aabb_clearance)
from .attitude_sim import wrapped
from .scenes import segment_clear
from .recovery_teacher import RecoveryTeacher

SENSOR_PROFILES=('low-drift','legacy-stress')
OBSERVATION_CONTRACT='simulated-lowdrift-vio-localgoal13-visibledepth-map3x96-v2'
EXPERT_CONTRACT='geometry-route-damped-goal-capture-hold-v2'
GOAL_DISTANCE_M=.22
GOAL_SPEED_M_S=.08
GOAL_HOLD_STEPS=20


def sensor_config(profile):
    if profile=='legacy-stress': return SlamConfig()
    if profile!='low-drift': raise ValueError('Unknown simulated VIO noise profile')
    return SlamConfig(velocity_bias_std=.0002,velocity_noise_std=.003,
        yaw_rate_bias_std=.00006,yaw_increment_noise_std=.0002)


class RecoverySlam(SimulatedSlam):
    def __init__(self,noise_profile='low-drift'):
        self.noise_profile=noise_profile
        super().__init__(sensor_config(noise_profile))

    def metadata(self):
        return {**super().metadata(),
            'observation_contract':OBSERVATION_CONTRACT if self.noise_profile=='low-drift' else 'simulated-originalnoise-vio-localgoal13-visibledepth-map3x96-stress-v2',
            'noise_profile':self.noise_profile}


class RecoveryEnv(SlamEnv):
    def __init__(self, *, noise_profile='low-drift', **kwargs):
        sensor_config(noise_profile)
        self.noise_profile=noise_profile
        self._goal_hold_steps=0
        super().__init__(**kwargs)

    def reset(self,seed=None,family=None,scenario=None):
        """Apply optional physical launch scenario before the mapper exists.

        ``scenario`` is a mapping or callable(env)->mapping, allowing collection
        to derive a safe near-goal launch from the generated scene. Supported
        fields: position_world_xyz, yaw, velocity_world_xyz,
        angular_velocity_world_xyz, label. Unknown fields are rejected.
        """
        self._slam_ready=False;self._slam_cached=None;self.slam=None
        self._goal_hold_steps=0
        VelocityEnv.reset(self,seed=seed,family=family)
        self.initial_scenario={'label':'baseline'}
        if isinstance(scenario,str): scenario=recovery_scenario(self,scenario)
        if callable(scenario): scenario=scenario(self)
        if scenario is not None: self._apply_initial_scenario(scenario)
        goal_local=world_to_heading(self.goal[:2]-self.raw[:2],self.raw[9])
        self.slam=RecoverySlam(self.noise_profile)
        self.slam.reset(goal_local,seed=int(seed or 0)+9100000,
            goal_altitude=float(self.goal[2]),initial_altitude=float(self.raw[2]),initial_yaw=float(self.raw[9]))
        self._slam_time=0.;self._slam_render=-1;self._slam_ready=True
        return self._observation()

    def _apply_initial_scenario(self,scenario):
        allowed={'position_world_xyz','yaw','velocity_world_xyz','angular_velocity_world_xyz','label'}
        if not isinstance(scenario,dict) or set(scenario)-allowed: raise ValueError('Invalid initial scenario fields')
        def vector(name,default):
            result=np.asarray(scenario.get(name,default),dtype=float)
            if result.shape!=(3,) or not np.isfinite(result).all(): raise ValueError(f'Invalid scenario {name}')
            return result
        position=vector('position_world_xyz',self.raw[:3])
        velocity=vector('velocity_world_xyz',self.raw[10:13])
        angular=vector('angular_velocity_world_xyz',self.raw[13:16])
        yaw=float(scenario.get('yaw',self.raw[9]))
        if not np.isfinite(yaw): raise ValueError('Invalid scenario yaw')
        xmin,xmax,ymin,ymax=self.scene.bounds
        if not(xmin+.4<position[0]<xmax-.4 and ymin+.4<position[1]<ymax-.4 and .5<position[2]<1.5):
            raise ValueError('Initial scenario violates safe bounds')
        if np.linalg.norm(velocity)>1.5 or np.linalg.norm(angular)>2.:
            raise ValueError('Initial scenario velocity exceeds declared safety bounds')
        if not segment_clear(position[:2],position[:2],self.scene,.4):
            raise ValueError('Initial scenario violates obstacle clearance')
        old=self.raw.copy();p=self.p;body=int(self.aviary.DRONE_IDS[0])
        def apply(pos,quat,vel,ang):
            p.resetBasePositionAndOrientation(body,pos.tolist(),quat.tolist(),physicsClientId=self.client)
            p.resetBaseVelocity(body,linearVelocity=vel.tolist(),angularVelocity=ang.tolist(),physicsClientId=self.client)
            self.aviary._updateAndStoreKinematicInformation()
            self.raw=np.asarray(self.aviary._getDroneStateVector(0),dtype=float)
            p.performCollisionDetection(physicsClientId=self.client)
        apply(position,np.asarray(p.getQuaternionFromEuler([0.,0.,yaw])),velocity,angular)
        if p.getContactPoints(bodyA=body,physicsClientId=self.client):
            apply(old[:3],old[3:7],old[10:13],old[13:16])
            raise ValueError('Initial scenario physically collides; restored original pose')
        self._yaw_target=wrapped(yaw)
        self.integral_attitude=np.zeros(3)
        self.initial_scenario={key:(value.tolist() if isinstance(value,np.ndarray) else value)
            for key,value in dict(label=scenario.get('label','custom'),position_world_xyz=position,
                yaw=yaw,velocity_world_xyz=velocity,angular_velocity_world_xyz=angular).items()}
        self._camera()

    def teacher_clearance(self):
        return clearance_xy(self.scene,self.raw[:2])

    def _goal_capture(self,distance,collision,outside):
        speed=float(np.linalg.norm(self.raw[10:12]))
        qualified=distance<GOAL_DISTANCE_M and speed<GOAL_SPEED_M_S and not collision and not outside
        self._goal_hold_steps=self._goal_hold_steps+1 if qualified else 0
        return self._goal_hold_steps>=GOAL_HOLD_STEPS,speed

    def step(self,action):
        # Versioned copy of the velocity physics loop: do not call its legacy
        # step, which terminates the flight as soon as it enters the goal radius.
        self._check_ready()
        command=physical_velocity_action(action);applied=normalized_velocity_action(command)
        desired_world_xy=heading_to_world(command[:2],self.raw[9])
        before=np.linalg.norm(self.goal-self.raw[:3])
        collision,saturated,rpm_history,attitude_history=False,False,[],[]
        start_tick=self._ticks
        for _ in range(self.substeps):
            attitude=self._velocity_attitude(desired_world_xy,command[2])
            self._yaw_target=wrapped(self._yaw_target+command[2]*self.dt)
            rpm,clipped=self._attitude_rpm(attitude);saturated|=clipped
            attitude_history.append(attitude.tolist());rpm_history.append(rpm.copy())
            raw,_,_,_,_=self.aviary.step(rpm.reshape(1,4))
            self.raw=np.asarray(raw[0],dtype=np.float64);self._ticks+=1
            if self.p.getContactPoints(bodyA=int(self.aviary.DRONE_IDS[0]),physicsClientId=self.client):
                collision=True;break
        self.steps+=1;self._camera()
        distance=float(np.linalg.norm(self.goal-self.raw[:3]))
        altitude=bool(self.raw[2]<.5 or self.raw[2]>1.5)
        xmin,xmax,ymin,ymax=self.scene.bounds
        outside=bool(altitude or not(xmin<self.raw[0]<xmax and ymin<self.raw[1]<ymax))
        success,speed=self._goal_capture(distance,collision,outside)
        terminated=bool(collision or success or outside)
        truncated=bool(self.steps>=self.max_steps and not terminated);self._done=terminated or truncated
        info=dict(success=bool(success),collision=collision,out_of_bounds=outside,altitude_violation=altitude,
            distance=distance,horizontal_speed=speed,goal_hold_steps=self._goal_hold_steps,steps=self.steps,
            simulation_time=self._ticks*self.dt,physics_ticks=self._ticks-start_tick,
            applied_action=applied.tolist(),physical_action=command.tolist(),
            desired_world_velocity_xy=desired_world_xy.tolist(),attitude_commands=attitude_history,
            motor_rpm=np.asarray(rpm_history).tolist(),motor_saturated=saturated,simulator_only=True)
        return self._observation(),float(before-distance),terminated,truncated,info

    def settings(self):
        return {**super().settings(),'contract':MODEL_CONTRACT,
            'observation_contract':OBSERVATION_CONTRACT if self.noise_profile=='low-drift' else 'simulated-originalnoise-vio-localgoal13-visibledepth-map3x96-stress-v2',
            'noise_profile':self.noise_profile,'noise':sensor_config(self.noise_profile).__dict__,
            'goal_distance_m':GOAL_DISTANCE_M,'goal_horizontal_speed_m_s':GOAL_SPEED_M_S,
            'goal_consecutive_hold_steps':GOAL_HOLD_STEPS,'goal_hold_seconds':1.,
            'teacher_contract':EXPERT_CONTRACT,'sensor_claim':'simulated VIO assumption; not visual SLAM'}


class RecoveryExpert(VelocityExpert):
    """Privileged route away from goal; damped position capture near a clear goal.

    In goal capture the world velocity command opposes measured momentum before
    reaching the goal and can reverse in heading coordinates without turning the
    camera away. Zero command holds a sufficiently slow, centred arrival.
    """
    def action(self):
        env=self.env;delta=env.goal[:2]-env.raw[:2];distance=float(np.linalg.norm(delta))
        if distance<=1.2 and segment_clear(env.raw[:2],env.goal[:2],env.scene,.4):
            velocity=env.raw[10:12]
            if distance<.10 and np.linalg.norm(velocity)<.06:
                desired=np.zeros(2);mode='zero-hold'
            else:
                desired=1.0*delta-.8*velocity;mode='damped-goal-capture'
                speed=np.linalg.norm(desired);desired*=min(1.,.4/max(speed,1e-9))
            heading=world_to_heading(desired,env.raw[9])
            # Preserve current camera heading during braking/reverse; angular
            # velocity feedback damps a seeded yaw-rate recovery disturbance.
            yaw_rate=float(np.clip(-.6*env.raw[15],-.8,.8))
            return normalized_velocity_action(np.r_[heading,yaw_rate]),{
                'valid':True,'reason':mode,'velocity_teacher_contract':EXPERT_CONTRACT,
                'privileged_teacher_only':True}
        action,status=super().action()
        return action,{**status,'velocity_teacher_contract':EXPERT_CONTRACT,'reason':status.get('reason','geometry-route')}


def clearance_xy(scene,xy):
    """Privileged collection safety diagnostic; never a student observation."""
    xy=np.asarray(xy,dtype=float)
    xmin,xmax,ymin,ymax=scene.bounds
    values=[xy[0]-xmin,xmax-xy[0],xy[1]-ymin,ymax-xy[1]]
    values.extend(segment_aabb_clearance(xy,xy,obstacle) for obstacle in scene.obstacles)
    return float(min(values))


def recovery_scenario(env,name):
    """Deterministic safe route-derived launches for each generated layout.

    No scene is replaced or searched by seed. If the requested layout cannot
    provide a qualified origin, raise and preserve the failed attempt record.
    Geometry is used only for demonstration/evaluation registration, not inputs.
    """
    if name=='baseline': return None
    if name not in ('near-goal-overshoot','cross-track-late-correction','dagger'):
        raise ValueError('Unknown recovery scenario')
    goal=np.asarray(env.goal[:2]);route=np.asarray(env.route)[:,:2]
    if name=='dagger':
        # Require real physical distance, not a route index: long final route
        # segments can otherwise place a midpoint inside the goal-capture guard.
        # Three metres reserves >1.5 m travel over a forty-step prefix at the
        # maximum diagonal command plus a conservative capture-guard margin.
        candidates=[]
        for start,end in zip(route[:-1],route[1:]):
            direction=end-start
            length=float(np.linalg.norm(direction))
            if length<1e-9: continue
            direction=direction/length
            normal=np.array([-direction[1],direction[0]])
            # Dense arc sampling avoids skipping the clear interior of a short
            # corridor segment. Small route-relative offsets can recover margin
            # around conservative graph corners; each is requalified below.
            for fraction in np.linspace(0.,1.,max(2,int(np.ceil(length/.2))+1)):
                for lateral in (0.,.2,-.2,.4,-.4):
                    point=start+fraction*(end-start)+lateral*normal
                    distance=float(np.linalg.norm(point-goal))
                    if 3.<=distance<=5.:
                        candidates.append((abs(distance-3.5),point,direction))
        candidates.sort(key=lambda candidate:candidate[0])
        teacher=RecoveryTeacher(env.scene,clearance=.4)
        qualified=[]
        for _,point,direction in candidates:
            if clearance_xy(env.scene,point)<.8 or not segment_clear(point,point,env.scene,.4):
                continue
            _,status=teacher.waypoints(np.r_[point,1.])
            cost=status.get('routecost_m')
            if not status['valid'] or cost is None or not 3.<=cost<=5.: continue
            qualified.append((abs(cost-3.5),point,direction))
        if qualified:
            _,point,direction=min(qualified,key=lambda candidate:candidate[0])
            return dict(label=name,position_world_xyz=[*point,1.],
                yaw=float(np.arctan2(direction[1],direction[0])+.35),
                velocity_world_xyz=[*(.25*direction),0.])
        raise ValueError('No safe DAgger launch on registered layout')
    # Search deterministic approach directions on the same goal neighbourhood.
    approach=goal-route[-2] if len(route)>1 else np.array([1.,0.])
    angle=float(np.arctan2(approach[1],approach[0]))
    for offset in (0.,.2,-.2,.4,-.4,.8,-.8,1.2,-1.2,np.pi/2,-np.pi/2,2.,-2.,np.pi):
        direction=np.array([np.cos(angle+offset),np.sin(angle+offset)])
        left=np.array([-direction[1],direction[0]])
        for distance in (.85,1.,.65,1.15):
            point=goal+distance*direction if name=='near-goal-overshoot' else goal-distance*direction+.25*left
            required_clearance=.65 if name=='near-goal-overshoot' else .45
            if (clearance_xy(env.scene,point)<required_clearance
                    or not segment_clear(point,goal,env.scene,.4)): continue
            if name=='near-goal-overshoot':
                # Already past the target, travelling outward with the goal
                # behind the camera: a real brake/reverse recovery example.
                yaw=float(np.arctan2(direction[1],direction[0]))
                velocity=.55*direction
            else:
                yaw=float(np.arctan2(direction[1],direction[0])+.6)
                velocity=.25*direction+.5*left
            return dict(label=name,position_world_xyz=[*point,1.],yaw=yaw,
                velocity_world_xyz=[*velocity,0.])
    raise ValueError('No safe near-goal recovery launch on registered layout')
