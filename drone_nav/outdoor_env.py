"""Real PyBullet/PID geometric-teacher rollouts in three outdoor scene families.

The saved wall student has not been trained or evaluated in these environments.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .sim import VisualDroneEnv, FRAME_COUNT, ACTION_LIMITS
from .scenes import SCENE_VERSION, generate_scene, plan_route, segment_clear


class OutdoorDroneEnv(VisualDroneEnv):
    scene_version = SCENE_VERSION

    def __init__(self, family='grove', max_steps=1200, jpeg_quality=75,
                 initial_position_jitter=0., initial_yaw_jitter=0.):
        super().__init__(max_steps=max_steps, jpeg_quality=jpeg_quality,
                         initial_position_jitter=initial_position_jitter,
                         initial_yaw_jitter=initial_yaw_jitter)
        self.family = family

    def reset(self, seed=None, family=None):
        self.scene=generate_scene(0 if seed is None else seed, family or self.family)
        self.family=self.scene.family
        self.route=np.asarray(plan_route(self.scene,clearance=.4),dtype=float)
        self.goal=np.array([*self.scene.goal,1.])
        rng=np.random.default_rng(seed)
        offset=rng.uniform(-self.initial_position_jitter,self.initial_position_jitter,3)
        offset[2]=np.clip(offset[2],-.1,.1)
        yaw=float(rng.uniform(-self.initial_yaw_jitter,self.initial_yaw_jitter))
        self.aviary.INIT_XYZS=np.array([[*self.scene.start,1.]])+offset
        self.aviary.INIT_RPYS=np.array([[0.,0.,yaw]])
        raw,_=self.aviary.reset(seed=seed)
        self.raw=np.asarray(raw[0],dtype=np.float64)
        self.controller.reset()
        self.steps=self._ticks=0
        self._yaw_target=yaw
        self._done=False
        self._ready=True
        self.obstacle_ids=[]
        for obj in self.scene.obstacles:
            if obj.kind=='box':
                ident=self._box([obj.x,obj.y,obj.height/2],[obj.half_x,obj.half_y,obj.height/2],[.7,.43,.22,1])
            else:
                p=self.p
                shape=p.createCollisionShape(p.GEOM_CYLINDER,radius=obj.half_x,height=obj.height,physicsClientId=self.client)
                visual=p.createVisualShape(p.GEOM_CYLINDER,radius=obj.half_x,length=obj.height,rgbaColor=[.45,.34,.2,1] if obj.kind=='tree' else [.5,.54,.58,1],physicsClientId=self.client)
                ident=p.createMultiBody(baseMass=0,baseCollisionShapeIndex=shape,baseVisualShapeIndex=visual,basePosition=[obj.x,obj.y,obj.height/2],physicsClientId=self.client)
                if obj.kind=='tree':
                    canopy=p.createVisualShape(p.GEOM_SPHERE,radius=.8,rgbaColor=[.12,.36,.16,1],physicsClientId=self.client)
                    crown=p.createCollisionShape(p.GEOM_SPHERE,radius=.8,physicsClientId=self.client)
                    self.obstacle_ids.append(p.createMultiBody(baseMass=0,baseCollisionShapeIndex=crown,baseVisualShapeIndex=canopy,basePosition=[obj.x,obj.y,obj.height+.5],physicsClientId=self.client))
            self.obstacle_ids.append(ident)
        self._box([*self.scene.goal,.025],[.25,.25,.025],[.1,.85,.15,1],collision=False)
        self.frames.clear();self.frame_times.clear()
        first=self._camera()
        for _ in range(FRAME_COUNT):
            self.frames.append(first.copy());self.frame_times.append(0.)
        return self._observation()

    def teacher_action(self):
        """Privileged replanning teacher with conservative, collision-clear lookahead.

        Current position connects to the farthest visible route waypoint. A limited
        lookahead and low speed reduce PID corner overshoot; observations stay RGB
        plus the original 13-state contract, with no obstacle or waypoint fields.
        """
        self._check_ready()
        pos=self.raw[:2]
        target=None
        for waypoint in reversed(self.route):
            if segment_clear(pos,waypoint,self.scene,.3):
                target=waypoint
                break
        if target is None:
            # A learner can leave the planner's inflated free space. There is no
            # verified route segment from this position: command horizontal
            # braking and altitude hold rather than inventing a goal shortcut.
            # This is a stop fallback, not recovery or a guarantee against
            # collisions caused by existing momentum.
            return np.array([0., 0., np.clip(1.2*(1.-self.raw[2]), -.5, .5), 0.],
                            dtype=np.float32)
        delta=np.r_[target-pos,1.-self.raw[2]]
        distance=np.linalg.norm(delta)
        velocity=delta*min(1.2,.48/max(distance,1e-9))
        yaw_goal=np.arctan2(velocity[1],velocity[0]) if np.linalg.norm(velocity[:2])>.03 else self.raw[9]
        error=(yaw_goal-self.raw[9]+np.pi)%(2*np.pi)-np.pi
        return np.clip(np.r_[velocity,np.clip(1.5*error,-.8,.8)],-ACTION_LIMITS,ACTION_LIMITS).astype(np.float32)

    def step(self, action):
        self._check_ready()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("action must contain four finite values")
        action = np.clip(action, -ACTION_LIMITS, ACTION_LIMITS)
        previous_distance = np.linalg.norm(self.goal - self.raw[:3])
        collision = False
        for _ in range(self.substeps):
            self._yaw_target += action[3] * self.dt
            # Integrate yaw into an attitude target: rate input alone is only a
            # derivative feed-forward in DSLPID, not a yaw-rate tracking interface.
            self._yaw_target = (self._yaw_target + np.pi) % (2 * np.pi) - np.pi
            rpm, _, _ = self.controller.computeControl(self.dt,
                cur_pos=self.raw[:3], cur_quat=self.raw[3:7],
                cur_vel=self.raw[10:13], cur_ang_vel=self.raw[13:16],
                target_pos=self.raw[:3], target_vel=action[:3],
                target_rpy=np.array([0., 0., self._yaw_target]),
                target_rpy_rates=np.array([0., 0., action[3]]))
            raw, _, _, _, _ = self.aviary.step(rpm.reshape(1, 4))
            self.raw = np.asarray(raw[0], dtype=np.float64)
            self._ticks += 1
            contacts = self.p.getContactPoints(bodyA=int(self.aviary.DRONE_IDS[0]),
                                              physicsClientId=self.client)
            if contacts:
                collision = True
                break
        self.steps += 1
        self.frames.append(self._camera())
        self.frame_times.append(self._ticks * self.dt)
        distance = float(np.linalg.norm(self.goal - self.raw[:3]))
        success = distance < .22
        altitude_violation = bool(self.raw[2] < .5 or self.raw[2] > 1.5)
        out_of_bounds = bool(altitude_violation or
                             abs(self.raw[1]) > 7. or self.raw[0] < 0. or self.raw[0] > 20.)
        terminated = bool(collision or success or out_of_bounds)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self._done = terminated or truncated
        reward = float(previous_distance - distance - .002 + 5 * success - 5 * collision - 3 * out_of_bounds)
        info = {"success": bool(success), "collision": collision,
                "out_of_bounds": out_of_bounds, "altitude_violation": altitude_violation, "distance": distance,
                "steps": self.steps, "simulation_time": self._ticks * self.dt}
        return self._observation(), reward, terminated, truncated, info


def evaluate(family, episodes=3, first_seed=1000, max_steps=1200):
    results=[]
    with OutdoorDroneEnv(family=family,max_steps=max_steps) as env:
        for seed in range(first_seed,first_seed+episodes):
            env.reset(seed)
            while True:
                _,_,term,trunc,info=env.step(env.teacher_action())
                if term or trunc: break
            results.append({'seed':seed,'family':family,'obstacle_count':len(env.scene.obstacles),
                            'route_waypoints':len(env.route),**info})
    return {'scene_version':SCENE_VERSION,'controller':'privileged geometric teacher + DSLPIDControl + PyBullet dynamics',
            'student_evaluated':False,'episodes':results,
            'success_rate':sum(row['success'] for row in results)/len(results)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',choices=('grove','yard','slalom'),default='grove')
    parser.add_argument('--episodes',type=int,default=3)
    parser.add_argument('--first-seed',type=int,default=1000)
    parser.add_argument('--max-steps',type=int,default=1200)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.episodes<1 or args.max_steps<1: parser.error('episodes and max-steps must be positive')
    if args.output.exists(): parser.error('Choose a new output file')
    result=evaluate(args.family,args.episodes,args.first_seed,args.max_steps)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'success_rate':result['success_rate']}))


if __name__=='__main__':main()
