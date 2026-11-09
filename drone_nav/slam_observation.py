"""Causal NumPy GPS-free odometry/depth-map test surrogate, not a SLAM system.

Only heading-frame sensor measurements enter this module. A simulator adapter
may supply simulator velocity/orientation as a declared noisy VIO stand-in;
world positions, live true goal-relative vectors and scene geometry are never
accepted. The mission goal is registered once in the launch-local frame.

Heading axes are x forward, y left, z up. The persistent 64 m square map uses
launch-local axes, with launch position at its centre. Its egocentric 8 m raster
has 0.25 m cells, robot at [16,16], forward toward decreasing row and left toward
decreasing column. Channels are occupied, observed free, visited; all zero means
unknown. Occupied evidence is retained in this static-world surrogate, and takes
precedence over free evidence. No pixels beyond a measured ray are cleared.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import math
import numpy as np

SLAM_OBSERVATION_CONTRACT = 'simulated-noisy-vio-localgoal13-visibledepth-map3x32-v1'
CONTRACT = SLAM_OBSERVATION_CONTRACT


def _wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def _rotation(yaw):
    c,s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s],[s,c]], dtype=np.float64)


def _vector(value, width, name):
    value=np.asarray(value,dtype=np.float64)
    if value.shape!=(width,) or not np.isfinite(value).all():
        raise ValueError(f'{name} must contain {width} finite values')
    return value


@dataclass(frozen=True)
class SlamConfig:
    """Fixed nonzero noise defaults; units are metres, seconds and radians."""
    velocity_bias_std: float=.01
    velocity_noise_std: float=.015
    yaw_rate_bias_std: float=.003
    yaw_increment_noise_std: float=.002
    altitude_bias_std: float=.015
    altitude_noise_std: float=.01
    grid_size: int=256
    resolution: float=.25
    ego_size: int=32
    max_ray_vertical_ratio: float=.08
    obstacle_half_height: float=.35

    def __post_init__(self):
        for name in ('velocity_bias_std','velocity_noise_std','yaw_rate_bias_std',
                     'yaw_increment_noise_std','altitude_bias_std','altitude_noise_std'):
            value=getattr(self,name)
            if not math.isfinite(value) or value<0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.grid_size!=256 or self.ego_size!=32 or self.resolution!=.25:
            raise ValueError('This version requires a 256-cell map, 32-cell ego grid and .25 m cells')
        if (not math.isfinite(self.max_ray_vertical_ratio) or not 0<self.max_ray_vertical_ratio<=.08
                or not math.isfinite(self.obstacle_half_height) or not 0<self.obstacle_half_height<=.35):
            raise ValueError('Mapping rays must use the conservative horizontal slice')

    @classmethod
    def zero_noise(cls):
        """Explicit deterministic geometry/causality test configuration."""
        return replace(cls(),velocity_bias_std=0.,velocity_noise_std=0.,
            yaw_rate_bias_std=0.,yaw_increment_noise_std=0.,altitude_bias_std=0.,altitude_noise_std=0.)


class SimulatedSlam:
    def __init__(self, config=None):
        self.config=SlamConfig() if config is None else config
        if not isinstance(self.config,SlamConfig): raise TypeError('Expected SlamConfig')
        self._ready=False

    def reset(self, goal_local_xy, seed, *, goal_altitude=1., initial_altitude=1., initial_yaw=0.):
        """Register the mission once, expressed in launch-heading local metres."""
        goal=_vector(goal_local_xy,2,'goal_local_xy')
        if type(seed) is not int or seed<0: raise ValueError('Seed must be a nonnegative integer')
        if not all(math.isfinite(v) for v in (goal_altitude,initial_altitude,initial_yaw)):
            raise ValueError('Initial orientation and altitudes must be finite')
        self._goal=goal.copy()
        self._goal_altitude=float(goal_altitude)
        self._rng=np.random.default_rng(seed)
        self._seed=seed
        c=self.config
        self._velocity_bias=self._rng.normal(0.,c.velocity_bias_std,3)
        self._yaw_rate_bias=float(self._rng.normal(0.,c.yaw_rate_bias_std))
        self._altitude_bias=float(self._rng.normal(0.,c.altitude_bias_std))
        self._velocity_sample_noise=self._rng.normal(0.,c.velocity_noise_std,3)
        self._altitude_sample_noise=float(self._rng.normal(0.,c.altitude_noise_std))
        self._position=np.zeros(2,dtype=np.float64)
        self._yaw=0.
        self._last_measured_yaw=float(initial_yaw)
        self._velocity=np.zeros(3,dtype=np.float64)
        self._rpy=np.zeros(3,dtype=np.float64)
        self._angular_velocity=np.zeros(3,dtype=np.float64)
        self._altitude=float(initial_altitude)+self._altitude_bias
        self._grid=np.zeros((3,c.grid_size,c.grid_size),dtype=np.float32)
        self._elapsed=0.
        self._updated=False
        self._ready=True
        self._mark_visited(self._position,self._position)
        return self.observation()

    def update(self, body_velocity, rpy, angular_velocity, altitude, dt, rays_body, hits):
        """Consume one current sensor sample; no future data or simulator pose.

        ``body_velocity`` and ``rays_body`` use heading-only rotation, rather
        than tilted roll/pitch axes. ``rpy`` is measured orientation; initial_yaw
        anchors its yaw to launch. Local yaw accumulates wrapped measurement
        increments plus seeded drift. Velocity is current-sample noisy odometry,
        integrated over dt using midpoint estimated heading. Altitude is a noisy
        independent altitude measurement. Reset GRU/mapper only per flight.

        Depth endpoints are relative to the body origin (a camera adapter must
        account for its extrinsics). ``hits=False`` denotes a finite measured
        max-range ray. Sloped rays are ignored; accepted rays clear free space
        only until they leave the +/-0.35 m slice. Occupancy requires a hit within
        that slice. dt=0 refreshes changed sensors/rays (including disturbances)
        without integration or a new random draw. Repeated identical zero-time
        measurements are idempotent; the adapter caches repeated camera frames.
        """
        if not self._ready: raise RuntimeError('Reset before updating SLAM')
        velocity=_vector(body_velocity,3,'body_velocity')
        orientation=_vector(rpy,3,'rpy')
        angular=_vector(angular_velocity,3,'angular_velocity')
        rays=np.asarray(rays_body,dtype=np.float64)
        hit=np.asarray(hits)
        if rays.ndim!=2 or rays.shape[1]!=3 or not np.isfinite(rays).all():
            raise ValueError('rays_body must be finite Nx3 measured endpoints')
        if hit.shape!=(len(rays),) or hit.dtype!=np.bool_:
            raise ValueError('hits must be a boolean vector matching rays')
        if not math.isfinite(dt) or dt<0 or dt>1. or not math.isfinite(altitude):
            raise ValueError('Finite altitude and dt between zero and one second required')
        c=self.config
        previous_position=self._position.copy()
        old_yaw=self._yaw
        yaw_delta=_wrap(orientation[2]-self._last_measured_yaw)
        yaw_noise=float(self._rng.normal(0.,c.yaw_increment_noise_std))*math.sqrt(dt) if dt>0 else 0.
        self._yaw=_wrap(old_yaw+yaw_delta+self._yaw_rate_bias*dt+yaw_noise)
        self._last_measured_yaw=float(orientation[2])
        if dt>0:
            self._velocity_sample_noise=self._rng.normal(0.,c.velocity_noise_std,3)
            self._altitude_sample_noise=float(self._rng.normal(0.,c.altitude_noise_std))
        self._velocity=velocity+self._velocity_bias+self._velocity_sample_noise
        midpoint=old_yaw+.5*_wrap(self._yaw-old_yaw)
        self._position+=_rotation(midpoint)@self._velocity[:2]*dt
        self._rpy=np.array([orientation[0],orientation[1],self._yaw])
        self._angular_velocity=angular.copy()
        self._altitude=float(altitude)+self._altitude_bias+self._altitude_sample_noise
        self._elapsed+=dt
        self._mark_visited(previous_position,self._position)
        self._map_rays(rays,hit)
        self._updated=True
        return self.observation()

    def _cell(self, point):
        return np.floor(np.asarray(point)/self.config.resolution+1e-9).astype(np.int64)+self.config.grid_size//2

    @staticmethod
    def _line(start,end):
        """Integer Bresenham cells, inclusive, ordered from sensor to endpoint."""
        x,y=map(int,start); last_x,last_y=map(int,end)
        dx,dy=abs(last_x-x),abs(last_y-y)
        sx=1 if x<last_x else -1; sy=1 if y<last_y else -1
        error=dx-dy
        while True:
            yield x,y
            if x==last_x and y==last_y: break
            twice=2*error
            if twice>-dy: error-=dy; x+=sx
            if twice<dx: error+=dx; y+=sy

    def _inside(self, cell):
        return 0<=cell[0]<self.config.grid_size and 0<=cell[1]<self.config.grid_size

    def _mark_visited(self, start,end):
        for cell in self._line(self._cell(start),self._cell(end)):
            if self._inside(cell): self._grid[2,cell[0],cell[1]]=1.

    def _map_rays(self,rays,hits):
        c=self.config
        rotation=_rotation(self._yaw)
        origin=self._cell(self._position)
        # A measured ray beyond the persistent map is clipped to its range;
        # iterating at most 512 cells also bounds a maliciously huge sensor ray.
        limit=c.grid_size*c.resolution*math.sqrt(2.)
        for ray,hit in zip(rays,hits):
            horizontal=float(np.linalg.norm(ray[:2]))
            if horizontal<1e-8 or abs(float(ray[2]))/horizontal>=c.max_ray_vertical_ratio: continue
            fraction=min(1.,c.obstacle_half_height/max(abs(float(ray[2])),1e-12),limit/horizontal)
            endpoint=self._position+rotation@(ray[:2]*fraction)
            end=self._cell(endpoint)
            cells=list(self._line(origin,end))
            occupied=bool(hit and abs(float(ray[2]))<=c.obstacle_half_height and fraction==1.)
            for cell in cells[:-1] if occupied or fraction<1. else cells:
                if self._inside(cell) and self._grid[0,cell[0],cell[1]]==0:
                    self._grid[1,cell[0],cell[1]]=1.
            if occupied and self._inside(cells[-1]):
                cell=cells[-1]
                self._grid[0,cell[0],cell[1]]=1.
                self._grid[1,cell[0],cell[1]]=0.

    def observation(self):
        """Copies only estimated telemetry/map; privileged state is unavailable."""
        if not self._ready: raise RuntimeError('Reset before reading SLAM')
        goal_body=_rotation(-self._yaw)@(self._goal-self._position)
        state=np.concatenate((goal_body,[self._goal_altitude-self._altitude],self._velocity,
            self._rpy,self._angular_velocity,[self._altitude])).astype(np.float32)
        c=self.config
        row,col=np.indices((c.ego_size,c.ego_size))
        body=np.stack(((c.ego_size//2-row)*c.resolution,
                       (c.ego_size//2-col)*c.resolution),axis=-1)
        local=body@_rotation(self._yaw).T+self._position
        cells=self._cell(local)
        valid=((cells>=0)&(cells<c.grid_size)).all(axis=-1)
        raster=np.zeros((3,c.ego_size,c.ego_size),dtype=np.float32)
        raster[:,valid]=self._grid[:,cells[...,0][valid],cells[...,1][valid]]
        return {'state':state,'map':raster}

    def metadata(self):
        return {'observation_contract':CONTRACT,'simulator_only':True,
            'surrogate':'noisy heading-velocity dead reckoning; not visual SLAM or hardware validation',
            'mission_goal':'registered once in launch-heading local xy; fixed goal altitude',
            'student_inputs':['estimated_state13','visible_depth_map3x32'],
            'state_order':['estimated_goal_heading_xyz','estimated_heading_velocity_xyz',
                'measured_roll_pitch_estimated_localyaw','measured_angular_velocity_xyz','estimated_altitude'],
            'map_channels':['occupied','observed_free','visited'],
            'map_axes':'robot[16,16]; forward decreases row; left decreases column',
            'map_memory':'256x256 launch-local grid at .25 m; outside grid unknown, no wrapping',
            'mapping_sensor':'only supplied rendered depth endpoints and hit masks; no obstacle geometry',
            'noise':asdict(self.config),'seed':self._seed if self._ready else None}
