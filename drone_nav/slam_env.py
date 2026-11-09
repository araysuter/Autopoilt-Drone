"""GPS-free *sensor-surrogate* experiment, not an implementation of visual SLAM.

RGB and forward depth share one rendered camera. Only visible depth samples enter
mapping. Simulated body velocity/IMU/altimeter measurements drive dead reckoning;
no world position or live simulator goal vector enters student observations.
The unchanged simulated low-level controller still uses ideal physical sensors.
"""
from io import BytesIO
import numpy as np
from .velocity_control import VelocityEnv, world_to_heading
from .slam_observation import SimulatedSlam
from .slam_model import MODEL_CONTRACT


def depth_rays(depth, rotation, yaw, *, max_range=8.):
    """Unproject rendered depth; forward x, left y, up z in heading frame."""
    depth = np.asarray(depth)
    if depth.shape != (224,224) or not np.isfinite(depth).all():
        raise ValueError('Finite 224px rendered depth required')
    rows,cols = np.meshgrid(np.arange(2,224,4),np.arange(2,224,4),indexing='ij')
    d=depth[rows,cols].reshape(-1)
    forward=.03*25./(25.-(25.-.03)*d)
    rays=np.stack((np.ones_like(forward),1.-2.*(cols.reshape(-1)+.5)/224.,
                   1.-2.*(rows.reshape(-1)+.5)/224.),axis=1)
    c,s=np.cos(yaw),np.sin(yaw)
    world_to_body=np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    transform=world_to_body@rotation
    directions=np.einsum('ni,ji->nj',rays,transform)
    horizontal=np.linalg.norm(directions[:,:2],axis=1)
    keep=(np.abs(directions[:,2])/horizontal < .04)
    directions=directions[keep];forward=forward[keep];d=d[keep]
    ranges=forward*np.linalg.norm(directions,axis=1)
    hits=(d < .999999)&(ranges < max_range)
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    endpoints=directions*np.minimum(ranges,max_range)[:,None]
    endpoints+=(transform@np.array([.06,0,.025]))[None]
    return endpoints,hits


class SlamEnv(VelocityEnv):
    def __init__(self,**kwargs):
        self.slam=None;self._slam_ready=False;self._slam_cached=None
        super().__init__(**kwargs)

    def reset(self,seed=None,family=None):
        self._slam_ready=False;self._slam_cached=None
        super().reset(seed=seed,family=family)
        # One launch-local mission instruction. Not a continuously perfect fix.
        goal_local=world_to_heading(self.goal[:2]-self.raw[:2],self.raw[9])
        self.slam=SimulatedSlam()
        self.slam.reset(goal_local,seed=int(seed or 0)+9100000,
                        goal_altitude=float(self.goal[2]),initial_altitude=float(self.raw[2]),
                        initial_yaw=float(self.raw[9]))
        self._slam_time=0.;self._slam_render=-1;self._slam_ready=True
        return self._observation()

    def _camera(self):
        p=self.p
        rotation=np.asarray(p.getMatrixFromQuaternion(self.raw[3:7])).reshape(3,3)
        eye=self.raw[:3]+rotation@np.array([.06,0,.025])
        result=p.getCameraImage(224,224,
            viewMatrix=p.computeViewMatrix(eye,eye+rotation[:,0],rotation[:,2]),
            projectionMatrix=p.computeProjectionMatrixFOV(90,1.,.03,25.),
            renderer=p.ER_TINY_RENDERER,physicsClientId=self.client)
        rgb=np.asarray(result[2],dtype=np.uint8).reshape(224,224,4)[...,:3]
        stream=BytesIO();self.Image.fromarray(rgb).save(stream,format='JPEG',quality=self.jpeg_quality)
        stream.seek(0)
        with self.Image.open(stream) as decoded:self._frame=np.asarray(decoded.convert('RGB')).copy()
        self._rays,self._hits=depth_rays(np.asarray(result[3]).reshape(224,224),rotation,self.raw[9])
        self._frame_timestamp=self._ticks*self.dt;self.camera_renders+=1
        return self._frame

    def _observation(self):
        if not self._slam_ready:
            # Internal reset calls only; never returned to student or saved.
            return super()._observation()
        if self._slam_render != self.camera_renders:
            t=self._ticks*self.dt
            vel=np.r_[world_to_heading(self.raw[10:12],self.raw[9]),self.raw[12]]
            rotation=np.asarray(self.p.getMatrixFromQuaternion(self.raw[3:7])).reshape(3,3)
            gyro=rotation.T@self.raw[13:16]
            self._slam_cached=self.slam.update(vel,self.raw[7:10],gyro,
                float(self.raw[2]),t-self._slam_time,self._rays,self._hits)
            self._slam_time=t;self._slam_render=self.camera_renders
        return dict(frame=self._frame,state=self._slam_cached['state'].copy(),
                    map=self._slam_cached['map'].copy(),timestamp=self._ticks*self.dt,
                    frame_timestamp=self._frame_timestamp,episode_start=self.steps==0)

    def settings(self):
        return {**super().settings(),'contract':MODEL_CONTRACT,
            'sensor_surrogate':'rendered-depth plus noisy body-velocity/IMU/altimeter dead-reckoning; no loop closure',
            'map_shape':[3,32,32],'map_channels':['occupied','observed_free','visited'],
            'mission_goal':'registered once in launch-local coordinates; no GPS fixes',
            'depth':'same forward camera 90deg, horizontal slice, maximum8m, ideal simulated range',
            'controller_assumption':'unchanged simulator controller uses ideal motion/altitude sensors; not real GPS-denied proof'}
