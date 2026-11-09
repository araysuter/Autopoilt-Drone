"""Versioned simulator recovery policy; shape-compatible weight-only warm start."""
import torch
from .slam96_model import SlamVelocityPolicy, MODEL_CONTRACT as PARENT_CONTRACT

MODEL_CONTRACT='recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2'
CONTRACT=MODEL_CONTRACT


class RecoveryPolicy(SlamVelocityPolicy):
    def metadata(self):
        return {**super().metadata(),'model_contract':MODEL_CONTRACT,
            'goal_contract':'distance<.22m and horizontal speed<.08m/s for20consecutive20Hz steps',
            'sensor_profile':'declared low-drift simulated VIO; not visual SLAM',
            'warmstart_contract':PARENT_CONTRACT}


def load_map96_warmstart(model,saved):
    """Load only exact parent weights; optimizer, RNG and epoch are never restored."""
    if not isinstance(model,RecoveryPolicy): raise TypeError('Expected RecoveryPolicy')
    if not isinstance(saved,dict) or saved.get('metadata',{}).get('model_contract')!=PARENT_CONTRACT:
        raise ValueError('Warm start requires the explicit map96 v1 parent contract')
    incoming=saved.get('model');expected=model.state_dict()
    if not isinstance(incoming,dict) or incoming.keys()!=expected.keys():
        raise ValueError('Warm start model keys differ')
    for name,target in expected.items():
        source=incoming[name]
        if (not isinstance(source,torch.Tensor) or source.shape!=target.shape
                or source.dtype!=target.dtype or not torch.isfinite(source).all()):
            raise ValueError(f'Warm start tensor differs: {name}')
    model.load_state_dict(incoming,strict=True)
    return {'kind':'weight-only-map96-v1','parent_contract':PARENT_CONTRACT,
            'parent_epoch':saved.get('epoch'),'optimizer_restored':False,'rng_restored':False}
