"""Only replace the 72 core directions AFTER original carrier construction."""
import hashlib,torch
from settings import ROOT,sha
from breadth_engine import Engine as OriginalEngine
SUFFIXES=('attention.self.query','attention.self.key','attention.self.value','attention.output.dense','intermediate.dense','output.dense')
def core_names(layers=12):return [f'roberta.encoder.layer.{i}.{s}.weight' for i in range(layers) for s in SUFFIXES]  # G0: layers from model config (base 12, large 24)
def tensor_sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
class Engine(OriginalEngine):
 def __init__(self,net,row,loss_fn):
  super().__init__(net,row,loss_fn)
  L=int(net.config.num_hidden_layers);names=core_names(L);assert len(names)==6*L
  self.original_projector_hashes={n:tensor_sha(self.carrier.projectors[n].proj_matrix) for n in names}
  mode=row['core_direction'];assert mode in ('random','K1','K1u')
  if mode!='random':
   assert row['method']=='F';path=ROOT/row['core_direction_file'];assert sha(path)==row['core_direction_sha256']
   loaded=torch.load(path,map_location='cpu',weights_only=True);assert set(loaded)==set(names)
   for name in names:
    obj=self.carrier.projectors[name];assert loaded[name].shape==obj.proj_matrix.shape
    obj.proj_matrix=loaded[name].to(device=obj.proj_matrix.device,dtype=obj.proj_matrix.dtype)
  self.actual_projector_hashes={n:tensor_sha(self.carrier.projectors[n].proj_matrix) for n in names}
 def manifest(self):
  return dict(core_direction=self.row['core_direction'],blocks=super().manifest(),original_projectors=self.original_projector_hashes,actual_projectors=self.actual_projector_hashes)
def build(net,row,loss_fn):return Engine(net,row,loss_fn)
