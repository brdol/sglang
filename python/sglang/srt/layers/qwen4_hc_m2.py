"""Two-row HC with original kernels/dtypes and tuned output tiling."""
import torch,triton
from sglang.srt.layers.hc_mix_triton import _hc_down_partial,_hc_reduce_silu,_hc_up_mix

def run(x,down,up,hc=4,hs=2560):
 partial=torch.empty((20,2,320),device=x.device,dtype=torch.float32)
 activated=torch.empty((2,320),device=x.device,dtype=x.dtype)
 output=torch.empty((2,hs),device=x.device,dtype=x.dtype)
 _hc_down_partial[(20,20)](x,down,partial,ROWS=2,K=10240,RANK=320,BK=512,BN=16,num_warps=4,num_stages=1)
 _hc_reduce_silu[(5,)](partial,activated,ROWS=2,RANK=320,CHUNKS=20,S=32,HC=hc,num_warps=4,num_stages=1)
 _hc_up_mix[(80,)](x,activated,up,output,ROWS=2,HS=hs,RANK=320,HC=hc,BJ=32,BR=64,num_warps=4,num_stages=1)
 return output
