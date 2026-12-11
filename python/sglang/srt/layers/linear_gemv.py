"""BF16 M=1 matrix-vector product, FP32 multiply and reduction, no quantization."""
import torch,triton
import triton.language as tl
@triton.jit
def _gemv(x,w,bias,y,N:tl.constexpr,K:tl.constexpr,BIAS:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 n=tl.program_id(0)*BN+tl.arange(0,BN);k=tl.arange(0,BK)
 a=tl.load(x+k,k<K,other=0).to(tl.float32)
 b=tl.load(w+n[:,None]*K+k[None,:],(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.float32)
 v=tl.sum(b*a[None,:],1)
 if BIAS:v+=tl.load(bias+n,n<N,other=0).to(tl.float32)
 tl.store(y+n,v,n<N)

def run(x,w,bias=None,bn=None,warps=4):
 n,k=w.shape
 if x.shape[0] == 2 and (n,k) == (62080,2560) and os.getenv("SGLANG_QWEN4_M2_LM", "0") == "1":
  from sglang.srt.layers.qwen4_lm_m2 import run as m2_run
  return m2_run(x,w)
 if bn is None and os.getenv("SGLANG_QWEN4_LINEAR70", "0") == "1":
  bn,warps = {(62080, 2560): (1, 4)}.get((n,k),(bn,warps))
 if bn is None:bn=2 if k>=2048 and n<=1024 else (4 if k>=512 else 16)
 y=torch.empty((1,n),device=x.device,dtype=x.dtype)
 _gemv[(triton.cdiv(n,bn),)](x,w,bias if bias is not None else x,y,N=n,K=k,BIAS=bias is not None,BN=bn,BK=triton.next_power_of_2(k),num_warps=warps)
 return y

import os
_ENABLED=os.getenv('SGLANG_QWEN4_LINEAR_GEMV','0')=='1'
_LOG=os.getenv('SGLANG_QWEN4_LINEAR_LOG','0')=='1'
_SEEN=set()

def supported(x,w,bias=None):
 if not _ENABLED:return False
 valid=(x.is_cuda and x.dtype==torch.bfloat16 and w.dtype==x.dtype and x.ndim==2 and (x.shape[0]==1 or (os.getenv("SGLANG_QWEN4_M2_LM", "0")=="1" and x.shape[0]==2 and w.shape==(62080,2560) and bias is None)) and w.ndim==2 and x.is_contiguous() and w.is_contiguous() and w.shape[1]==x.shape[1] and 0<w.shape[0]<=65536 and 0<w.shape[1]<=4096 and (bias is None or (bias.is_contiguous() and bias.dtype==x.dtype and bias.shape==(w.shape[0],))))
 if valid:
  arch=getattr(torch.cuda.get_device_properties(x.device),'gcnArchName','').split(':',1)[0]
  valid=arch=='gfx928'
  if _LOG and (tuple(w.shape),valid) not in _SEEN:
   _SEEN.add((tuple(w.shape),valid));print('Qwen4 BF16 GEMV dispatch',tuple(w.shape),valid,flush=True)
 return valid
