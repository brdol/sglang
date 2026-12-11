import torch,triton
import triton.language as tl
from triton.language.extra import libdevice
@triton.jit
def _silu_gemv(RAW,W,WS,Y,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,ROUND:tl.constexpr):
 row=tl.program_id(1);n=tl.program_id(0)*BN+tl.arange(0,BN);k=tl.arange(0,BK)
 gate=tl.load(RAW+row*(2*K)+k,k<K,other=0).to(tl.float32)
 up=tl.load(RAW+row*(2*K)+K+k,k<K,other=0).to(tl.float32)
 act=gate*tl.sigmoid(gate)
 if ROUND:act=act.to(RAW.dtype.element_ty).to(tl.float32)
 val=(act*up).to(RAW.dtype.element_ty).to(tl.float32)
 amax=tl.maximum(tl.max(tl.abs(val)),1e-10)
 q=libdevice.nearbyint(val*(127/amax)).to(tl.int8).to(tl.int32)
 w=tl.load(W+n[:,None]*K+k[None,:],(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.int32)
 acc=tl.sum(w*q[None,:],1).to(tl.float32)
 scale=tl.load(WS+n,n<N,other=0)
 tl.store(Y+row*N+n,acc*((amax/127)*scale),n<N)
def run(raw,w,ws,bn=16,warps=4,round_act=False):
 k,n=w.shape
 out=torch.empty((raw.shape[0],n),device=raw.device,dtype=raw.dtype)
 _silu_gemv[(triton.cdiv(n,bn),raw.shape[0])](raw,w,ws,out,N=n,K=k,BN=bn,BK=triton.next_power_of_2(k),ROUND=round_act,num_warps=warps,enable_fp_fusion=False)
 return out
