"""Integer tensor-core linear; retain the original quantizer and FP32 epilogue."""
import torch,triton
import triton.language as tl
from lightop.quant import per_token_quant_int8
@triton.jit
def kernel(X,W,XS,WS,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 r=tl.arange(0,16);c=tl.program_id(0)*BN+tl.arange(0,BN);q=tl.arange(0,BK)
 acc=tl.zeros((16,BN),tl.int32)
 for offset in range(0,K,BK):
  k=offset+q
  a=tl.load(X+r[:,None]*K+k[None,:],(r[:,None]<M)&(k[None,:]<K),other=0)
  b=tl.load(W+k[:,None]+c[None,:]*K,(k[:,None]<K)&(c[None,:]<N),other=0)
  acc=tl.dot(a,b,acc,out_dtype=tl.int32)
 sx=tl.load(XS+r,r<M,other=0);sw=tl.load(WS+c,c<N,other=0)
 out=acc.to(tl.float32)*(sx[:,None]*sw[None,:])
 tl.store(Y+r[:,None]*N+c[None,:],out,(r[:,None]<M)&(c[None,:]<N))
def run(x,w,ws,bn=32,bk=128,warps=4):
 k,n=w.shape;m=x.shape[0];q,sx=per_token_quant_int8(x);out=torch.empty((m,n),device=x.device,dtype=x.dtype)
 kernel[(triton.cdiv(n,bn),)](q,w,sx,ws,out,M=m,N=n,K=k,BN=bn,BK=bk,num_warps=warps,num_stages=1,enable_fp_fusion=False)
 return out
