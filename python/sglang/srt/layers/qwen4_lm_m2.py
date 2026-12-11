"""Two-row BF16 vocabulary projection; reuse each FP32 weight load for both rows."""
import torch,triton
import triton.language as tl
@triton.jit
def kern(X,W,Y,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,PAIR:tl.constexpr):
 n=tl.program_id(0)*BN+tl.arange(0,BN);k=tl.arange(0,BK)
 row=tl.program_id(1)
 w=tl.load(W+n[:,None]*K+k[None,:],(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.float32)
 x=tl.load(X+row*K+k,k<K,other=0).to(tl.float32)
 v=tl.sum(w*x[None,:],1)
 tl.store(Y+row*N+n,v,n<N)
 if PAIR:
  x1=tl.load(X+K+k,k<K,other=0).to(tl.float32);v1=tl.sum(w*x1[None,:],1)
  tl.store(Y+N+n,v1,n<N)

def run(x,w):
 out=torch.empty((2,w.shape[0]),device=x.device,dtype=x.dtype)
 kern[(triton.cdiv(w.shape[0],1),1)](x,w,out,N=w.shape[0],K=w.shape[1],BN=1,BK=4096,PAIR=True,num_warps=4)
 return out
