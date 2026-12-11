import torch,triton
import triton.language as tl
@triton.jit
def _down(x,w,out,K:tl.constexpr,R:tl.constexpr,HC:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 n=tl.program_id(0)*BN+tl.arange(0,BN);r=tl.arange(0,BK)
 a=tl.load(x+r,r<K,other=0).to(tl.float32)
 b=tl.load(w+n[:,None]*K+r[None,:],(n[:,None]<R)&(r[None,:]<K),other=0).to(tl.float32)
 v=tl.sum(b*a[None,:],1)/HC
 tl.store(out+n,(v*tl.sigmoid(v)).to(x.dtype.element_ty),n<R)
@triton.jit
def _up(x,z,w,out,R:tl.constexpr,H:tl.constexpr,HC:tl.constexpr,BN:tl.constexpr,BR:tl.constexpr):
 n=tl.program_id(0)*BN+tl.arange(0,BN);r=tl.arange(0,BR);g=tl.arange(0,HC)
 a=tl.load(z+r,r<R,other=0).to(tl.float32)
 b=tl.load(w+(g[:,None,None]*H+n[None,:,None])*R+r[None,None,:],(n[None,:,None]<H)&(r[None,None,:]<R),other=0).to(tl.float32)
 v=tl.sum(b*a[None,None,:],2)
 residual=tl.load(x+g[:,None]*H+n[None,:],n[None,:]<H,other=0).to(tl.float32)
 result=tl.sum(tl.sigmoid(v)*residual,0)/HC
 tl.store(out+n,result,n<H)

def run(x,down,up,hc,hs,bn=1,upbn=8):
 rank=down.shape[0];k=x.shape[1];assert len(x)==1
 z=torch.empty((1,rank),device=x.device,dtype=x.dtype);out=torch.empty((1,hs),device=x.device,dtype=x.dtype)
 _down[(triton.cdiv(rank,bn),)](x,down,z,K=k,R=rank,HC=hc,BN=bn,BK=triton.next_power_of_2(k),num_warps=8)
 _up[(triton.cdiv(hs,upbn),)](x,z,up,out,R=rank,H=hs,HC=hc,BN=upbn,BR=triton.next_power_of_2(rank),num_warps=8)
 return out
