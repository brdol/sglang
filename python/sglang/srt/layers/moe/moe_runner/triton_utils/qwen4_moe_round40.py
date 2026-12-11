"""Candidates: packed integer dots and explicitly preserved old route sum order."""
import torch,triton
import triton.language as tl
from lightop.quant import per_token_quant_int8
from sglang.srt.layers.moe.moe_runner.triton_utils import qwen4_int8_moe70 as old

@triton.jit
def _row(V,I:tl.constexpr,BC:tl.constexpr):
 return tl.reshape(tl.gather(V,tl.full((1,BC),I,tl.int32),0),(BC,))

@triton.jit
def _dot4(A,B):
 return tl.inline_asm_elementwise('v_dot4_i32_i8 $0, $1, $2, 0',constraints='=v,v,v',args=(A,B),dtype=tl.int32,is_pure=True,pack=1)

@triton.jit
def down(X,W,S,XS,IDS,RW,Y,K:tl.constexpr,N:tl.constexpr,E:tl.constexpr,T:tl.constexpr,BC:tl.constexpr,PACK:tl.constexpr,EXPLICIT:tl.constexpr):
 row=tl.program_id(1);r=tl.arange(0,16);c=tl.program_id(0)*BC+tl.arange(0,BC)
 e=tl.load(IDS+row*T+r,r<T,other=-1);valid=(r<T)&(e>=0)&(e<E);e=tl.maximum(e,0)
 if PACK:
  p=tl.arange(0,64);xp=X.to(tl.pointer_type(tl.int32));wp=W.to(tl.pointer_type(tl.int32))
  a=tl.load(xp+(row*T+r[:,None])*(N//4)+p[None,:],valid[:,None]&(p[None,:]<N//4),other=0)
  b=tl.load(wp+((e[:,None,None]*K+c[None,:,None])*(N//4)+p[None,None,:]),valid[:,None,None]&(c[None,:,None]<K)&(p[None,None,:]<N//4),other=0)
  acc=tl.sum(_dot4(b,a[:,None,:]),2).to(tl.float32)
 else:
  p=tl.arange(0,256)
  a=tl.load(X+(row*T+r[:,None])*N+p[None,:],valid[:,None]&(p[None,:]<N),other=0).to(tl.int32)
  b=tl.load(W+((e[:,None,None]*K+c[None,:,None])*N+p[None,None,:]),valid[:,None,None]&(c[None,:,None]<K)&(p[None,None,:]<N),other=0).to(tl.int32)
  acc=tl.sum(b*a[:,None,:],2).to(tl.float32)
 sx=tl.load(XS+row*T+r,valid,other=0);sw=tl.load(S+e[:,None]*K+c[None,:],valid[:,None]&(c[None,:]<K),other=0);rw=tl.load(RW+row*T+r,valid,other=0)
 v=(acc*(sx[:,None]*sw)*rw[:,None]).to(Y.dtype.element_ty).to(tl.float32)
 if EXPLICIT:
  p0=((_row(v,0,BC)+_row(v,4,BC))+_row(v,8,BC))+_row(v,12,BC)
  p1=((_row(v,1,BC)+_row(v,5,BC))+_row(v,9,BC))+_row(v,13,BC)
  p2=((_row(v,2,BC)+_row(v,6,BC))+_row(v,10,BC))+_row(v,14,BC)
  p3=((_row(v,3,BC)+_row(v,7,BC))+_row(v,11,BC))+_row(v,15,BC)
  result=(p0+p2)+(p1+p3)
 else:
  result=tl.sum(tl.sum(tl.reshape(v,(4,4,BC)),0),0)
 tl.store(Y+row*K+c,result,c<K)

def run(x,w1,w2,s1,s2,rw,ids,inplace=False,mode='fused',bn=32,bk=256,gw=4,bc=8,dw=4,pack=True,explicit=True):
 e,twon,k=w1.shape;n=twon//2;m,t=ids.shape
 raw=torch.empty((m*t,twon),device=x.device,dtype=x.dtype)
 if mode=='packed':
  q,scale=per_token_quant_int8(x)
  old._qpack_gate[(m*t,triton.cdiv(twon,bn))](q,w1,s1,scale,ids,raw,K=k,N=n,E=e,TOPK=t,BN=bn,BK=bk,num_warps=gw,num_stages=1,enable_fp_fusion=False)
 else:
  old._fused_gate[(m*t,triton.cdiv(n,bn))](x,w1,s1,ids,raw,K=k,N=n,E=e,TOPK=t,BN=bn,BK=bk,QR=triton.next_power_of_2(k),num_warps=gw,num_stages=1,enable_fp_fusion=False)
 q=torch.empty((m*t,n),device=x.device,dtype=torch.int8);scale=torch.empty((m*t,1),device=x.device,dtype=torch.float32)
 old._silu_quant[(m*t,)](raw,q,scale,N=n,BN=256,num_warps=4,enable_fp_fusion=False)
 out=x if inplace else torch.empty_like(x)
 down[(triton.cdiv(k,bc),m)](q,w2,s2,scale,ids,rw,out,K=k,N=n,E=e,T=t,BC=bc,PACK=pack,EXPLICIT=explicit,num_warps=dw,num_stages=1,enable_fp_fusion=False)
 return out
