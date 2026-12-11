"""Decode W8A8 candidates. Preserve BF16 intermediates and integer dot products."""
import torch,triton
import triton.language as tl
from triton.language.extra import libdevice
from lightop.quant import per_token_quant_int8
from sgl_kernel import silu_and_mul
from sglang.srt.layers.moe.moe_runner.triton_utils.qwen4_int8_gemv import _gate_up,_down

@triton.jit
def _dot4(a,b):
 return tl.inline_asm_elementwise('v_dot4_i32_i8 $0, $1, $2, 0',constraints='=v,v,v',args=(a,b),dtype=tl.int32,is_pure=True,pack=1)

@triton.jit
def _qpack_gate(X,W,S,XS,IDS,Y,K:tl.constexpr,N:tl.constexpr,E:tl.constexpr,TOPK:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 route=tl.program_id(0);row=route//TOPK
 n=tl.program_id(1)*BN+tl.arange(0,BN);r=tl.arange(0,BK)
 expert=tl.load(IDS+route);valid=(expert>=0)&(expert<E);expert=tl.maximum(expert,0)
 xp=X.to(tl.pointer_type(tl.int32));wp=W.to(tl.pointer_type(tl.int32));acc=tl.zeros((BN,),tl.int32)
 for start in range(0,K//4,BK):
  p=start+r
  x=tl.load(xp+row*(K//4)+p,p<K//4,other=0)
  w=tl.load(wp+(expert*(2*N)+n[:,None])*(K//4)+p[None,:],valid&(n[:,None]<2*N)&(p[None,:]<K//4),other=0)
  acc+=tl.sum(_dot4(w,x[None,:]),1)
 sx=tl.load(XS+row);sw=tl.load(S+expert*(2*N)+n,valid&(n<2*N),other=0)
 tl.store(Y+route*(2*N)+n,acc.to(tl.float32)*(sx*sw),n<2*N)

@triton.jit
def _mid_down(RAW,W,S,IDS,WEIGHTS,Y,K:tl.constexpr,N:tl.constexpr,TOPK:tl.constexpr,E:tl.constexpr,BC:tl.constexpr,BR:tl.constexpr):
 row=tl.program_id(1);r=tl.arange(0,16);c=tl.program_id(0)*BC+tl.arange(0,BC);n=tl.arange(0,BR)
 expert=tl.load(IDS+row*TOPK+r,r<TOPK,other=-1);valid=(r<TOPK)&(expert>=0)&(expert<E);expert=tl.maximum(expert,0)
 gate=tl.load(RAW+(row*TOPK+r[:,None])*(2*N)+n[None,:],valid[:,None]&(n[None,:]<N),other=0).to(tl.float32)
 up=tl.load(RAW+(row*TOPK+r[:,None])*(2*N)+N+n[None,:],valid[:,None]&(n[None,:]<N),other=0).to(tl.float32)
 act=(gate*tl.sigmoid(gate)).to(RAW.dtype.element_ty).to(tl.float32)
 val=(act*up).to(RAW.dtype.element_ty).to(tl.float32)
 amax=tl.maximum(tl.max(tl.abs(val),1),1e-10)
 x=libdevice.nearbyint(val*(127/amax[:,None])).to(tl.int8).to(tl.int32)
 w=tl.load(W+((expert[:,None,None]*K+c[None,:,None])*N+n[None,None,:]),valid[:,None,None]&(c[None,:,None]<K)&(n[None,None,:]<N),other=0).to(tl.int32)
 acc=tl.sum(w*x[:,None,:],2).to(tl.float32)
 sw=tl.load(S+expert[:,None]*K+c[None,:],valid[:,None]&(c[None,:]<K),other=0);rw=tl.load(WEIGHTS+row*TOPK+r,valid,other=0)
 value=(acc*((amax/127)[:,None]*sw)*rw[:,None]).to(Y.dtype.element_ty).to(tl.float32)
 tl.store(Y+row*K+c,tl.sum(value,0),c<K)

@triton.jit
def _pack_gate(X,W,S,IDS,Y,K:tl.constexpr,N:tl.constexpr,E:tl.constexpr,TOPK:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,QR:tl.constexpr):
 route=tl.program_id(0);row=route//TOPK
 n=tl.program_id(1)*BN+tl.arange(0,BN);qr=tl.arange(0,QR)
 xa=tl.load(X+row*K+qr,qr<K,other=0).to(tl.float32)
 amax=tl.maximum(tl.max(tl.abs(xa)),1e-10);sx=amax/127
 expert=tl.load(IDS+route);valid=(expert>=0)&(expert<E);expert=tl.maximum(expert,0)
 r=tl.arange(0,BK);gate=tl.zeros((BN,),tl.int32);up=tl.zeros((BN,),tl.int32)
 wp=W.to(tl.pointer_type(tl.int32))
 for start in range(0,K//4,BK):
  p=start+r;packed=tl.zeros((BK,),tl.int32)
  for j in tl.static_range(4):
   a=tl.load(X+row*K+4*p+j,p<K//4,other=0).to(tl.float32)
   q=libdevice.nearbyint(a*(127/amax)).to(tl.int32)
   packed=packed|((q&255)<<(8*j))
  g=tl.load(wp+(expert*(2*N)+n[:,None])*(K//4)+p[None,:],valid&(n[:,None]<N)&(p[None,:]<K//4),other=0)
  u=tl.load(wp+(expert*(2*N)+N+n[:,None])*(K//4)+p[None,:],valid&(n[:,None]<N)&(p[None,:]<K//4),other=0)
  gate+=tl.sum(_dot4(g,packed[None,:]),1);up+=tl.sum(_dot4(u,packed[None,:]),1)
 sg=tl.load(S+expert*(2*N)+n,valid&(n<N),other=0);su=tl.load(S+expert*(2*N)+N+n,valid&(n<N),other=0)
 tl.store(Y+route*(2*N)+n,gate.to(tl.float32)*(sx*sg),n<N)
 tl.store(Y+route*(2*N)+N+n,up.to(tl.float32)*(sx*su),n<N)

@triton.jit
def _pack_down(X,W,S,XS,IDS,WEIGHTS,Y,K:tl.constexpr,N:tl.constexpr,TOPK:tl.constexpr,E:tl.constexpr,BC:tl.constexpr,BR:tl.constexpr):
 row=tl.program_id(1);r=tl.arange(0,16);c=tl.program_id(0)*BC+tl.arange(0,BC);p=tl.arange(0,BR)
 expert=tl.load(IDS+row*TOPK+r,r<TOPK,other=-1);valid=(r<TOPK)&(expert>=0)&(expert<E);expert=tl.maximum(expert,0)
 xp=X.to(tl.pointer_type(tl.int32));wp=W.to(tl.pointer_type(tl.int32))
 x=tl.load(xp+(row*TOPK+r[:,None])*(N//4)+p[None,:],valid[:,None]&(p[None,:]<N//4),other=0)
 w=tl.load(wp+((expert[:,None,None]*K+c[None,:,None])*(N//4)+p[None,None,:]),valid[:,None,None]&(c[None,:,None]<K)&(p[None,None,:]<N//4),other=0)
 acc=tl.sum(_dot4(w,x[:,None,:]),2).to(tl.float32)
 sx=tl.load(XS+row*TOPK+r,valid,other=0);sw=tl.load(S+expert[:,None]*K+c[None,:],valid[:,None]&(c[None,:]<K),other=0);rw=tl.load(WEIGHTS+row*TOPK+r,valid,other=0)
 value=(acc*(sx[:,None]*sw)*rw[:,None]).to(Y.dtype.element_ty).to(tl.float32)
 tl.store(Y+row*K+c,tl.sum(value,0),c<K)

@triton.jit
def _fused_gate(X,W,S,IDS,Y,K:tl.constexpr,N:tl.constexpr,E:tl.constexpr,TOPK:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,QR:tl.constexpr):
 route=tl.program_id(0);row=route//TOPK
 n=tl.program_id(1)*BN+tl.arange(0,BN);qr=tl.arange(0,QR)
 xa=tl.load(X+row*K+qr,qr<K,other=0).to(tl.float32)
 amax=tl.maximum(tl.max(tl.abs(xa)),1e-10);sx=amax/127
 expert=tl.load(IDS+route);valid=(expert>=0)&(expert<E);expert=tl.maximum(expert,0)
 r=tl.arange(0,BK);gate=tl.zeros((BN,),tl.int32);up=tl.zeros((BN,),tl.int32)
 for start in range(0,K,BK):
  k=start+r
  a=tl.load(X+row*K+k,k<K,other=0).to(tl.float32)
  x=libdevice.nearbyint(a*(127/amax)).to(tl.int8).to(tl.int32)
  g=tl.load(W+(expert*(2*N)+n[:,None])*K+k[None,:],valid&(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.int32)
  u=tl.load(W+(expert*(2*N)+N+n[:,None])*K+k[None,:],valid&(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.int32)
  gate+=tl.sum(g*x[None,:],1);up+=tl.sum(u*x[None,:],1)
 sg=tl.load(S+expert*(2*N)+n,valid&(n<N),other=0);su=tl.load(S+expert*(2*N)+N+n,valid&(n<N),other=0)
 tl.store(Y+route*(2*N)+n,gate.to(tl.float32)*(sx*sg),n<N)
 tl.store(Y+route*(2*N)+N+n,up.to(tl.float32)*(sx*su),n<N)

@triton.jit
def _dot_gate(X,W,S,XS,IDS,Y,K:tl.constexpr,N:tl.constexpr,E:tl.constexpr,TOPK:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 route=tl.program_id(0);row=route//TOPK
 n=tl.program_id(1)*BN+tl.arange(0,BN);r=tl.arange(0,BK);m=tl.arange(0,16)
 expert=tl.load(IDS+route);valid=(expert>=0)&(expert<E);expert=tl.maximum(expert,0)
 acc=tl.zeros((16,BN),tl.int32)
 for start in range(0,K,BK):
  k=start+r
  x=tl.load(X+(row+m[:,None])*K+k[None,:],(m[:,None]==0)&(k[None,:]<K),other=0)
  w=tl.load(W+(expert*(2*N)+n[None,:])*K+k[:,None],valid&(n[None,:]<(2*N))&(k[:,None]<K),other=0)
  acc=tl.dot(x,w,acc,out_dtype=tl.int32)
 vals=tl.sum(tl.where(m[:,None]==0,acc,0),0).to(tl.float32)
 sx=tl.load(XS+row);sw=tl.load(S+expert*(2*N)+n,valid&(n<2*N),other=0)
 tl.store(Y+route*(2*N)+n,vals*(sx*sw),n<2*N)

@triton.jit
def _silu_quant(RAW,Q,S,N:tl.constexpr,BN:tl.constexpr):
 route=tl.program_id(0);n=tl.arange(0,BN)
 gate=tl.load(RAW+route*(2*N)+n,n<N,other=0).to(tl.float32)
 up=tl.load(RAW+route*(2*N)+N+n,n<N,other=0).to(tl.float32)
 activated=(gate*tl.sigmoid(gate)).to(RAW.dtype.element_ty).to(tl.float32)
 val=(activated*up).to(RAW.dtype.element_ty).to(tl.float32)
 amax=tl.maximum(tl.max(tl.abs(val)),1e-10)
 q=libdevice.nearbyint(val*(127/amax)).to(tl.int8)
 tl.store(Q+route*N+n,q,n<N);tl.store(S+route,amax/127)

def run(x,w1,w2,s1,s2,weights,ids,inplace=False,bn=16,bk=512,bc=8,mode='fused',warps=4,fuse_mid=True,down_warps=8):
 e,twon,k=w1.shape;n=twon//2;topk=ids.shape[1];m=x.shape[0]
 raw=torch.empty((m*topk,twon),device=x.device,dtype=x.dtype)
 if mode in ('qdot4','mixed4'):
  xq,xs=per_token_quant_int8(x)
  _qpack_gate[(m*topk,triton.cdiv(2*n,bn))](xq,w1,s1,xs,ids,raw,K=k,N=n,E=e,TOPK=topk,BN=bn,BK=bk,num_warps=warps,num_stages=1,enable_fp_fusion=False)
 elif mode=='dot4':
  _pack_gate[(m*topk,triton.cdiv(n,bn))](x,w1,s1,ids,raw,K=k,N=n,E=e,TOPK=topk,BN=bn,BK=bk,QR=triton.next_power_of_2(k),num_warps=warps,num_stages=1,enable_fp_fusion=False)
 elif mode in ('fused','double_fused'):
  _fused_gate[(m*topk,triton.cdiv(n,bn))](x,w1,s1,ids,raw,K=k,N=n,E=e,TOPK=topk,BN=bn,BK=bk,QR=triton.next_power_of_2(k),num_warps=warps,num_stages=1,enable_fp_fusion=False)
 else:
  xq,xs=per_token_quant_int8(x)
  if mode=='dot':
   _dot_gate[(m*topk,triton.cdiv(2*n,bn))](xq,w1,s1,xs,ids,raw,K=k,N=n,E=e,TOPK=topk,BN=bn,BK=bk,num_warps=warps,num_stages=1,enable_fp_fusion=False)
  else:
   _gate_up[(m*topk,triton.cdiv(n,bn))](xq,w1,s1,xs,ids,raw,K=k,N=n,E=e,TOPK=topk,BN=bn,BK=bk,num_warps=warps,num_stages=1)
 if mode=='double_fused':
  out=x if inplace else torch.empty_like(x)
  _mid_down[(triton.cdiv(k,bc),m)](raw,w2,s2,ids,weights,out,K=k,N=n,TOPK=topk,E=e,BC=bc,BR=triton.next_power_of_2(n),num_warps=8,num_stages=1,enable_fp_fusion=False)
  return out
 if fuse_mid:
  mq=torch.empty((m*topk,n),device=x.device,dtype=torch.int8)
  ms=torch.empty((m*topk,1),device=x.device,dtype=torch.float32)
  _silu_quant[(m*topk,)](raw,mq,ms,N=n,BN=triton.next_power_of_2(n),num_warps=4,enable_fp_fusion=False)
 else:
  mid=torch.empty((m*topk,n),device=x.device,dtype=x.dtype);silu_and_mul(raw,mid);mq,ms=per_token_quant_int8(mid)
 out=x if inplace else torch.empty_like(x)
 if mode in ('dot4','qdot4'):
  _pack_down[(triton.cdiv(k,bc),m)](mq,w2,s2,ms,ids,weights,out,K=k,N=n,TOPK=topk,E=e,BC=bc,BR=triton.next_power_of_2(n//4),num_warps=8,num_stages=1)
 else:
  _down[(triton.cdiv(k,bc),m)](mq,w2,s2,ms,ids,weights,out,K=k,N=n,TOPK=topk,E=e,BC=bc,BR=triton.next_power_of_2(n),num_warps=down_warps,num_stages=1)
 return out
