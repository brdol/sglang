"""Single-token Qwen4 expert GEMV with FP32 accumulation and BF16 activations."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up(x, w, scales, ids, mid, K:tl.constexpr, N:tl.constexpr,
             EXPERTS:tl.constexpr, USE_SCALES:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr):
    route=tl.program_id(0)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    expert=tl.load(ids+route)
    valid=(expert>=0)&(expert<EXPERTS)
    expert=tl.maximum(0,expert)
    r=tl.arange(0,BK)
    gate=tl.zeros((BN,),tl.float32)
    up=tl.zeros((BN,),tl.float32)
    for begin in range(0,K,BK):
        k=begin+r
        a=tl.load(x+k,k<K,other=0).to(tl.float32)
        g=tl.load(w+(expert*(2*N)+n[:,None])*K+k[None,:],
                  valid&(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.float32)
        u=tl.load(w+(expert*(2*N)+N+n[:,None])*K+k[None,:],
                  valid&(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.float32)
        gate+=tl.sum(g*a[None,:],1)
        up+=tl.sum(u*a[None,:],1)
    gs=1.0
    us=1.0
    if USE_SCALES:
        gs=tl.load(scales+expert*(2*N)+n,valid&(n<N),other=0)
        us=tl.load(scales+expert*(2*N)+N+n,valid&(n<N),other=0)
    gate=(gate*gs).to(x.dtype.element_ty).to(tl.float32)
    up=(up*us).to(x.dtype.element_ty).to(tl.float32)
    value=gate*tl.sigmoid(gate)*up
    tl.store(mid+route*N+n,value,n<N)


@triton.jit
def _down_combine(mid,w,scales,ids,weights,out,K:tl.constexpr,N:tl.constexpr,
                  TOPK:tl.constexpr,EXPERTS:tl.constexpr,USE_SCALES:tl.constexpr,BC:tl.constexpr,BR:tl.constexpr):
    r=tl.arange(0,16)
    c=tl.program_id(0)*BC+tl.arange(0,BC)
    n=tl.arange(0,BR)
    expert=tl.load(ids+r,r<TOPK,other=-1)
    valid=(r<TOPK)&(expert>=0)&(expert<EXPERTS)
    expert=tl.maximum(0,expert)
    value=tl.load(mid+r[:,None]*N+n[None,:],valid[:,None]&(n[None,:]<N),other=0).to(tl.float32)
    matrix=tl.load(w+((expert[:,None,None]*K+c[None,:,None])*N+n[None,None,:]),
                   valid[:,None,None]&(c[None,:,None]<K)&(n[None,None,:]<N),other=0).to(tl.float32)
    score=tl.sum(matrix*value[:,None,:],2)
    scale=1.0
    if USE_SCALES:
        scale=tl.load(scales+expert[:,None]*K+c[None,:],valid[:,None]&(c[None,:]<K),other=0)
    route_weight=tl.load(weights+r,valid,other=0)
    score=(score*scale*route_weight[:,None]).to(out.dtype.element_ty).to(tl.float32)
    result=tl.sum(score,0)
    tl.store(out+c,result,c<K)


def qwen4_small_moe(x,w1,w2,s1,s2,weights,ids,inplace=True):
    assert x.shape[0] == 1 and x.dtype == torch.bfloat16
    experts,twon,k=w1.shape
    use_scales = s1 is not None
    assert use_scales == (s2 is not None)
    if not use_scales:
        s1, s2 = x, x
    n=twon//2
    topk=ids.shape[1]
    mid=torch.empty((topk,n),device=x.device,dtype=x.dtype)
    out=x if inplace else torch.empty_like(x)
    _gate_up[(topk,triton.cdiv(n,16))](x,w1,s1,ids,mid,
        K=k,N=n,EXPERTS=experts,USE_SCALES=use_scales,BN=16,BK=256,num_warps=4,num_stages=1)
    _down_combine[(triton.cdiv(k,16),)](mid,w2,s2,ids,weights,out,
        K=k,N=n,TOPK=topk,EXPERTS=experts,USE_SCALES=use_scales,BC=16,BR=triton.next_power_of_2(n),
        num_warps=8,num_stages=1)
    return out
