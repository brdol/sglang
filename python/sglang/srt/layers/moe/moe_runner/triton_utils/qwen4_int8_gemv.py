"""Single-token channel W8A8 MoE. Keep both activation quantizations and BF16 boundaries."""
import os
import torch
import triton
import triton.language as tl
from lightop.quant import per_token_quant_int8
from sgl_kernel import silu_and_mul


@triton.jit
def _gate_up(X,W,S,XS,IDS,Y,K:tl.constexpr,N:tl.constexpr,E:tl.constexpr,TOPK:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    route=tl.program_id(0)
    row=route//TOPK
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    expert=tl.load(IDS+route)
    valid=(expert>=0)&(expert<E)
    expert=tl.maximum(expert,0)
    r=tl.arange(0,BK)
    gate=tl.zeros((BN,),tl.int32);up=tl.zeros((BN,),tl.int32)
    for start in range(0,K,BK):
        k=start+r
        x=tl.load(X+row*K+k,k<K,other=0).to(tl.int32)
        g=tl.load(W+(expert*(2*N)+n[:,None])*K+k[None,:],valid&(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.int32)
        u=tl.load(W+(expert*(2*N)+N+n[:,None])*K+k[None,:],valid&(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.int32)
        gate+=tl.sum(g*x[None,:],1)
        up+=tl.sum(u*x[None,:],1)
    sx=tl.load(XS+row)
    sg=tl.load(S+expert*(2*N)+n,valid&(n<N),other=0)
    su=tl.load(S+expert*(2*N)+N+n,valid&(n<N),other=0)
    tl.store(Y+route*(2*N)+n,gate.to(tl.float32)*(sx*sg),n<N)
    tl.store(Y+route*(2*N)+N+n,up.to(tl.float32)*(sx*su),n<N)


@triton.jit
def _down(X,W,S,XS,IDS,WEIGHTS,Y,K:tl.constexpr,N:tl.constexpr,TOPK:tl.constexpr,E:tl.constexpr,BC:tl.constexpr,BR:tl.constexpr):
    row=tl.program_id(1)
    r=tl.arange(0,16)
    c=tl.program_id(0)*BC+tl.arange(0,BC)
    n=tl.arange(0,BR)
    expert=tl.load(IDS+row*TOPK+r,r<TOPK,other=-1)
    valid=(r<TOPK)&(expert>=0)&(expert<E)
    expert=tl.maximum(expert,0)
    x=tl.load(X+(row*TOPK+r[:,None])*N+n[None,:],valid[:,None]&(n[None,:]<N),other=0).to(tl.int32)
    w=tl.load(W+((expert[:,None,None]*K+c[None,:,None])*N+n[None,None,:]),valid[:,None,None]&(c[None,:,None]<K)&(n[None,None,:]<N),other=0).to(tl.int32)
    acc=tl.sum(w*x[:,None,:],2).to(tl.float32)
    sx=tl.load(XS+row*TOPK+r,valid,other=0)
    sw=tl.load(S+expert[:,None]*K+c[None,:],valid[:,None]&(c[None,:]<K),other=0)
    rw=tl.load(WEIGHTS+row*TOPK+r,valid,other=0)
    value=(acc*(sx[:,None]*sw)*rw[:,None]).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y+row*K+c,tl.sum(value,0),c<K)


def run(x,w1,w2,s1,s2,weights,ids,inplace=True,bn=16,bc=8,bk=512):
    if 3 <= x.shape[0] <= 4 and os.getenv("SGLANG_QWEN4_ROUND40", "0") == "1":
        from sglang.srt.layers.moe.moe_runner.triton_utils.qwen4_moe_round40 import run as tuned_run
        return tuned_run(x,w1,w2,s1,s2,weights,ids,inplace=inplace,mode="fused",bn=32,bk=256,gw=4,bc=16,dw=8,pack=False,explicit=True)
    if (
        os.getenv("SGLANG_QWEN4_M2_MOE", "0") == "1"
        and x.shape == (2,2560) and w1.shape == (512,320,2560)
        and w2.shape == (512,2560,160) and ids.shape == (2,10)
    ):
        from sglang.srt.layers.moe.moe_runner.triton_utils.qwen4_m2 import run as m2_run
        return m2_run(x,w1,w2,s1,s2,weights,ids,inplace=inplace,bn=32,bk=256,warps=4,bc=8)
    if os.getenv("SGLANG_QWEN4_BATCH16", "0") == "1" and 1 < x.shape[0] <= 8:
        from sglang.srt.layers.moe.moe_runner.triton_utils.qwen4_int8_batch16 import run as batch_run
        configs = {2: {'mode': 'fused', 'bn': 32, 'bk': 512, 'bc': 8, 'down_warps': 4}, 4: {'mode': 'fused', 'bn': 32, 'bk': 512, 'bc': 16, 'down_warps': 4}, 8: {'mode': 'qdot4', 'bn': 32, 'bk': 256, 'bc': 16, 'down_warps': 8}}
        bucket = next(m for m in (2,4,8,16) if x.shape[0] <= m)
        return batch_run(x,w1,w2,s1,s2,weights,ids,inplace=inplace,**configs[bucket])
    if os.getenv("SGLANG_QWEN4_INT8_MOE70", "0") == "1":
        from sglang.srt.layers.moe.moe_runner.triton_utils.qwen4_int8_moe70 import run as fused_run
        return fused_run(x,w1,w2,s1,s2,weights,ids,inplace=inplace,bn=16,bk=512,bc=4,mode="fused",warps=4,fuse_mid=True,down_warps=4)
    e,twon,k=w1.shape;n=twon//2;topk=ids.shape[1];m=x.shape[0]
    xq,xs=per_token_quant_int8(x)
    raw=torch.empty((m*topk,twon),dtype=x.dtype,device=x.device)
    mid=torch.empty((m*topk,n),dtype=x.dtype,device=x.device)
    _gate_up[(m*topk,triton.cdiv(n,bn))](xq,w1,s1,xs,ids,raw,K=k,N=n,E=e,TOPK=topk,BN=bn,BK=bk,num_warps=4,num_stages=1)
    silu_and_mul(raw,mid)
    mq,ms=per_token_quant_int8(mid)
    out=x if inplace else torch.empty_like(x)
    _down[(triton.cdiv(k,bc),m)](mq,w2,s2,ms,ids,weights,out,K=k,N=n,TOPK=topk,E=e,BC=bc,BR=triton.next_power_of_2(n),num_warps=8,num_stages=1)
    return out
