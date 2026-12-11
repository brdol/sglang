"""Two-token MoE: original quantization and explicit original route-sum order."""
import torch
import triton
import triton.language as tl
from sglang.srt.layers.moe.moe_runner.triton_utils import qwen4_int8_moe70 as original
from sglang.srt.layers.moe.moe_runner.triton_utils import qwen4_int8_gemv

@triton.jit
def _down_ordered(X,W,S,XS,IDS,WEIGHTS,Y,K:tl.constexpr,N:tl.constexpr,TOPK:tl.constexpr,E:tl.constexpr,BC:tl.constexpr,BR:tl.constexpr):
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
    partial=tl.sum(tl.reshape(value,(4,4,BC)),0)
    tl.store(Y+row*K+c,tl.sum(partial,0),c<K)


def run(x, w1, w2, s1, s2, weights, ids, inplace=False, bn=32, bk=512, warps=4,bc=4):
    e, twon, k = w1.shape
    n = twon//2
    m, topk = ids.shape
    raw = torch.empty((m*topk, twon), device=x.device, dtype=x.dtype)
    original._fused_gate[(m*topk, triton.cdiv(n, bn))](
        x,w1,s1,ids,raw,K=k,N=n,E=e,TOPK=topk,BN=bn,BK=bk,
        QR=triton.next_power_of_2(k),num_warps=warps,num_stages=1,enable_fp_fusion=False)
    mq = torch.empty((m*topk,n),device=x.device,dtype=torch.int8)
    ms = torch.empty((m*topk,1),device=x.device,dtype=torch.float32)
    original._silu_quant[(m*topk,)](raw,mq,ms,N=n,BN=triton.next_power_of_2(n),
                                      num_warps=4,enable_fp_fusion=False)
    out = x if inplace else torch.empty_like(x)
    # BC8 uses two reductions to reproduce the original BC4 route-sum order.
    (qwen4_int8_gemv._down if bc==4 else _down_ordered)[(triton.cdiv(k,bc),m)](
        mq,w2,s2,ms,ids,weights,out,K=k,N=n,TOPK=topk,E=e,BC=bc,
        BR=triton.next_power_of_2(n),num_warps=4,num_stages=1)
    return out
