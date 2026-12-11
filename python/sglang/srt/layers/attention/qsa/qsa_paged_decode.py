"""Split sparse decode directly from HCU's paged BF16 KV layout."""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_parts(Q,K,V,Indices,ReqTable,Reqs,Lens,Part,Max,Sum,
                 Q0:tl.constexpr,Q1:tl.constexpr,Q2:tl.constexpr,
                 K0:tl.constexpr,K1:tl.constexpr,K2:tl.constexpr,K3:tl.constexpr,
                 V0:tl.constexpr,V1:tl.constexpr,V2:tl.constexpr,V3:tl.constexpr,
                 I0:tl.constexpr,I1:tl.constexpr,R0:tl.constexpr,
                 H:tl.constexpr,G:tl.constexpr,D:tl.constexpr,PAGE:tl.constexpr,
                 TOPK:tl.constexpr,PARTS:tl.constexpr,BN:tl.constexpr,BM:tl.constexpr,
                 SCALE:tl.constexpr):
    row=tl.program_id(0)
    group=tl.program_id(1)
    part=tl.program_id(2)
    hs=tl.arange(0,BM)
    ds=tl.arange(0,D)
    ns=part*BN+tl.arange(0,BN)
    length=tl.load(Lens+row)
    logical=tl.load(Indices+row*I0+ns*I1,ns<TOPK,other=-1)
    valid=(ns<TOPK)&(logical>=0)&(logical<length)
    # Every captured part writes fresh statistics, including empty parts.
    m=tl.full((BM,),-float('inf'),tl.float32)
    l=tl.zeros((BM,),tl.float32)
    acc=tl.zeros((BM,D),tl.float32)
    if tl.sum(valid.to(tl.int32),0)>0:
        req=tl.load(Reqs+row).to(tl.int64)
        slot=tl.load(ReqTable+req*R0+tl.maximum(logical,0),valid,other=0).to(tl.int64)
        page=slot//PAGE
        offset=slot%PAGE
        q=tl.load(Q+row*Q0+(group*G+hs[:,None])*Q1+ds[None,:]*Q2,hs[:,None]<G,other=0)
        keys=tl.load(K+page[None,:]*K0+group*K1+offset[None,:]*K2+ds[:,None]*K3,valid[None,:],other=0)
        values=tl.load(V+page[:,None]*V0+group*V1+ds[None,:]*V2+offset[:,None]*V3,valid[:,None],other=0)
        scores=tl.dot(q,keys)*(SCALE*1.4426950408889634)
        scores=tl.where(valid[None,:],scores,-float('inf'))
        m=tl.max(scores,1)
        probabilities=tl.exp2(scores-m[:,None])
        l=tl.sum(probabilities,1)
        acc=tl.dot(probabilities.to(values.dtype),values)
    head=group*G+hs
    stat=(row*H+head)*PARTS+part
    output=(((row*H+head[:,None])*PARTS+part)*D+ds[None,:])
    tl.store(Max+stat,m,hs<G)
    tl.store(Sum+stat,l,hs<G)
    tl.store(Part+output,acc,hs[:,None]<G)


@triton.jit
def _merge_parts(Part,Max,Sum,Out,H:tl.constexpr,D:tl.constexpr,
                 PARTS:tl.constexpr,BP:tl.constexpr):
    row=tl.program_id(0)
    head=tl.program_id(1)
    ps=tl.arange(0,BP)
    ds=tl.arange(0,D)
    stat=(row*H+head)*PARTS+ps
    m=tl.load(Max+stat,ps<PARTS,other=-float('inf'))
    l=tl.load(Sum+stat,ps<PARTS,other=0)
    any_valid=tl.sum(l,0)>0
    maximum=tl.where(any_valid,tl.max(m,0),0.0)
    weight=tl.where(l>0,tl.exp2(m-maximum),0.0)
    denominator=tl.sum(l*weight,0)
    values=tl.load(Part+((row*H+head)*PARTS+ps[:,None])*D+ds[None,:],ps[:,None]<PARTS,other=0)
    numerator=tl.sum(values*weight[:,None],0)
    result=numerator/tl.where(denominator>0,denominator,1.0)
    tl.store(Out+(row*H+head)*D+ds,result)


def paged_sparse_decode(q,k,v,indices,req_to_token,req_pool_indices,seq_lens,scale,block_n=64):
    """Exact selected-token attention; no approximation or context truncation."""
    batch,heads,dim=q.shape
    kv_heads=k.shape[1]
    assert q.dtype==k.dtype==v.dtype==torch.bfloat16
    assert k.ndim==v.ndim==4 and k.shape[2]==v.shape[3] and k.shape[3]==v.shape[2]==dim
    assert heads%kv_heads==0 and 1<=heads//kv_heads<=16 and dim==256
    group=heads//kv_heads
    topk=indices.shape[1]
    parts=triton.cdiv(topk,block_n)
    partial=torch.empty((batch,heads,parts,dim),device=q.device,dtype=torch.float32)
    maximum=torch.empty((batch,heads,parts),device=q.device,dtype=torch.float32)
    normalizer=torch.empty_like(maximum)
    out=torch.empty((batch,heads,dim),device=q.device,dtype=q.dtype)
    _paged_parts[(batch,kv_heads,parts)](q,k,v,indices,req_to_token,req_pool_indices,seq_lens,
        partial,maximum,normalizer,*q.stride(),*k.stride(),*v.stride(),*indices.stride(),req_to_token.stride(0),
        H=heads,G=group,D=dim,PAGE=k.shape[2],TOPK=topk,PARTS=parts,BN=block_n,BM=16,
        SCALE=float(scale),num_warps=4,num_stages=1)
    _merge_parts[(batch,heads)](partial,maximum,normalizer,out,H=heads,D=dim,PARTS=parts,
        BP=triton.next_power_of_2(parts),num_warps=4,num_stages=1)
    return out
