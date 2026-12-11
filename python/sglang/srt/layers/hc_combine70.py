import torch,triton
import triton.language as tl

@triton.jit
def _combine(B,R,N,W,Y,H:tl.constexpr,HC:tl.constexpr,BK:tl.constexpr,BH:tl.constexpr):
 group=tl.program_id(0);k=tl.arange(0,BK);h=tl.arange(0,BH)
 n=tl.load(N+k,k<HC*H,other=0).to(tl.float32)
 w=tl.load(W+group*HC*H+k,k<HC*H,other=0).to(tl.float32)
 v=tl.sum(n*w,0)/HC
 gate=2*tl.sigmoid(v)
 b=tl.load(B+h,h<H,other=0).to(tl.float32)
 r=tl.load(R+group*H+h,h<H,other=0).to(tl.float32)
 y=tl.fma(gate,b,r)
 tl.store(Y+group*H+h,y,h<H)

def run(block,residual,normed,weight,hc=4,hs=2560,warps=8):
 out=torch.empty_like(residual)
 _combine[(hc,)](block,residual,normed,weight,out,H=hs,HC=hc,BK=triton.next_power_of_2(hc*hs),BH=triton.next_power_of_2(hs),num_warps=warps,enable_fp_fusion=False)
 return out
