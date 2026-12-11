from pathlib import Path
import torch
from sglang.kernels.jit.utils import cache_once,load_jit,make_cpp_args
@cache_once
def module(slices):
 args=make_cpp_args(slices,torch.bfloat16)
 return load_jit('hc_fused_roundnext',*args,cuda_files=['/root/qwen3.8-flash-next-youbo/int8-tp4/all-concurrency/hc_fused.cuh'],cuda_wrappers=[('run',f'HcFusedExact<{args}>::run')])
def run(y,r,n,w,slices=4):
 out=torch.empty_like(r)
 module(slices).run(y,r,n,w,out)
 return out
