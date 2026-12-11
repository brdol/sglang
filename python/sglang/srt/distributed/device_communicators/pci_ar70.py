"""Four-peer HIP IPC all-reduce for small, contiguous BF16/FP32 messages.

Each invocation uses one CTA per device. Double-buffering prevents a peer
from overwriting a bank while a slower rank is reading it. System-scope
release/acquire ready counters order the peer reads after input writes.
This is a separate algorithm, with explicit peer/atomic capability checks;
it does not override the native custom-AR topology checks.
"""
import ctypes,itertools,torch,triton
import triton.language as tl
import torch.distributed as dist

class HipIpcHandle(ctypes.Structure):
 _fields_=[('reserved',ctypes.c_char*64)]

class Pointer:
 def __init__(self,address,dtype,device):self.address=address;self.dtype=dtype;self.device=device
 def data_ptr(self):return self.address

@triton.jit
def _wait_ready(S,E):
 seen=tl.atomic_add(S,0,sem='acquire',scope='sys');attempt=0
 while (seen<E)&(attempt<100000):
  seen=tl.atomic_add(S,0,sem='acquire',scope='sys');attempt+=1
 return seen>=E

@triton.jit
def _wait_all(ADDR,E):
 i=tl.arange(0,64)
 address=tl.load(ADDR+i)
 ptr=address.to(tl.pointer_type(tl.int32))
 seen=tl.atomic_add(ptr,0,mask=i<4,sem='acquire',scope='sys');attempt=0
 minimum=tl.min(tl.where(i<4,(seen-E).to(tl.int32),2147483647))
 while (minimum<0)&(attempt<100000):
  seen=tl.atomic_add(ptr,0,mask=i<4,sem='acquire',scope='sys');attempt+=1
  minimum=tl.min(tl.where(i<4,(seen-E).to(tl.int32),2147483647))
 return minimum>=0

@triton.jit
def _peer_sum(X,Y,P0,P1,P2,P3,S0,S1,S2,S3,ADDR,ORDER,N:tl.constexpr,MAX:tl.constexpr,RANK:tl.constexpr,BLOCK:tl.constexpr):
 if RANK==0:own=P0;state=S0
 elif RANK==1:own=P1;state=S1
 elif RANK==2:own=P2;state=S2
 else:own=P3;state=S3
 epoch=tl.load(state)+1;bank=epoch&1
 i=tl.arange(0,BLOCK);value=tl.load(X+i,i<N,other=0)
 tl.store(own+bank*MAX+i,value,i<N)
 tl.debug_barrier()
 tl.atomic_xchg(state,epoch,sem='release',scope='sys')
 ready=_wait_all(ADDR,epoch)
 if ready:
  a=tl.load(P0+bank*MAX+i,i<N,other=0).to(tl.float32)
  b=tl.load(P1+bank*MAX+i,i<N,other=0).to(tl.float32)
  c=tl.load(P2+bank*MAX+i,i<N,other=0).to(tl.float32)
  d=tl.load(P3+bank*MAX+i,i<N,other=0).to(tl.float32)
  code=tl.load(ORDER+i,i<N,other=0).to(tl.int32)
  p0=code&3;p1=(code>>2)&3;p2=(code>>4)&3;p3=(code>>6)&3
  v0=tl.where(p0==0,a,tl.where(p0==1,b,tl.where(p0==2,c,d)))
  v1=tl.where(p1==0,a,tl.where(p1==1,b,tl.where(p1==2,c,d)))
  v2=tl.where(p2==0,a,tl.where(p2==1,b,tl.where(p2==2,c,d)))
  v3=tl.where(p3==0,a,tl.where(p3==1,b,tl.where(p3==2,c,d)))
  part=(v0+v1).to(tl.bfloat16).to(tl.float32)
  part=(part+v2).to(tl.bfloat16).to(tl.float32)
  tl.store(Y+i,part+v3,i<N)
 else:
  tl.store(state+16,epoch);tl.store(Y+i,float('nan'),i<N)

class PeerAllReduce:
 def __init__(self,group,device,max_elements=16384,native_reduce=None,calibration_sizes=(2560,10240)):
  self.group=group;self.device=torch.device(device);self.rank=dist.get_rank(group);self.world=dist.get_world_size(group)
  assert self.world==4 and torch.cuda.get_device_properties(self.device).gcnArchName.split(':')[0]=='gfx928'
  self.lib=ctypes.CDLL('libamdhip64.so');self.max_elements=max_elements
  self.lib.hipMalloc.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t]
  self.lib.hipExtMallocWithFlags.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t,ctypes.c_uint]
  self.lib.hipMemset.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_size_t]
  self.lib.hipIpcGetMemHandle.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
  self.lib.hipIpcOpenMemHandle.argtypes=[ctypes.POINTER(ctypes.c_void_p),HipIpcHandle,ctypes.c_uint]
  local=torch.cuda.current_device()
  # This assumes the group's ranks follow the local visible-device ordering.
  for other in range(4):
   if other==local:continue
   assert torch.cuda.can_device_access_peer(local,other)
   for attr in [1,2]:
    v=ctypes.c_int();rc=self.lib.hipDeviceGetP2PAttribute(ctypes.byref(v),attr,local,other)
    assert rc==0 and v.value==1,('Unsupported HIP peer access/atomics',local,other,attr,rc,v.value)
  self.allocations=[];self.opened=[];self.buffers={}
  # Dedicated allocations avoid exposing other tensors in allocator segments.
  for dtype,size in [(torch.bfloat16,max_elements*2*2),(torch.float32,max_elements*2*4),(torch.int32,256)]:
   ptr=ctypes.c_void_p()
   # HIP runtime headers: finegrained=1; uncached=3. Signals must be uncached.
   flag=3 if dtype==torch.int32 else 1
   self.check(self.lib.hipExtMallocWithFlags(ctypes.byref(ptr),size,flag));self.allocations.append(ptr)
   self.check(self.lib.hipMemset(ptr,0,size))
   handle=HipIpcHandle();self.check(self.lib.hipIpcGetMemHandle(ctypes.byref(handle),ptr))
   handles=[None]*4
   with torch.inference_mode(False):dist.all_gather_object(handles,bytes(handle),group=group)
   peers=[]
   for r,h in enumerate(handles):
    if r==self.rank:p=ptr
    else:
     p=ctypes.c_void_p();handle_type=HipIpcHandle.from_buffer_copy(h)
     self.check(self.lib.hipIpcOpenMemHandle(ctypes.byref(p),handle_type,1));self.opened.append(p)
    peers.append(Pointer(p.value,dtype,self.device))
   self.buffers[dtype]=peers
  self.state_addresses=torch.tensor([p.address for p in self.buffers[torch.int32]]+[self.buffers[torch.int32][0].address]*60,device=self.device,dtype=torch.int64)
  torch.cuda.synchronize();dist.barrier(group=group)
  assert native_reduce is not None
  self.reduce_orders={};self.calibration=[]
  canonical=[v for v in itertools.permutations(range(4)) if v[0]<v[1]]
  for n in calibration_sizes:
   mask=torch.ones((len(canonical),n),dtype=torch.bool)
   gen=torch.Generator(device='cpu').manual_seed(715217+n)
   for trial in range(192):
    values=(torch.randn((4,n),generator=gen)*[.01,.1,1,8,64][trial%5]).to(torch.bfloat16)
    out=native_reduce(values[self.rank].to(device=self.device)).cpu()
    for j,order in enumerate(canonical):
     a,b,c,d=[values[k] for k in order]
     mask[j]&=(((a+b)+c)+d)==out
    if not mask.any(0).all():raise RuntimeError('Native RCCL summation is not a supported BF16 chain')
    if (mask.sum(0)==1).all():break
   else:raise RuntimeError('Native RCCL summation order is ambiguous')
   selected=mask.int().argmax(0)
   codes=torch.tensor([sum(k<<(2*j) for j,k in enumerate(order)) for order in canonical],dtype=torch.uint8)
   self.reduce_orders[n]=codes[selected].to(device=self.device)
   self.calibration.append({'elements':n,'trials':trial+1,'all_positions_unique':True,'orders':canonical})
  if 5120 in calibration_sizes:
   # Compile every rank before any rank can enter the peer ready-wait loop.
   dummy=torch.empty(5120,device=self.device,dtype=torch.bfloat16)
   target=torch.empty_like(dummy)
   _peer_sum.warmup(dummy,target,*self.buffers[dummy.dtype],*self.buffers[torch.int32],self.state_addresses,self.reduce_orders[5120],N=5120,MAX=self.max_elements,RANK=self.rank,BLOCK=8192,num_warps=16,enable_fp_fusion=False,grid=(1,))
  torch.cuda.synchronize();dist.barrier(group=group)
 @staticmethod
 def check(rc):
  if rc!=0:raise RuntimeError('HIP IPC error: '+str(rc))
 def run(self,x,out=None):
  assert x.device==self.device and x.is_contiguous() and x.dtype==torch.bfloat16 and x.numel() in self.reduce_orders
  if out is None:out=torch.empty_like(x)
  _peer_sum[(1,)](x,out,*self.buffers[x.dtype],*self.buffers[torch.int32],self.state_addresses,self.reduce_orders[x.numel()],N=x.numel(),MAX=self.max_elements,RANK=self.rank,BLOCK=triton.next_power_of_2(x.numel()),num_warps=16,enable_fp_fusion=False)
  return out
 def close(self):
  torch.cuda.synchronize();dist.barrier(group=self.group)
  self.lib.hipIpcCloseMemHandle.argtypes=[ctypes.c_void_p];self.lib.hipFree.argtypes=[ctypes.c_void_p]
  for p in self.opened:self.check(self.lib.hipIpcCloseMemHandle(p))
  for p in self.allocations:self.check(self.lib.hipFree(p))
  self.opened=[];self.allocations=[]
