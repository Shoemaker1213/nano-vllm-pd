import triton
import triton.language as tl
import torch

@triton.jit
def pack_kernels( # kv_cache [2,Layer,物理块总数,E] block_id [逻辑块] packed_cache [packed的块，2，L,E]
    kv_ptr,       #kv地址
    packed_ptr,   #连续内存 packed的地址
    blocks_id_ptr,#物理块表的地址
    num_layers,   #层数
    num_elements, # 单个kv层的元素总个数 block_size * num_kv_heads * num_heads
    kv_stride_0,
    kv_stride_1,
    kv_stride_2,
    packed_stride_0,
    packed_stride_1,
    packed_stride_2,
    IS_PACK :tl.constexpr,
    BLOCK_E :tl.constexpr,
):
    block_pid = tl.program_id(0)        #逻辑块号
    kv_layer_pid = tl.program_id(1)
    element_pid = tl.program_id(2)
    kv = kv_layer_pid // num_layers      #K or V号
    layer = kv_layer_pid % num_layers   #层数
    phys_block = tl.load(blocks_id_ptr+block_pid)
    offsets = element_pid * BLOCK_E + tl.arange(0,BLOCK_E)
    mask = offsets < num_elements

    block_pid = block_pid.to(tl.int64)
    kv = kv.to(tl.int64)
    layer = layer.to(tl.int64)
    phys_block = phys_block.to(tl.int64)
    offsets = offsets.to(tl.int64)

    kv_offsets = kv * kv_stride_0 + layer * kv_stride_1 + phys_block * kv_stride_2 + offsets
    pack_offsets = block_pid * packed_stride_0 + kv * packed_stride_1 + layer *packed_stride_2 + offsets

    if IS_PACK:
        val=tl.load(kv_ptr+kv_offsets,mask=mask)
        tl.store(packed_ptr+pack_offsets,value=val,mask=mask)
    else:
        val=tl.load(packed_ptr+pack_offsets,mask=mask)
        tl.store(kv_ptr+kv_offsets,value=val,mask=mask)

def pack_kv_blocks(kv_cache: torch.Tensor, block_ids: list[int] | torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor: #kv_cache [K or V,layer,物理块号,block_size,H_kv, kv_dim]
    assert kv_cache.ndim == 6 and kv_cache.is_contiguous()
    kv,layer,num_phys_block,block_size,kv_heads,head_dim = kv_cache.shape
    assert kv ==2
    num_element = block_size * kv_heads * head_dim
    if isinstance(block_ids,list):
        block_ids = torch.tensor(block_ids,dtype=torch.int32,device=kv_cache.device)
    num_block = block_ids.numel()

    if out is None:
        packed = torch.empty(size=(num_block,kv,layer,block_size,kv_heads,head_dim),dtype=kv_cache.dtype,device=kv_cache.device)
    else:
        assert out.shape[0] >= num_block and out.shape[1:] == (kv,layer,block_size,kv_heads,head_dim) and out.is_contiguous()
        packed = out[:num_block]

    if num_block == 0 :
        return packed
    kv_cache_4d=kv_cache.view(kv,layer,num_phys_block,num_element)
    packed_4d=packed.view(num_block,kv,layer,num_element)
    BLOCK_E = 4096
    grid = (num_block,2*layer,triton.cdiv(num_element,BLOCK_E))
    pack_kernels[grid](
        kv_cache_4d,
        packed_4d,
        block_ids,
        layer,
        num_element,
        kv_cache.stride(0),kv_cache.stride(1),kv_cache.stride(2),
        packed.stride(0),packed.stride(1),packed.stride(2),
        IS_PACK=True,
        BLOCK_E=BLOCK_E
    )
    return packed

def unpack_kv_blocks(packed: torch.Tensor, kv_cache: torch.Tensor, block_ids: list[int] | torch.Tensor) -> None:
    assert kv_cache.ndim == 6 and kv_cache.is_contiguous()
    kv,layer,num_phys_block,block_size,kv_heads,head_dim = kv_cache.shape
    assert kv ==2
    num_element = block_size * kv_heads * head_dim
    if isinstance(block_ids,list):
        block_ids = torch.tensor(block_ids,dtype=torch.int32,device=kv_cache.device)
    num_block = block_ids.numel()

    if num_block==0:
        return

    assert packed.shape[0] >= num_block and packed.is_contiguous() and packed.shape[1:] == (kv, layer, block_size, kv_heads, head_dim)
    packed=packed[:num_block]
    kv_cache_4d = kv_cache.view(kv,layer,num_phys_block,num_element)
    packed_4d = packed.view(num_block,kv,layer,num_element)
    BLOCK_E = 4096
    grid=(num_block,2*layer,triton.cdiv(num_element,BLOCK_E))
    pack_kernels[grid](
        kv_cache_4d,
        packed_4d,
        block_ids,
        layer,
        num_element,
        kv_cache.stride(0),kv_cache.stride(1),kv_cache.stride(2),
        packed.stride(0),packed.stride(1),packed.stride(2),
        IS_PACK=False,
        BLOCK_E=BLOCK_E
    )