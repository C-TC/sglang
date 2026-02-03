import torch
from typing import Optional

from sglang.srt.layers.attention.utils import create_flashinfer_kv_indices_triton


def update_streamingllm_buffer(
    req_to_token: torch.Tensor,
    sink_tokens: int,
    window_tokens: int,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    bs: int,
    device: str,
):
    """
    Build ragged indices for StreamingLLM: union of first S sink tokens and last W tokens per sequence.
    Returns (kv_indptr[int32:(bs+1)], kv_indices[int32:sum_lens], kv_lens[int32:bs]).
    """
    # Compute per-sequence lengths
    S = max(int(sink_tokens), 0)
    W = max(int(window_tokens), 0)
    # sink lengths: min(S, L)
    sink_lens = torch.minimum(seq_lens, torch.tensor(S, dtype=seq_lens.dtype, device=seq_lens.device))
    # tail starts at max(0, L - W), but avoid overlapping with sink [0, S)
    tail_start = torch.maximum(
        torch.zeros_like(seq_lens),
        seq_lens - torch.tensor(W, dtype=seq_lens.dtype, device=seq_lens.device),
    )
    tail_start = torch.maximum(tail_start, sink_lens)
    tail_lens = torch.clamp(seq_lens - tail_start, min=0)

    # Total per-seq lens
    kv_lens = sink_lens + tail_lens
    kv_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
    kv_indptr[1 : bs + 1] = torch.cumsum(kv_lens.to(torch.int32), dim=0)
    kv_indptr = kv_indptr[: bs + 1]

    # Build sink indices if any
    total_sink = int(sink_lens.sum().item())
    sink_indices = None
    sink_indptr = None
    if total_sink > 0:
        sink_indices = torch.empty((total_sink,), dtype=torch.int64, device=device)
        sink_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        sink_indptr[1 : bs + 1] = torch.cumsum(sink_lens.to(torch.int32), dim=0)
        sink_indptr = sink_indptr[: bs + 1]
        create_flashinfer_kv_indices_triton[(bs,)](
            req_to_token,
            req_pool_indices,
            sink_lens,
            sink_indptr,
            None,
            sink_indices,
            req_to_token.stride(0),
        )

    # Build tail indices if any
    total_tail = int(tail_lens.sum().item())
    tail_indices = None
    tail_indptr = None
    if total_tail > 0:
        tail_indices = torch.empty((total_tail,), dtype=torch.int64, device=device)
        tail_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        tail_indptr[1 : bs + 1] = torch.cumsum(tail_lens.to(torch.int32), dim=0)
        tail_indptr = tail_indptr[: bs + 1]
        create_flashinfer_kv_indices_triton[(bs,)](
            req_to_token,
            req_pool_indices,
            tail_lens,
            tail_indptr,
            tail_start,
            tail_indices,
            req_to_token.stride(0),
        )

    # Merge into final indices per sequence
    kv_indices = torch.empty((int(kv_lens.sum().item()),), dtype=torch.int64, device=device)
    if bs == 0:
        return kv_indptr, kv_indices, kv_lens

    # Vectorized scatter-write without per-sequence Python loop to reduce memcpy overhead
    # (1) Write sink parts
    if total_sink > 0:
        sink_lens_long = sink_lens.to(torch.long)
        seq_ids_sink = torch.repeat_interleave(
            torch.arange(bs, device=device, dtype=torch.long), sink_lens_long
        )
        src_pos_sink = torch.arange(total_sink, device=device, dtype=torch.int32)
        src_start_sink = torch.repeat_interleave(sink_indptr[:-1], sink_lens_long).to(torch.int32)
        local_idx_sink = (src_pos_sink - src_start_sink).to(torch.int32)
        # Base output offset per sequence
        base_off_sink = kv_indptr.index_select(0, seq_ids_sink.to(torch.int64)).to(torch.int32)
        out_pos_sink = (base_off_sink + local_idx_sink).to(torch.int64)
        kv_indices.index_copy_(0, out_pos_sink, sink_indices)

    # (2) Write tail parts
    if total_tail > 0:
        tail_lens_long = tail_lens.to(torch.long)
        seq_ids_tail = torch.repeat_interleave(
            torch.arange(bs, device=device, dtype=torch.long), tail_lens_long
        )
        src_pos_tail = torch.arange(total_tail, device=device, dtype=torch.int32)
        src_start_tail = torch.repeat_interleave(tail_indptr[:-1], tail_lens_long).to(torch.int32)
        local_idx_tail = (src_pos_tail - src_start_tail).to(torch.int32)
        # Base output offset per sequence for tail is kv_indptr + sink_lens
        base_off_tail = (
            kv_indptr.index_select(0, seq_ids_tail.to(torch.int64)).to(torch.int32)
            + sink_lens.index_select(0, seq_ids_tail.to(torch.int64)).to(torch.int32)
        )
        out_pos_tail = (base_off_tail + local_idx_tail).to(torch.int64)
        kv_indices.index_copy_(0, out_pos_tail, tail_indices)

    return kv_indptr, kv_indices, kv_lens


def update_streamingllm_buffer_fast(
    req_to_token: torch.Tensor,
    sink_tokens: int,
    window_tokens: int,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    bs: int,
    device: str,
    kv_indptr_out: Optional[torch.Tensor] = None,
    kv_indices_out: Optional[torch.Tensor] = None,
):
    """
    Build ragged indices for StreamingLLM: union of first S sink tokens and last W tokens per sequence.
    Returns (kv_indptr[int32:(bs+1)], kv_indices[int64:sum_lens], kv_lens[int32:bs]).
    
    Optimized to minimize memory allocations by writing directly to the final buffer.
    Supports writing to pre-allocated buffers (kv_indptr_out, kv_indices_out) for CUDA graph compatibility.
    """
    # Compute per-sequence lengths
    S = max(int(sink_tokens), 0)
    W = max(int(window_tokens), 0)
    
    # sink lengths: min(S, L)
    sink_lens = torch.minimum(seq_lens, torch.tensor(S, dtype=seq_lens.dtype, device=seq_lens.device))
    
    # tail starts at max(0, L - W), but avoid overlapping with sink [0, S)
    tail_start = torch.maximum(
        torch.zeros_like(seq_lens),
        seq_lens - torch.tensor(W, dtype=seq_lens.dtype, device=seq_lens.device),
    )
    tail_start = torch.maximum(tail_start, sink_lens)
    tail_lens = torch.clamp(seq_lens - tail_start, min=0)

    # Total per-seq lens
    kv_lens = sink_lens + tail_lens
    
    if kv_indptr_out is None:
        kv_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
    else:
        kv_indptr = kv_indptr_out
        kv_indptr[0] = 0

    kv_indptr[1 : bs + 1] = torch.cumsum(kv_lens.to(torch.int32), dim=0)
    kv_indptr = kv_indptr[: bs + 1]

    # Allocate final indices buffer (int64 as used in Triton backends)
    total_len = int(kv_lens.sum().item())
    if kv_indices_out is None:
        kv_indices = torch.empty((total_len,), dtype=torch.int64, device=device)
    else:
        kv_indices = kv_indices_out[:total_len]
    
    if bs == 0:
        return kv_indptr, kv_indices, kv_lens

    # 1. Write Sink Tokens (at the beginning of each sequence's slot)
    # The kernel reads kv_indptr[b] to find the start position.
    # We pass kv_indptr directly.
    # We use sink_lens as the length.
    # Start index is 0 (default None).
    if S > 0:
        create_flashinfer_kv_indices_triton[(bs,)](
            req_to_token,
            req_pool_indices,
            sink_lens,
            kv_indptr,
            None,
            kv_indices,
            req_to_token.stride(0),
        )

    # 2. Write Tail Tokens (after sink tokens)
    # The kernel reads kv_indptr[b]. We want it to write at kv_indptr[b] + sink_lens[b].
    # So we construct a temporary pointer array.
    if W > 0:
        tail_dest_indptr = kv_indptr[:-1] + sink_lens.to(torch.int32)
        
        create_flashinfer_kv_indices_triton[(bs,)](
            req_to_token,
            req_pool_indices,
            tail_lens,
            tail_dest_indptr,
            tail_start,
            kv_indices,
            req_to_token.stride(0),
        )

    return kv_indptr, kv_indices, kv_lens
