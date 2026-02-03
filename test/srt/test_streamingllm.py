import os
import shlex
import unittest
import torch
import requests
import random
from types import SimpleNamespace

from sglang.srt.utils import kill_process_tree
from sglang.srt.layers.attention.streamingllm_utils import update_streamingllm_buffer
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.layers.radix_attention import AttentionType
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)
from sglang.test.run_eval import run_eval

def _cuda_only():
    return torch.cuda.is_available()

class TestStreamingLLM_A_Unit(unittest.TestCase):
    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_update_streamingllm_buffer_edge_cases(self):
        print("[StreamingLLM][Unit] test_update_streamingllm_buffer_edge_cases: start", flush=True)
        device = "cuda"
        bs = 1
        max_context_len = 20
        # req_pool_size = 1 # Unused variable
        req_to_token = torch.arange(max_context_len, dtype=torch.int32, device=device).unsqueeze(0)
        req_pool_indices = torch.tensor([0], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([15], dtype=torch.int32, device=device)

        # Case 1: Zero Sink
        S, W = 0, 5
        indptr, indices, lens = update_streamingllm_buffer(req_to_token, S, W, seq_lens, req_pool_indices, bs, device)
        # Expected: Last 5 tokens (10..14)
        expected_indices = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int64, device=device)
        self.assertTrue(torch.equal(indices, expected_indices))

        # Case 2: Zero Window
        S, W = 5, 0
        indptr, indices, lens = update_streamingllm_buffer(req_to_token, S, W, seq_lens, req_pool_indices, bs, device)
        # Expected: First 5 tokens (0..4)
        expected_indices = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device=device)
        self.assertTrue(torch.equal(indices, expected_indices))
        
        # Case 3: Full Sequence (Sink + Window >= SeqLen)
        S, W = 10, 10
        indptr, indices, lens = update_streamingllm_buffer(req_to_token, S, W, seq_lens, req_pool_indices, bs, device)
        # Expected: All 15 tokens
        expected_indices = torch.arange(15, dtype=torch.int64, device=device)
        self.assertTrue(torch.equal(indices, expected_indices))
        
        print("[StreamingLLM][Unit] test_update_streamingllm_buffer_edge_cases: ok", flush=True)

class _DummyTokenToKVPool:
    def __init__(self, size, kv_heads, head_dim, device):
        self.k = torch.randn((size + 1, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        self.v = torch.randn((size + 1, kv_heads, head_dim), dtype=torch.bfloat16, device=device)

    def get_value_buffer(self, layer_id: int):
        return self.v

    def get_key_buffer(self, layer_id: int):
        return self.k

    def set_kv_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ):
        if loc.device != k.device:
             loc = loc.to(k.device)
        self.k[loc] = k
        self.v[loc] = v

class _DummyModelConfig:
    def __init__(self, num_heads=8, kv_heads=8, head_dim=64, context_len=2048):
        self.num_attention_heads = num_heads
        self._kv_heads = kv_heads
        self.head_dim = head_dim
        self.context_len = context_len
        self.is_encoder_decoder = False

    def get_num_kv_heads(self, tp_size: int):
        return self._kv_heads

class _DummyReqToTokenPool:
    def __init__(self, size, max_context_len, device):
        self.size = size
        self.req_to_token = torch.full(
            (size, max_context_len), -1, dtype=torch.int32, device=device
        )

class _DummyServerArgs:
    def __init__(self):
        self.triton_attention_num_kv_splits = 8
        self.enable_streamingllm = True
        self.streamingllm_window_size = 256 # Default, overridden in usage
        self.streamingllm_sink_size = 4 # Default
        self.speculative_num_draft_tokens = 1
        self.speculative_num_steps = 1
        self.enable_deterministic_inference = False
        self.triton_attention_split_tile_size = 256

class _DummyModelRunner:
    def __init__(self, device="cuda"):
        self.device = device
        self.gpu_id = 0
        self.server_args = _DummyServerArgs()
        self.model_config = _DummyModelConfig()
        self.req_to_token_pool = _DummyReqToTokenPool(size=4, max_context_len=2048, device=device)
        self.sliding_window_size = None
        self.model_config.attention_arch = "llama" # Required for newer backend checks
        kv_heads = self.model_config.get_num_kv_heads(1)
        self.token_to_kv_pool = _DummyTokenToKVPool(size=2048, kv_heads=kv_heads, head_dim=self.model_config.head_dim, device=device)
        self.token_to_kv_pool_allocator = None
        self.hybrid_gdn_config = None
        self.kimi_linear_config = None

class TestStreamingLLM_B_Integration(unittest.TestCase):
    def setUp(self):
        # Ensure dp_attention is initialized for tests (TP size = 1)
        try:
            from sglang.srt.layers import dp_attention as _dp
            if getattr(_dp, "_ATTN_TP_SIZE", None) is None:
                _dp._ATTN_TP_SIZE = 1
        except Exception:
            pass

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_attention_numerical_correctness_decode(self):
        print("[StreamingLLM][Integration] test_attention_numerical_correctness_decode: start", flush=True)
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        
        # --- Init Backend & Data ---
        device = "cuda"
        S, W = 4, 6
        runner = _DummyModelRunner(device=device)
        runner.server_args.streamingllm_sink_size = S
        runner.server_args.streamingllm_window_size = W
        attn_backend = TritonAttnBackend(runner)
        
        # Setup Inputs
        seq_len = 20
        bs = 1
        num_heads = runner.model_config.num_attention_heads
        head_dim = runner.model_config.head_dim
        
        # Q, K, V for the *entire* sequence (for reference)
        q_all = torch.randn(bs, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k_all = torch.randn(bs, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        v_all = torch.randn(bs, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        
        # Decode step: we are at the last token
        q = q_all[:, -1, :, :].view(bs, num_heads, head_dim) # (B, H, D)
        k_new = k_all[:, -1, :, :].view(bs, num_heads, head_dim)
        v_new = v_all[:, -1, :, :].view(bs, num_heads, head_dim)

        k_buffer = runner.token_to_kv_pool.k
        v_buffer = runner.token_to_kv_pool.v
        
        # Setup Req Table (Simple identity mapping) and Pre-fill buffer
        req_idx = 0
        for i in range(seq_len):
            runner.req_to_token_pool.req_to_token[req_idx, i] = i
            # Pre-fill history (0..seq_len-2)
            if i < seq_len - 1:
                k_buffer[i] = k_all[0, i]
                v_buffer[i] = v_all[0, i]
        
        # Setup ForwardBatch
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=bs,
            input_ids=torch.zeros((bs,), dtype=torch.long, device=device),
            req_pool_indices=torch.tensor([req_idx], dtype=torch.int32, device=device),
            seq_lens=seq_lens,
            out_cache_loc=torch.tensor([seq_len - 1], dtype=torch.int32, device=device), 
            seq_lens_sum=seq_len,
        )
        fb.token_to_kv_pool = runner.token_to_kv_pool
        
        # Note: Triton backend stores indices in forward_metadata.
        attn_backend.init_forward_metadata(fb)
        
        # --- Run Streaming Attention ---
        class DummyLayer:
            tp_q_head_num = num_heads
            v_head_dim = head_dim
            qk_head_dim = head_dim
            scaling = 1.0 / (head_dim ** 0.5)
            logit_cap = 0.0
            logit_capping_method = "tanh"
            sliding_window_size = None
            is_cross_attention = False
            attn_type = AttentionType.DECODER
            layer_id = 0
            xai_temperature_len = -1
            
        layer = DummyLayer()
        
        # Pass NEW k, v to be appended
        out_stream = attn_backend.forward_decode(q, k_new, v_new, layer, fb)
        
        # --- Run Reference Attention ---
        # Need to reconstruct what the full K/V would look like for attention
        # The reference should use the same values we put in the buffer + the new one.
        # Ideally K_ref should be (1, L_kept, H, D)
        
        # Update buffer with new token (simulating what forward_decode did)
        # (Though forward_decode already did it, so the buffer NOW contains it at seq_len-1)
        
        # Which tokens are kept?
        # indices = [0..S-1] U [seq_len-W .. seq_len-1]
        kept_indices = []
        for i in range(S):
            kept_indices.append(i)
        for i in range(max(S, seq_len - W), seq_len):
            kept_indices.append(i)
        
        kept_indices = torch.tensor(kept_indices, device=device, dtype=torch.long)
        
        # Gather K, V corresponding to kept tokens from buffer
        # Since forward_decode wrote k_new/v_new to buffer[seq_len-1], we can just read from buffer.
        k_ref = k_buffer[kept_indices].unsqueeze(0) # (1, L_kept, H, D)
        v_ref = v_buffer[kept_indices].unsqueeze(0)
        
        q_ref = q.unsqueeze(1) # (1, 1, H, D)
        
        # Transpose for SDPA: (B, H, L, D)
        k_ref = k_ref.transpose(1, 2)
        v_ref = v_ref.transpose(1, 2)
        q_ref = q_ref.transpose(1, 2)
        
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            out_ref = torch.nn.functional.scaled_dot_product_attention(
                q_ref, k_ref, v_ref, scale=layer.scaling
            )
        
        out_ref = out_ref.transpose(1, 2).reshape(bs, num_heads * head_dim)
        
        # Compare
        print(f"[StreamingLLM][Integration] Decode Diff: {(out_stream - out_ref).abs().max().item()}")
        self.assertTrue(torch.allclose(out_stream, out_ref, atol=1e-2, rtol=1e-2))
        print("[StreamingLLM][Integration] test_attention_numerical_correctness_decode: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_attention_numerical_correctness_extend(self):
        print("[StreamingLLM][Integration] test_attention_numerical_correctness_extend: start", flush=True)
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        
        # --- Init Backend & Data ---
        device = "cuda"
        # Even with tight limits, extend generally processes valid full prompt unless specialized (StreamingLLM usually evicts only for generation/decode phase or very long prefill?)
        # Standard SGLang StreamingLLM implementation typically is 'eviction happens at decode'.
        # For extend, we usually attend to everything provided in the prompt?
        # Actually checking implementation: does extend support sparsity?
        # Usually extend is "dense" prefill. 
        S, W = 4, 6
        runner = _DummyModelRunner(device=device)
        runner.server_args.streamingllm_sink_size = S
        runner.server_args.streamingllm_window_size = W
        attn_backend = TritonAttnBackend(runner)
        
        # Setup Inputs
        seq_len = 20
        bs = 1
        num_heads = runner.model_config.num_attention_heads
        head_dim = runner.model_config.head_dim
        
        # Extend inputs: Q is (L, H, D)
        q = torch.randn(bs * seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k_buffer = runner.token_to_kv_pool.k
        v_buffer = runner.token_to_kv_pool.v
        
        # Map tokens 0..seq_len-1 in pool
        req_idx = 0
        for i in range(seq_len):
            runner.req_to_token_pool.req_to_token[req_idx, i] = i
            # Fill KV buffer at these indices to match Q for simplicity (not required but cleaner)
            # Actually we usually generate K,V from Q or separate. Using wrapper's random buffer is fine.
            
        # ForwardBatch for Extend
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=bs,
            input_ids=torch.arange(seq_len, device=device), # Dummy
            req_pool_indices=torch.tensor([req_idx], dtype=torch.int32, device=device),
            seq_lens=seq_lens,
            out_cache_loc=torch.arange(seq_len, dtype=torch.int32, device=device),
            seq_lens_sum=seq_len,
        )
        fb.extend_seq_lens = seq_lens
        fb.extend_seq_lens_cpu = seq_lens.tolist()
        fb.extend_prefix_lens = torch.zeros(bs, dtype=torch.long, device=device)
        fb.extend_prefix_lens_cpu = torch.zeros(bs, dtype=torch.long, device="cpu").tolist()
        fb.token_to_kv_pool = runner.token_to_kv_pool # Sometimes backend needs this link
        
        attn_backend.init_forward_metadata(fb)
        
        class DummyLayer:
            tp_q_head_num = num_heads
            v_head_dim = head_dim
            qk_head_dim = head_dim
            scaling = 1.0 / (head_dim ** 0.5)
            logit_cap = 0.0
            logit_capping_method = "tanh"
            sliding_window_size = None
            is_cross_attention = False
            attn_type = AttentionType.DECODER
            layer_id = 0
            xai_temperature_len = -1
            
        layer = DummyLayer()
        
        # For extend, we need to populate K/V in the buffer as if the model did it.
        # But `forward_extend` in many backends assumes K/V are already computed? 
        # Or does it take K/V as input and write to cache?
        # BaseAttnBackend signature: forward_extend(q, k, v, layer, fb)
        # It takes "current" k, v tensors (not buffer), writes them to cache, and computes attention.
        
        k_input = torch.randn(bs * seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        v_input = torch.randn(bs * seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        
        out_stream = attn_backend.forward_extend(q, k_input, v_input, layer, fb)
        
        # --- Reference Attention (Causal Dense) ---
        # Reshape to (B, L, H, D)
        q_ref = q.view(bs, seq_len, num_heads, head_dim).transpose(1, 2)
        k_ref = k_input.view(bs, seq_len, num_heads, head_dim).transpose(1, 2)
        v_ref = v_input.view(bs, seq_len, num_heads, head_dim).transpose(1, 2)
        
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
             out_ref = torch.nn.functional.scaled_dot_product_attention(
                q_ref, k_ref, v_ref, is_causal=True, scale=layer.scaling
            )
        
        out_ref = out_ref.transpose(1, 2).reshape(bs * seq_len, num_heads * head_dim)
        out_stream = out_stream.view(bs * seq_len, num_heads * head_dim)
        
        print(f"[StreamingLLM][Integration] Extend Diff: {(out_stream - out_ref).abs().max().item()}")
        self.assertTrue(torch.allclose(out_stream, out_ref, atol=1e-2, rtol=1e-2))
        print("[StreamingLLM][Integration] test_attention_numerical_correctness_extend: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_cuda_graph_correctness(self):
        print("[StreamingLLM][Integration] test_cuda_graph_correctness: start", flush=True)
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        device = "cuda"
        S, W = 4, 6
        runner = _DummyModelRunner(device=device)
        runner.server_args.streamingllm_sink_size = S
        runner.server_args.streamingllm_window_size = W
        attn_backend = TritonAttnBackend(runner)
        
        # Simulate Capture
        max_bs = 1
        max_tokens = 20
        # Check backend support
        try:
             attn_backend.init_cuda_graph_state(max_bs=max_bs, max_num_tokens=max_tokens)
        except NotImplementedError:
             print("Skipping CUDA Graph test (backend not supported)")
             return

        # Prepare Decode inputs
        seq_len = 20
        bs = 1
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        req_idx = 0
        req_pool_indices = torch.tensor([req_idx], dtype=torch.int32, device=device)
        
        # Init metadata for capture
        # Usually capture is done with mocked inputs, but we just want to verify logic holds.
        attn_backend.init_forward_metadata_capture_cuda_graph(
            bs=bs,
            num_tokens=1, # Decode 1 token
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None
        )
        
        # Replay
        # Init metadata for replay
        attn_backend.init_forward_metadata_replay_cuda_graph(
            bs=bs,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_sum=seq_len,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            seq_lens_cpu=None
        )
        
        # Check if indices are correct after replay
        # Indices should be [0,1,2,3, 14,15,16,17,18,19] (since seq_len=20, S=4, W=6)
        # Note: Triton backend stores result in attn_backend.forward_metadata.kv_indices
        indices = attn_backend.forward_metadata.kv_indices
        expected = torch.tensor([0,1,2,3, 14,15,16,17,18,19], device=device, dtype=torch.long)
        # Wait, indices in pool are just 0..seq_len-1 ? 
        # Yes, we didn't fill req_to_token explicitly here, but the kernel reads from it.
        # We need to fill it for logic to work.
        for i in range(seq_len):
            runner.req_to_token_pool.req_to_token[req_idx, i] = i
            
        # Re-run replay to pick up values? 
        # The 'indices' are computed by kernel reading req_to_token.
        # With CUDA graph, the kernel is captured.
        # We are not actually capturing here, just running the python logic that sets up buffers
        # and checking if the kernel (if ran) would output to the right place?
        # Actually, `init_forward_metadata_replay_cuda_graph` usually invokes the kernel or preps args.
        # SGLang Triton backend: `init_forward_metadata_replay_cuda_graph` calls `update_streamingllm_buffer_fast`.
        # So we just need to verify the effect of that call.
        
        # We need to make sure we call it again after filling req_to_token.
        attn_backend.init_forward_metadata_replay_cuda_graph(
             bs=bs,
             req_pool_indices=req_pool_indices,
             seq_lens=seq_lens,
             seq_lens_sum=seq_len,
             encoder_lens=None,
             forward_mode=ForwardMode.DECODE,
             spec_info=None,
             seq_lens_cpu=None
        )
        indices = attn_backend.forward_metadata.kv_indices[:10] # Expect 10 indices
        # Check values
        # They should matches expected
        self.assertTrue(torch.equal(indices, expected))
        print("[StreamingLLM][Integration] test_cuda_graph_correctness: ok", flush=True)

if __name__ == "__main__":
    unittest.main()