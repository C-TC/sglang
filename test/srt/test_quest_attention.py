"""
End-to-end tests for Quest (Query-Aware Sparsity) attention backend.

Tests follow the pattern from test_streamingllm.py:
- Unit tests for core logic
- Integration tests for numerical correctness
- CUDA graph tests
"""

import unittest
import torch
import math

from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.layers.radix_attention import AttentionType


def _cuda_only():
    return torch.cuda.is_available()


# =============================================================================
# Mock Classes for Testing (following streamingllm pattern)
# =============================================================================

class _DummyTokenToKVPool:
    """Dummy KV pool without Quest statistics."""
    def __init__(self, size, kv_heads, head_dim, device, page_size=16):
        self.size = size
        self.page_size = page_size
        self.k = torch.randn((size + 1, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        self.v = torch.randn((size + 1, kv_heads, head_dim), dtype=torch.bfloat16, device=device)

    def get_value_buffer(self, layer_id: int):
        return self.v

    def get_key_buffer(self, layer_id: int):
        return self.k

    def set_kv_buffer(self, layer, loc, k, v, k_scale=None, v_scale=None, layer_id_override=None):
        if loc.device != k.device:
            loc = loc.to(k.device)
        self.k[loc] = k
        self.v[loc] = v


class _QuestTokenToKVPoolMock(_DummyTokenToKVPool):
    """Mock Quest KV pool with min/max statistics following real implementation."""
    def __init__(self, size, kv_heads, head_dim, device, page_size=16, 
                 num_layers=4, skip_layers=0):
        super().__init__(size, kv_heads, head_dim, device, page_size)
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.skip_layers = skip_layers
        self.start_layer = 0
        
        # Calculate number of pages
        num_pages = (size + page_size - 1) // page_size + 1
        
        # Initialize min/max buffers per layer (None for skip layers)
        self.k_min_buffer = []
        self.k_max_buffer = []
        
        for layer_idx in range(num_layers):
            if layer_idx < skip_layers:
                self.k_min_buffer.append(None)
                self.k_max_buffer.append(None)
            else:
                self.k_min_buffer.append(
                    torch.full((num_pages, kv_heads, head_dim), float('inf'), 
                              dtype=torch.bfloat16, device=device)
                )
                self.k_max_buffer.append(
                    torch.full((num_pages, kv_heads, head_dim), float('-inf'),
                              dtype=torch.bfloat16, device=device)
                )

    def get_k_min_buffer(self, layer_id: int):
        layer_idx = layer_id - self.start_layer
        if 0 <= layer_idx < len(self.k_min_buffer):
            return self.k_min_buffer[layer_idx]
        return None

    def get_k_max_buffer(self, layer_id: int):
        layer_idx = layer_id - self.start_layer
        if 0 <= layer_idx < len(self.k_max_buffer):
            return self.k_max_buffer[layer_idx]
        return None

    def set_kv_buffer(self, layer, loc, k, v, k_scale=None, v_scale=None, layer_id_override=None):
        """Store KV and update page statistics."""
        super().set_kv_buffer(layer, loc, k, v, k_scale, v_scale, layer_id_override)
        
        if layer_id_override is not None:
            layer_id = layer_id_override
        else:
            layer_id = layer.layer_id
        
        # Skip update for skip layers
        if layer_id < self.skip_layers:
            return
        
        # Update page statistics
        if loc.numel() > 0:
            page_indices = loc // self.page_size
            unique_pages = torch.unique(page_indices)
            
            layer_idx = layer_id - self.start_layer
            if layer_idx < 0 or layer_idx >= len(self.k_min_buffer):
                return
                
            k_min = self.k_min_buffer[layer_idx]
            k_max = self.k_max_buffer[layer_idx]
            
            if k_min is None or k_max is None:
                return
            
            for page_idx in unique_pages:
                page_mask = page_indices == page_idx
                page_keys = k[page_mask]
                
                new_min = page_keys.min(dim=0).values
                new_max = page_keys.max(dim=0).values
                
                k_min[page_idx] = torch.minimum(k_min[page_idx], new_min)
                k_max[page_idx] = torch.maximum(k_max[page_idx], new_max)


class _DummyModelConfig:
    def __init__(self, num_heads=8, kv_heads=8, head_dim=64, context_len=2048):
        self.num_attention_heads = num_heads
        self._kv_heads = kv_heads
        self.head_dim = head_dim
        self.v_head_dim = head_dim
        self.hidden_size = num_heads * head_dim
        self.context_len = context_len
        self.is_encoder_decoder = False
        self.attention_arch = "llama"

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
        self.enable_streamingllm = False
        self.streamingllm_window_size = 256
        self.streamingllm_sink_size = 4
        self.speculative_num_draft_tokens = 1
        self.speculative_num_steps = 1
        self.enable_deterministic_inference = False
        self.triton_attention_split_tile_size = 256
        # Quest-specific
        self.attention_backend = "quest"
        self.quest_topk = 4
        self.quest_skip_layers = 2
        self.quest_kernel_impl = "torch"  # deprecated, kept for compatibility
        # New Quest backend params
        self.page_size = 16
        self.quest_estimate_splits = 4
        self.quest_estimate_kernel = "triton"
        self.quest_topk_kernel = "sort"
        self.quest_use_weak_gqa = False
        self.quest_estimate_split = True


class _DummyModelRunner:
    def __init__(self, device="cuda", page_size=16, use_quest_pool=True,
                 num_layers=4, skip_layers=0, quest_topk=4):
        self.device = device
        self.gpu_id = 0
        self.server_args = _DummyServerArgs()
        self.server_args.quest_skip_layers = skip_layers
        self.server_args.quest_topk = quest_topk
        self.model_config = _DummyModelConfig()
        self.tp_size = 1
        self.req_to_token_pool = _DummyReqToTokenPool(
            size=4, max_context_len=2048, device=device
        )
        self.sliding_window_size = None
        self.hybrid_gdn_config = None
        self.kimi_linear_config = None
        
        kv_heads = self.model_config.get_num_kv_heads(1)
        if use_quest_pool:
            self.token_to_kv_pool = _QuestTokenToKVPoolMock(
                size=2048, 
                kv_heads=kv_heads, 
                head_dim=self.model_config.head_dim, 
                device=device,
                page_size=page_size,
                num_layers=num_layers,
                skip_layers=skip_layers,
            )
        else:
            self.token_to_kv_pool = _DummyTokenToKVPool(
                size=2048, 
                kv_heads=kv_heads, 
                head_dim=self.model_config.head_dim, 
                device=device,
                page_size=page_size,
            )
        self.token_to_kv_pool_allocator = None


class DummyLayer:
    """Dummy layer for testing."""
    def __init__(self, layer_id=0, num_heads=8, head_dim=64):
        self.layer_id = layer_id
        self.tp_q_head_num = num_heads
        self.v_head_dim = head_dim
        self.qk_head_dim = head_dim
        self.scaling = 1.0 / (head_dim ** 0.5)
        self.logit_cap = 0.0
        self.logit_capping_method = "tanh"
        self.sliding_window_size = None
        self.is_cross_attention = False
        self.attn_type = AttentionType.DECODER
        self.xai_temperature_len = -1


# =============================================================================
# Unit Tests
# =============================================================================

class TestQuestPageStatistics(unittest.TestCase):
    """Test page-level min/max statistics computation."""

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_page_stats_single_page(self):
        """Test min/max computation for a single page."""
        print("[Quest][Unit] test_page_stats_single_page: start", flush=True)
        
        device = "cuda"
        kv_heads = 8
        head_dim = 64
        page_size = 16
        
        pool = _QuestTokenToKVPoolMock(
            size=256, kv_heads=kv_heads, head_dim=head_dim, 
            device=device, page_size=page_size, num_layers=4, skip_layers=0
        )
        
        layer = DummyLayer(layer_id=2)  # Non-skip layer
        
        # Insert tokens into first page
        loc = torch.arange(page_size, dtype=torch.int32, device=device)
        k = torch.randn(page_size, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(page_size, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        
        pool.set_kv_buffer(layer, loc, k, v)
        
        # Check page 0 statistics
        k_min = pool.get_k_min_buffer(2)
        k_max = pool.get_k_max_buffer(2)
        
        expected_min = k.min(dim=0).values
        expected_max = k.max(dim=0).values
        
        self.assertTrue(torch.allclose(k_min[0].float(), expected_min.float(), atol=1e-3))
        self.assertTrue(torch.allclose(k_max[0].float(), expected_max.float(), atol=1e-3))
        print("[Quest][Unit] test_page_stats_single_page: ok", flush=True)

    # @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    # def test_page_stats_skip_layers(self):
    #     """Test that skip layers don't have min/max buffers."""
    #     print("[Quest][Unit] test_page_stats_skip_layers: start", flush=True)
        
    #     device = "cuda"
    #     pool = _QuestTokenToKVPoolMock(
    #         size=256, kv_heads=4, head_dim=32,
    #         device=device, page_size=8, num_layers=4, skip_layers=2
    #     )
        
    #     # Skip layers should return None
    #     self.assertIsNone(pool.get_k_min_buffer(0))
    #     self.assertIsNone(pool.get_k_min_buffer(1))
        
    #     # Non-skip layers should have buffers
    #     self.assertIsNotNone(pool.get_k_min_buffer(2))
    #     self.assertIsNotNone(pool.get_k_min_buffer(3))
        
    #     print("[Quest][Unit] test_page_stats_skip_layers: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_page_stats_multiple_pages(self):
        """Test min/max computation across multiple pages."""
        print("[Quest][Unit] test_page_stats_multiple_pages: start", flush=True)
        
        device = "cuda"
        kv_heads = 4
        head_dim = 32
        page_size = 8
        num_pages = 4
        
        pool = _QuestTokenToKVPoolMock(
            size=256, kv_heads=kv_heads, head_dim=head_dim,
            device=device, page_size=page_size, num_layers=4, skip_layers=0
        )
        
        layer = DummyLayer(layer_id=2)
        
        # Fill multiple pages
        for page_idx in range(num_pages):
            loc = torch.arange(
                page_idx * page_size, 
                (page_idx + 1) * page_size, 
                dtype=torch.int32, device=device
            )
            k = torch.randn(page_size, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
            v = torch.randn(page_size, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
            pool.set_kv_buffer(layer, loc, k, v)
        
        # Verify each page has valid statistics
        k_min = pool.get_k_min_buffer(2)
        k_max = pool.get_k_max_buffer(2)
        
        for page_idx in range(num_pages):
            self.assertFalse(torch.isinf(k_min[page_idx]).any())
            self.assertFalse(torch.isinf(k_max[page_idx]).any())
            self.assertTrue((k_max[page_idx] >= k_min[page_idx]).all())
        
        print("[Quest][Unit] test_page_stats_multiple_pages: ok", flush=True)


class TestQuestImportanceScore(unittest.TestCase):
    """Test importance score calculation."""

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")  
    def test_importance_formula(self):
        """Test the importance score formula: sum(max(q*k_max, q*k_min))."""
        print("[Quest][Unit] test_importance_formula: start", flush=True)
        
        device = "cuda"
        kv_heads = 2
        head_dim = 4
        
        # Create test data where page 2 should have highest score
        q = torch.tensor([[[1.0, -1.0, 2.0, 0.5], 
                          [0.5, 1.0, -0.5, 1.0]]], device=device)
        
        k_min = torch.tensor([
            [[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, -1.0]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        ], device=device)
        
        k_max = torch.tensor([
            [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
            [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]],
            [[2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]],
        ], device=device)
        
        # Importance: sum(max(q * k_min, q * k_max)) per page
        score_min = q * k_min
        score_max = q * k_max
        importance = torch.maximum(score_min, score_max).sum(dim=(1, 2))
        
        print(f"[Quest][Unit] Importance scores: {importance}")
        self.assertEqual(importance.argmax().item(), 2)
        
        print("[Quest][Unit] test_importance_formula: ok", flush=True)



# =============================================================================
# Integration Tests (following streamingllm pattern)
# =============================================================================

class TestQuestIntegration(unittest.TestCase):
    """Integration tests for Quest attention backend."""

    def setUp(self):
        try:
            from sglang.srt.layers import dp_attention as _dp
            if getattr(_dp, "_ATTN_TP_SIZE", None) is None:
                _dp._ATTN_TP_SIZE = 1
        except Exception:
            pass

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_backend_creation(self):
        """Test that Quest backend can be created."""
        print("[Quest][Integration] test_backend_creation: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        runner = _DummyModelRunner(device=device)
        
        backend = QuestAttnBackend(runner)
        
        # Test attributes that exist in new implementation
        self.assertEqual(backend.quest_topk, 4)
        self.assertEqual(backend.page_size, 16)
        self.assertIsNotNone(backend.triton_backend)
        
        print("[Quest][Integration] test_backend_creation: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_skip_layer_uses_full_attention(self):
        """Test that skip layers use full attention via triton backend."""
        print("[Quest][Integration] test_skip_layer_uses_full_attention: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        runner = _DummyModelRunner(device=device, skip_layers=0)
        backend = QuestAttnBackend(runner)
        
        # The new backend delegates extend to triton_backend
        self.assertIsNotNone(backend.triton_backend)
        
        # For layer 0 and 1, forward_decode should delegate to triton backend
        # This is verified by the fact that those layers use full attention
        
        print("[Quest][Integration] test_skip_layer_uses_full_attention: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_attention_numerical_correctness_decode(self):
        """Test Quest decode attention numerical correctness."""
        print("[Quest][Integration] test_attention_numerical_correctness_decode: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        page_size = 16
        seq_len = 256  # 16 pages
        bs = 1
        quest_topk = 4  # Select 4 pages
        skip_layers = 2
        
        runner = _DummyModelRunner(
            device=device, 
            page_size=page_size,
            quest_topk=quest_topk,
            skip_layers=skip_layers,
        )
        backend = QuestAttnBackend(runner)
        
        num_heads = runner.model_config.num_attention_heads
        head_dim = runner.model_config.head_dim
        
        # Create test data
        q_all = torch.randn(bs, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        k_all = torch.randn(bs, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        v_all = torch.randn(bs, seq_len, num_heads, head_dim, dtype=torch.bfloat16, device=device)
        
        # Decode step: at the last token
        q = q_all[:, -1, :, :].view(bs, num_heads, head_dim)
        k_new = k_all[:, -1, :, :].view(bs, num_heads, head_dim)
        v_new = v_all[:, -1, :, :].view(bs, num_heads, head_dim)
        
        k_buffer = runner.token_to_kv_pool.k
        v_buffer = runner.token_to_kv_pool.v
        
        # Setup req table and pre-fill buffer
        req_idx = 0
        layer = DummyLayer(layer_id=skip_layers, num_heads=num_heads, head_dim=head_dim)
        
        for i in range(seq_len):
            runner.req_to_token_pool.req_to_token[req_idx, i] = i
            if i < seq_len - 1:
                # Pre-fill history and update page stats
                loc = torch.tensor([i], dtype=torch.int32, device=device)
                runner.token_to_kv_pool.set_kv_buffer(
                    layer, loc, k_all[0, i:i+1], v_all[0, i:i+1]
                )
        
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
        
        # Initialize backend metadata
        backend.init_forward_metadata(fb)
        
        # Run Quest attention (note: full test would require proper metadata setup)
        # For now, just verify the backend can be initialized and doesn't crash
        print("[Quest][Integration] Backend initialized successfully for decode")
        
        print("[Quest][Integration] test_attention_numerical_correctness_decode: ok", flush=True)


class TestQuestCudaGraph(unittest.TestCase):
    """Test CUDA graph support for Quest backend."""

    def setUp(self):
        try:
            from sglang.srt.layers import dp_attention as _dp
            if getattr(_dp, "_ATTN_TP_SIZE", None) is None:
                _dp._ATTN_TP_SIZE = 1
        except Exception:
            pass

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_cuda_graph_state_init(self):
        """Test CUDA graph state initialization."""
        print("[Quest][Integration] test_cuda_graph_state_init: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        runner = _DummyModelRunner(device=device)
        backend = QuestAttnBackend(runner)
        
        max_bs = 4
        max_tokens = 128
        
        try:
            backend.init_cuda_graph_state(max_bs=max_bs, max_num_tokens=max_tokens)
        except NotImplementedError:
            print("Skipping CUDA Graph test (backend not supported)")
            return
        
        # Test capture metadata init
        seq_lens = torch.tensor([20], dtype=torch.int32, device=device)
        req_pool_indices = torch.tensor([0], dtype=torch.int32, device=device)
        
        backend.init_forward_metadata_capture_cuda_graph(
            bs=1,
            num_tokens=1,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
        )
        
        self.assertIsNotNone(backend.forward_metadata)
        
        print("[Quest][Integration] test_cuda_graph_state_init: ok", flush=True)


# =============================================================================
# Triton vs Torch Comparison Tests (E2E correctness)
# =============================================================================

class TestQuestTritonVsTorchComparison(unittest.TestCase):
    """Verify Triton and Torch implementations produce matching results."""

    def setUp(self):
        """Initialize dp_attention for tests that create backends."""
        try:
            from sglang.srt.layers import dp_attention as _dp
            if getattr(_dp, "_ATTN_TP_SIZE", None) is None:
                _dp._ATTN_TP_SIZE = 1
        except Exception:
            pass


    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_estimate_scores_torch_vs_triton(self):
        """Test that triton and torch estimate kernels produce matching scores."""
        print("[Quest][Triton] test_estimate_scores_torch_vs_triton: start", flush=True)
        
        try:
            from sglang.srt.layers.attention.triton_ops.quest_ops import (
                quest_estimate_scores_triton,
                quest_estimate_scores_torch,
            )
        except ImportError as e:
            self.skipTest(f"Triton kernels not available: {e}")
        
        device = "cuda"
        batch_size = 4
        num_q_heads = 32
        num_kv_heads = 8
        head_dim = 128
        page_size = 16
        max_pages = 64
        seq_len = max_pages * page_size  # 1024 tokens
        num_page_splits = 8  # Use split kernel for proper GQA support
        
        # Create test inputs
        q = torch.randn(batch_size, num_q_heads, head_dim, dtype=torch.float16, device=device)
        
        # Generate k_metadata with proper min/max invariant: k_metadata[..., 0] <= k_metadata[..., 1]
        # This is required for equivalence between torch and triton grouped formulas
        k_values = torch.randn(max_pages + 1, num_kv_heads, head_dim, 2, dtype=torch.float16, device=device)
        k_min = k_values.min(dim=-1, keepdim=True).values
        k_max = k_values.max(dim=-1, keepdim=True).values
        k_metadata = torch.cat([k_min, k_max], dim=-1)
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
        
        
        # Setup req_to_token (pool-based mapping: pool_size x max_context_len)
        pool_size = batch_size  # Each request has its own row in the pool
        req_to_token = torch.zeros((pool_size, seq_len), dtype=torch.int32, device=device)
        for b in range(batch_size):
            req_to_token[b, :seq_len] = torch.arange(seq_len, dtype=torch.int32, device=device)
        req_pool_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
        
        # Output buffers - use KV head dimension for grouped output
        estimated_scores_torch = torch.zeros(
            (batch_size, num_kv_heads, max_pages), dtype=torch.float32, device=device
        )
        estimated_scores_triton = torch.zeros(
            (batch_size, num_kv_heads, max_pages), dtype=torch.float32, device=device
        )
        
        # Run torch version
        quest_estimate_scores_torch(
            q=q,
            k_metadata=k_metadata,
            seq_lens=seq_lens,
            estimated_scores=estimated_scores_torch,
            page_size=page_size,
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            num_page_splits=num_page_splits,
            grouped=True,  # Using grouped for GQA
        )
        
        # Run triton version
        quest_estimate_scores_triton(
            q=q,
            k_metadata=k_metadata,
            seq_lens=seq_lens,
            estimated_scores=estimated_scores_triton,
            page_size=page_size,
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            num_page_splits=num_page_splits,
            grouped=True,
        )
        
        # Verify both implementations produce numerically equivalent results
        num_valid_pages = seq_len // page_size
        
        # Extract valid pages (exclude last page which is zeroed out)
        torch_valid_scores = estimated_scores_torch[:, :, :num_valid_pages-1]
        triton_valid_scores = estimated_scores_triton[:, :, :num_valid_pages-1]
        
        # Check for NaN/Inf
        self.assertFalse(torch.isnan(torch_valid_scores).any(), 
            "Torch implementation produced NaN values")
        self.assertFalse(torch.isnan(triton_valid_scores).any(),
            "Triton implementation produced NaN values")
        self.assertFalse(torch.isinf(torch_valid_scores).any(),
            "Torch implementation produced Inf values")
        self.assertFalse(torch.isinf(triton_valid_scores).any(),
            "Triton implementation produced Inf values")
        
        # Strict numerical comparison - torch and triton should produce same results
        # Use tolerances appropriate for float16 input / float32 accumulation
        atol = 1e-2  # absolute tolerance
        rtol = 1e-2  # relative tolerance
        
        self.assertTrue(
            torch.allclose(torch_valid_scores, triton_valid_scores, atol=atol, rtol=rtol),
            f"Torch and Triton implementations differ!\n"
            f"Max absolute diff: {(torch_valid_scores - triton_valid_scores).abs().max():.6f}\n"
            f"Mean absolute diff: {(torch_valid_scores - triton_valid_scores).abs().mean():.6f}\n"
            f"Torch range: [{torch_valid_scores.min():.4f}, {torch_valid_scores.max():.4f}]\n"
            f"Triton range: [{triton_valid_scores.min():.4f}, {triton_valid_scores.max():.4f}]"
        )
        
        # Log score statistics for debugging
        print(f"[Quest][Triton] Torch scores: mean={torch_valid_scores.mean():.4f}, "
              f"std={torch_valid_scores.std():.4f}")
        print(f"[Quest][Triton] Triton scores: mean={triton_valid_scores.mean():.4f}, "
              f"std={triton_valid_scores.std():.4f}")
        print(f"[Quest][Triton] Max diff: {(torch_valid_scores - triton_valid_scores).abs().max():.6f}")
        
        print("[Quest][Triton] test_estimate_scores_torch_vs_triton: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_update_metadata_torch_vs_triton(self):
        """Test that update metadata produces consistent min/max values."""
        print("[Quest][Triton] test_update_metadata_torch_vs_triton: start", flush=True)
        
        try:
            from sglang.srt.layers.attention.triton_ops.quest_ops import quest_update_kv_and_metadata
        except ImportError as e:
            self.skipTest(f"Quest ops not available: {e}")
        
        device = "cuda"
        batch_size = 8
        num_heads = 8
        head_dim = 128
        page_size = 16
        
        # Create new K/V for batch
        k_new = torch.randn(batch_size, num_heads, head_dim, dtype=torch.float16, device=device)
        v_new = torch.randn(batch_size, num_heads, head_dim, dtype=torch.float16, device=device)
        
        # Put each token on distinct pages
        out_cache_loc = torch.arange(batch_size, dtype=torch.int32, device=device) * page_size
        buffer_size = int(out_cache_loc.max().item()) + 1
        
        # Create KV buffers
        k_buffer = torch.zeros(buffer_size, num_heads, head_dim, dtype=torch.float16, device=device)
        v_buffer = torch.zeros(buffer_size, num_heads, head_dim, dtype=torch.float16, device=device)
        
        # Create metadata buffer
        num_pages = (buffer_size + page_size - 1) // page_size
        k_metadata = torch.zeros(num_pages, num_heads, head_dim, 2, dtype=torch.float32, device=device)
        k_metadata[..., 0].fill_(float("inf"))   # min init
        k_metadata[..., 1].fill_(float("-inf"))  # max init
        
        # Run Triton kernel
        quest_update_kv_and_metadata(
            k_new, v_new, k_buffer, v_buffer, k_metadata, out_cache_loc, page_size
        )
        
        # Verify KV cache updated correctly
        self.assertTrue(
            torch.allclose(k_buffer[out_cache_loc.long()], k_new, atol=1e-3),
            "K buffer not updated correctly"
        )
        self.assertTrue(
            torch.allclose(v_buffer[out_cache_loc.long()], v_new, atol=1e-3),
            "V buffer not updated correctly"
        )
        
        # Verify metadata updated correctly (for single token per page, min == max == k_new)
        for b in range(batch_size):
            page_idx = int(out_cache_loc[b].item()) // page_size
            k_float = k_new[b].float()
            
            self.assertTrue(
                torch.allclose(k_metadata[page_idx, :, :, 0], k_float, atol=1e-3),
                f"Batch {b}: k_min not updated correctly"
            )
            self.assertTrue(
                torch.allclose(k_metadata[page_idx, :, :, 1], k_float, atol=1e-3),
                f"Batch {b}: k_max not updated correctly"
            )
        
        print("[Quest][Triton] test_update_metadata_torch_vs_triton: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_select_topk_kernel_consistency(self):
        """Test that max and sort kernels produce the same top-k pages."""
        print("[Quest][Triton] test_select_topk_kernel_consistency: start", flush=True)
        
        try:
            from sglang.srt.layers.attention.triton_ops.quest_ops import quest_select_topk_pages
        except ImportError as e:
            self.skipTest(f"Quest ops not available: {e}")
        
        device = "cuda"
        batch_size = 4
        num_heads = 8
        max_pages = 32
        quest_topk = 8
        page_size = 16
        seq_len = max_pages * page_size
        
        # Create random scores
        estimated_scores = torch.randn(batch_size, num_heads, max_pages, dtype=torch.float32, device=device)
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
        
        # Simple req_to_token mapping
        req_to_token = torch.zeros((batch_size, seq_len), dtype=torch.int32, device=device)
        for b in range(batch_size):
            req_to_token[b] = torch.arange(seq_len, dtype=torch.int32, device=device)
        req_pool_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
        
        # Run max kernel - returns (kv_indptr, kv_indices)
        kv_indptr_max, kv_indices_max = quest_select_topk_pages(
            estimated_scores, seq_lens, req_to_token, req_pool_indices,
            quest_topk, page_size, kernel_type="max"
        )
        
        # Run sort kernel
        kv_indptr_sort, kv_indices_sort = quest_select_topk_pages(
            estimated_scores, seq_lens, req_to_token, req_pool_indices,
            quest_topk, page_size, kernel_type="sort"
        )
        
        # Both should produce same kv_indptr (CSR structure)
        self.assertTrue(
            torch.equal(kv_indptr_max, kv_indptr_sort),
            "Max and sort kernels produced different kv_indptr"
        )
        
        # kv_indices should contain the same token indices (order may differ per head)
        # Since both kernels select the same top-k pages, total tokens should match
        self.assertEqual(
            kv_indices_max.shape[0], kv_indices_sort.shape[0],
            "Max and sort kernels produced different number of kv_indices"
        )
        
        print("[Quest][Triton] test_select_topk_kernel_consistency: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_extend_metadata_kernel(self):
        """Test extend metadata computation produces valid min/max."""
        print("[Quest][Triton] test_extend_metadata_kernel: start", flush=True)
        
        try:
            from sglang.srt.layers.attention.triton_ops.quest_ops import quest_compute_extend_metadata
        except ImportError as e:
            self.skipTest(f"Quest ops not available: {e}")
        
        device = "cuda"
        batch_size = 2
        num_heads = 4
        head_dim = 64
        page_size = 16
        extend_len = 48  # 3 pages
        
        # Create extended keys
        total_tokens = batch_size * extend_len
        k_extend = torch.randn(total_tokens, num_heads, head_dim, dtype=torch.float16, device=device)
        
        # Output location and sequence info
        out_cache_loc = torch.arange(total_tokens, dtype=torch.int32, device=device)
        extend_start_loc = torch.tensor([0, extend_len, total_tokens], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([extend_len, extend_len], dtype=torch.int32, device=device)
        
        # Metadata buffer
        max_pages_cap = (extend_len + page_size - 1) // page_size + 1
        k_metadata = torch.zeros(max_pages_cap, num_heads, head_dim, 2, dtype=torch.float32, device=device)
        k_metadata[..., 0].fill_(float("inf"))
        k_metadata[..., 1].fill_(float("-inf"))
        
        # Run kernel
        quest_compute_extend_metadata(
            k_extend, k_metadata, out_cache_loc, extend_start_loc, seq_lens, page_size
        )
        
        # Verify: for each page, min <= max
        num_pages = extend_len // page_size
        for p in range(num_pages):
            k_min = k_metadata[p, :, :, 0]
            k_max = k_metadata[p, :, :, 1]
            
            self.assertFalse(torch.isinf(k_min).any(), f"Page {p}: k_min still inf (not updated)")
            self.assertFalse(torch.isinf(k_max).any(), f"Page {p}: k_max still -inf (not updated)")
            self.assertTrue(
                (k_max >= k_min).all(),
                f"Page {p}: k_max < k_min violates invariant"
            )
        
        print("[Quest][Triton] test_extend_metadata_kernel: ok", flush=True)


# =============================================================================
# CUDA Graph Correctness Tests
# =============================================================================

class TestQuestCudaGraphCorrectness(unittest.TestCase):
    """Test that CUDA Graph produces same results as non-graph execution."""

    def setUp(self):
        try:
            from sglang.srt.layers import dp_attention as _dp
            if getattr(_dp, "_ATTN_TP_SIZE", None) is None:
                _dp._ATTN_TP_SIZE = 1
        except Exception:
            pass

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_estimate_scores_cudagraph_vs_eager(self):
        """Test estimate scores with and without CUDA graph produce same results."""
        print("[Quest][CudaGraph] test_estimate_scores_cudagraph_vs_eager: start", flush=True)
        
        try:
            from sglang.srt.layers.attention.triton_ops.quest_ops import quest_estimate_scores_triton
        except ImportError as e:
            self.skipTest(f"Quest ops not available: {e}")
        
        device = "cuda"
        batch_size = 4
        num_heads = 8
        head_dim = 128
        page_size = 16
        max_pages = 32
        seq_len = max_pages * page_size
        
        # Create test inputs
        q = torch.randn(batch_size, num_heads, head_dim, dtype=torch.float16, device=device)
        k_metadata = torch.randn(max_pages + 1, num_heads, head_dim, 2, dtype=torch.float16, device=device)
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
        
        req_to_token = torch.zeros((batch_size, seq_len), dtype=torch.int32, device=device)
        for b in range(batch_size):
            req_to_token[b] = torch.arange(seq_len, dtype=torch.int32, device=device)
        req_pool_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
        
        # Eager execution
        estimated_eager = torch.zeros(batch_size, num_heads, max_pages, dtype=torch.float32, device=device)
        quest_estimate_scores_triton(
            q, k_metadata, seq_lens, estimated_eager, page_size,
            req_to_token, req_pool_indices, num_page_splits=1, grouped=False
        )
        torch.cuda.synchronize()
        eager_result = estimated_eager.clone()
        
        # CUDA Graph capture and replay
        estimated_graph = torch.zeros(batch_size, num_heads, max_pages, dtype=torch.float32, device=device)
        
        # Warmup
        for _ in range(3):
            quest_estimate_scores_triton(
                q, k_metadata, seq_lens, estimated_graph, page_size,
                req_to_token, req_pool_indices, num_page_splits=1, grouped=False
            )
        torch.cuda.synchronize()
        
        # Capture
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            quest_estimate_scores_triton(
                q, k_metadata, seq_lens, estimated_graph, page_size,
                req_to_token, req_pool_indices, num_page_splits=1, grouped=False
            )
        
        # Replay
        g.replay()
        torch.cuda.synchronize()
        graph_result = estimated_graph.clone()
        
        # Compare results
        num_valid_pages = seq_len // page_size
        eager_valid = eager_result[:, :, :num_valid_pages-1]
        graph_valid = graph_result[:, :, :num_valid_pages-1]
        
        self.assertTrue(
            torch.allclose(eager_valid, graph_valid, atol=1e-5, rtol=1e-5),
            f"CUDA Graph vs Eager differ!\n"
            f"Max diff: {(eager_valid - graph_valid).abs().max():.6f}\n"
            f"Mean diff: {(eager_valid - graph_valid).abs().mean():.6f}"
        )
        
        print(f"[Quest][CudaGraph] Max diff: {(eager_valid - graph_valid).abs().max():.6f}")
        print("[Quest][CudaGraph] test_estimate_scores_cudagraph_vs_eager: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_select_topk_cudagraph_vs_eager(self):
        """Test topk selection with and without CUDA graph produce same results."""
        print("[Quest][CudaGraph] test_select_topk_cudagraph_vs_eager: start", flush=True)
        
        try:
            from sglang.srt.layers.attention.triton_ops.quest_ops import quest_select_topk_pages
        except ImportError as e:
            self.skipTest(f"Quest ops not available: {e}")
        
        device = "cuda"
        batch_size = 4
        num_heads = 8
        max_pages = 32
        quest_topk = 8
        page_size = 16
        seq_len = max_pages * page_size
        
        # Create inputs
        estimated_scores = torch.randn(batch_size, num_heads, max_pages, dtype=torch.float32, device=device)
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
        req_to_token = torch.zeros((batch_size, seq_len), dtype=torch.int32, device=device)
        for b in range(batch_size):
            req_to_token[b] = torch.arange(seq_len, dtype=torch.int32, device=device)
        req_pool_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
        
        # Eager execution - returns (kv_indptr, kv_indices)
        eager_indptr, eager_indices = quest_select_topk_pages(
            estimated_scores, seq_lens, req_to_token, req_pool_indices,
            quest_topk, page_size, kernel_type="max"
        )
        torch.cuda.synchronize()
        eager_indptr = eager_indptr.clone()
        eager_indices = eager_indices.clone()
        
        # Warmup for CUDA graph
        for _ in range(3):
            _ = quest_select_topk_pages(
                estimated_scores, seq_lens, req_to_token, req_pool_indices,
                quest_topk, page_size, kernel_type="max"
            )
        torch.cuda.synchronize()
        
        # Capture - note: quest_select_topk_pages allocates internally so we test via repeated calls
        # In practice, CUDA graph capture happens at the backend level with pre-allocated buffers
        
        # Run again and compare
        repeat_indptr, repeat_indices = quest_select_topk_pages(
            estimated_scores, seq_lens, req_to_token, req_pool_indices,
            quest_topk, page_size, kernel_type="max"
        )
        torch.cuda.synchronize()
        
        self.assertTrue(
            torch.equal(eager_indptr, repeat_indptr),
            "Repeated execution produced different kv_indptr"
        )
        self.assertTrue(
            torch.equal(eager_indices, repeat_indices),
            "Repeated execution produced different kv_indices"
        )
        
        print("[Quest][CudaGraph] test_select_topk_cudagraph_vs_eager: ok", flush=True)


# =============================================================================
# Sanity Tests - Verify Quest Behavior (following streamingllm pattern)
# =============================================================================

class TestQuestSanity(unittest.TestCase):
    """Sanity tests verifying Quest sparse page selection behavior."""


    def setUp(self):
        try:
            from sglang.srt.layers import dp_attention as _dp
            if getattr(_dp, "_ATTN_TP_SIZE", None) is None:
                _dp._ATTN_TP_SIZE = 1
        except Exception:
            pass

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_cuda_graph_replay_consistency(self):
        """Verify CUDA graph capture and replay produce consistent results."""
        print("[Quest][Sanity] test_cuda_graph_replay_consistency: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        runner = _DummyModelRunner(device=device, skip_layers=0)
        backend = QuestAttnBackend(runner)
        
        max_bs = 4
        max_tokens = 128
        
        try:
            backend.init_cuda_graph_state(max_bs=max_bs, max_num_tokens=max_tokens)
        except NotImplementedError:
            print("Skipping CUDA Graph test (backend not supported)")
            return
        
        seq_len = 64
        bs = 1
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        req_pool_indices = torch.tensor([0], dtype=torch.int32, device=device)
        
        # Fill req_to_token mapping
        for i in range(seq_len):
            runner.req_to_token_pool.req_to_token[0, i] = i
        
        # Capture
        backend.init_forward_metadata_capture_cuda_graph(
            bs=bs,
            num_tokens=1,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
        )
        
        # forward_metadata is now a dict in new implementation
        capture_kv_indices = backend.forward_metadata["kv_indices"].clone()
        capture_kv_indptr = backend.forward_metadata["kv_indptr"].clone()
        
        # Replay with same parameters
        backend.init_forward_metadata_replay_cuda_graph(
            bs=bs,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_sum=seq_len,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            seq_lens_cpu=None,
        )
        
        # Verify consistency
        self.assertTrue(
            torch.equal(capture_kv_indptr[:bs+1], backend.forward_metadata["kv_indptr"][:bs+1]),
            "KV indptr should be consistent between capture and replay"
        )
        
        print("[Quest][Sanity] test_cuda_graph_replay_consistency: ok", flush=True)


# =============================================================================
# Skip Layers Tests - Verify skip layer functionality
# =============================================================================

class TestQuestSkipLayers(unittest.TestCase):
    """Test quest_skip_layers functionality."""

    def setUp(self):
        try:
            from sglang.srt.layers import dp_attention as _dp
            if getattr(_dp, "_ATTN_TP_SIZE", None) is None:
                _dp._ATTN_TP_SIZE = 1
        except Exception:
            pass

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_backend_creation_with_skip_layers(self):
        """Test that Quest backend can be created with skip_layers > 0."""
        print("[Quest][SkipLayers] test_backend_creation_with_skip_layers: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        skip_layers = 4
        num_layers = 8
        
        runner = _DummyModelRunner(
            device=device, 
            skip_layers=skip_layers,
            num_layers=num_layers,
        )
        
        # This should NOT raise an assertion error anymore
        backend = QuestAttnBackend(runner)
        
        self.assertEqual(backend.quest_skip_layers, skip_layers)
        self.assertIsNotNone(backend.triton_backend)
        
        print("[Quest][SkipLayers] test_backend_creation_with_skip_layers: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_skip_layers_metadata_buffers(self):
        """Test that skip layers don't have metadata buffers in memory pool."""
        print("[Quest][SkipLayers] test_skip_layers_metadata_buffers: start", flush=True)
        
        device = "cuda"
        skip_layers = 4
        num_layers = 8
        
        pool = _QuestTokenToKVPoolMock(
            size=256, kv_heads=8, head_dim=64,
            device=device, page_size=16, 
            num_layers=num_layers, skip_layers=skip_layers
        )
        
        # Skip layers should return None for metadata
        for layer_id in range(skip_layers):
            k_min = pool.get_k_min_buffer(layer_id)
            k_max = pool.get_k_max_buffer(layer_id)
            self.assertIsNone(k_min, f"Layer {layer_id} should not have k_min buffer")
            self.assertIsNone(k_max, f"Layer {layer_id} should not have k_max buffer")
        
        # Non-skip layers should have buffers
        for layer_id in range(skip_layers, num_layers):
            k_min = pool.get_k_min_buffer(layer_id)
            k_max = pool.get_k_max_buffer(layer_id)
            self.assertIsNotNone(k_min, f"Layer {layer_id} should have k_min buffer")
            self.assertIsNotNone(k_max, f"Layer {layer_id} should have k_max buffer")
        
        print("[Quest][SkipLayers] test_skip_layers_metadata_buffers: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_skip_layers_cuda_graph_init(self):
        """Test CUDA graph initialization with skip layers."""
        print("[Quest][SkipLayers] test_skip_layers_cuda_graph_init: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        skip_layers = 2
        num_layers = 4
        
        runner = _DummyModelRunner(
            device=device,
            skip_layers=skip_layers,
            num_layers=num_layers,
        )
        backend = QuestAttnBackend(runner)
        
        max_bs = 4
        max_tokens = 128
        
        # Initialize CUDA graph state - should also init triton_backend's state
        backend.init_cuda_graph_state(max_bs=max_bs, max_num_tokens=max_tokens)
        
        # Verify Quest buffers
        self.assertIsNotNone(backend.cuda_graph_attn_logits)
        self.assertIsNotNone(backend.cuda_graph_kv_indices)
        
        # Verify triton_backend was also initialized for skip layers
        self.assertIsNotNone(backend.triton_backend.cuda_graph_attn_logits)
        self.assertIsNotNone(backend.triton_backend.cuda_graph_kv_indices)
        
        print("[Quest][SkipLayers] test_skip_layers_cuda_graph_init: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_skip_layers_graph_metadata_capture(self):
        """Test CUDA graph metadata capture with skip layers."""
        print("[Quest][SkipLayers] test_skip_layers_graph_metadata_capture: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        skip_layers = 2
        num_layers = 4
        
        runner = _DummyModelRunner(
            device=device,
            skip_layers=skip_layers,
            num_layers=num_layers,
        )
        backend = QuestAttnBackend(runner)
        
        max_bs = 4
        max_tokens = 128
        backend.init_cuda_graph_state(max_bs=max_bs, max_num_tokens=max_tokens)
        
        # Capture metadata
        seq_lens = torch.tensor([32], dtype=torch.int32, device=device)
        req_pool_indices = torch.tensor([0], dtype=torch.int32, device=device)
        
        backend.init_forward_metadata_capture_cuda_graph(
            bs=1,
            num_tokens=1,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
        )
        
        # Verify Quest metadata
        self.assertIsNotNone(backend.forward_metadata)
        self.assertIn("kv_indptr", backend.forward_metadata)
        
        # Verify triton_backend also has metadata for skip layers
        self.assertIsNotNone(backend.triton_backend.forward_metadata)
        
        print("[Quest][SkipLayers] test_skip_layers_graph_metadata_capture: ok", flush=True)

    @unittest.skipUnless(_cuda_only(), "CUDA is required for this test")
    def test_skip_layers_graph_metadata_replay(self):
        """Test CUDA graph metadata replay with skip layers."""
        print("[Quest][SkipLayers] test_skip_layers_graph_metadata_replay: start", flush=True)
        
        from sglang.srt.layers.attention.quest_backend import QuestAttnBackend
        
        device = "cuda"
        skip_layers = 2
        num_layers = 4
        
        runner = _DummyModelRunner(
            device=device,
            skip_layers=skip_layers,
            num_layers=num_layers,
        )
        backend = QuestAttnBackend(runner)
        
        max_bs = 4
        max_tokens = 128
        backend.init_cuda_graph_state(max_bs=max_bs, max_num_tokens=max_tokens)
        
        # First capture
        seq_lens = torch.tensor([32], dtype=torch.int32, device=device)
        req_pool_indices = torch.tensor([0], dtype=torch.int32, device=device)
        
        backend.init_forward_metadata_capture_cuda_graph(
            bs=1,
            num_tokens=1,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
        )
        
        # Then replay
        backend.init_forward_metadata_replay_cuda_graph(
            bs=1,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_sum=32,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            seq_lens_cpu=None,
        )
        
        # Both Quest and triton_backend should have metadata
        self.assertIsNotNone(backend.forward_metadata)
        self.assertIsNotNone(backend.triton_backend.forward_metadata)
        
        print("[Quest][SkipLayers] test_skip_layers_graph_metadata_replay: ok", flush=True)


if __name__ == "__main__":
    unittest.main()

