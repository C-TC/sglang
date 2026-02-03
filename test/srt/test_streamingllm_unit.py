import torch
import unittest
import os
from sglang.srt.layers.attention.streamingllm_utils import update_streamingllm_buffer, update_streamingllm_buffer_fast

class TestStreamingLLMUtils(unittest.TestCase):
    def setUp(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bs = 3
        if self.device == "cpu":
            print("Skipping StreamingLLM tests on CPU")
            # In unittest, we can't easily skip in setUp without raising SkipTest, 
            # but checking in tests is better or using decorator. 
            # For simplicity, we'll check in tests.
            pass
            
        # Allocate a dummy pool
        self.pool_size = 3000
        self.req_to_token = torch.arange(self.pool_size * self.bs, dtype=torch.int32, device=self.device).reshape(self.bs, self.pool_size)
        self.req_pool_indices = torch.arange(self.bs, dtype=torch.int32, device=self.device)

    def test_compare_implementations(self):
        if self.device == "cpu":
            return

        bs = 3
        sink_size = 2
        window_size = 3
        
        # seq_lens: [short, exact, long]
        seq_lens = torch.tensor([4, 5, 10], dtype=torch.int32, device=self.device)
        
        # Run slow version
        indptr_slow, indices_slow, lens_slow = update_streamingllm_buffer(
            self.req_to_token,
            sink_size,
            window_size,
            seq_lens,
            self.req_pool_indices,
            bs,
            self.device
        )
        
        # Run fast version
        indptr_fast, indices_fast, lens_fast = update_streamingllm_buffer_fast(
            self.req_to_token,
            sink_size,
            window_size,
            seq_lens,
            self.req_pool_indices,
            bs,
            self.device
        )
        
        # Compare
        self.assertTrue(torch.allclose(lens_slow, lens_fast), "KV lengths mismatch")
        self.assertTrue(torch.allclose(indptr_slow, indptr_fast), "KV indptr mismatch")
        self.assertTrue(torch.allclose(indices_slow, indices_fast), "KV indices mismatch")
        
        # Correctness checks
        expected_lens = torch.tensor([4, 5, 5], dtype=torch.int32, device=self.device)
        self.assertTrue(torch.allclose(lens_fast, expected_lens), f"Expected lens {expected_lens}, got {lens_fast}")

        expected_indptr = torch.tensor([0, 4, 9, 14], dtype=torch.int32, device=self.device)
        self.assertTrue(torch.allclose(indptr_fast, expected_indptr), f"Expected indptr {expected_indptr}, got {indptr_fast}")
        
        idx0 = torch.arange(4, device=self.device)
        idx1 = torch.arange(5, device=self.device) + self.pool_size
        idx2 = torch.tensor([0, 1, 7, 8, 9], device=self.device) + 2 * self.pool_size
        
        expected_indices = torch.cat([idx0, idx1, idx2])
        self.assertTrue(torch.allclose(indices_fast, expected_indices), f"Expected indices {expected_indices}, got {indices_fast}")

    def test_benchmark_performance(self):
        if self.device == "cpu":
            return

        bs = 32
        sink_size = 4
        window_size = 2048
        seq_lens = torch.randint(100, 4000, (bs,), dtype=torch.int32, device=self.device)
        
        # Re-allocate for benchmark to be safe
        pool_size = 5000
        req_to_token = torch.arange(pool_size * bs, dtype=torch.int32, device=self.device).reshape(bs, pool_size)
        req_pool_indices = torch.arange(bs, dtype=torch.int32, device=self.device)
        
        # Warmup
        for _ in range(3):
            update_streamingllm_buffer_fast(
                req_to_token, sink_size, window_size, seq_lens, req_pool_indices, bs, self.device
            )
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(100):
            update_streamingllm_buffer_fast(
                req_to_token, sink_size, window_size, seq_lens, req_pool_indices, bs, self.device
            )
        end_event.record()
        torch.cuda.synchronize()
        
        avg_time_ms = start_event.elapsed_time(end_event) / 100
        print(f"\nAverage execution time (batch={bs}): {avg_time_ms:.3f} ms")
        self.assertLess(avg_time_ms, 1.0, "Kernel execution is too slow (> 1ms)")

    def test_preallocated_buffers(self):
        if self.device == "cpu":
            return
            
        bs = 3
        sink_size = 2
        window_size = 3
        seq_lens = torch.tensor([4, 5, 10], dtype=torch.int32, device=self.device)
        
        # Pre-allocate buffers
        # Max possible size calculation (just use rough upper bound for simplicity or exact)
        # 4+5+5 = 14 elements
        indptr_out = torch.zeros((bs + 1,), dtype=torch.int32, device=self.device) - 1
        indices_out = torch.zeros((20,), dtype=torch.int64, device=self.device) - 1
        
        indptr, indices, lens = update_streamingllm_buffer_fast(
            self.req_to_token,
            sink_size,
            window_size,
            seq_lens,
            self.req_pool_indices,
            bs,
            self.device,
            kv_indptr_out=indptr_out,
            kv_indices_out=indices_out
        )
        
        # Check that output is indeed using the passed buffers
        self.assertEqual(indptr.data_ptr(), indptr_out.data_ptr())
        self.assertEqual(indices.data_ptr(), indices_out.data_ptr())
        
        # Check correctness
        expected_indptr = torch.tensor([0, 4, 9, 14], dtype=torch.int32, device=self.device)
        self.assertTrue(torch.allclose(indptr, expected_indptr))
        
        # Check that it didn't overwrite out of bounds (indices_out was size 20, we used 14)
        self.assertEqual(indices_out[14].item(), -1)
    
    def test_cuda_graph_replay_simulation(self):
        """Simulate how Triton backend might reuse buffers in replay."""
        if self.device == "cpu":
            return
            
        bs = 2
        sink_size = 2
        window_size = 4
        # Two different steps in replay
        # Step 1: lengths [10, 10]
        seq_lens_1 = torch.tensor([10, 10], dtype=torch.int32, device=self.device)
        req_pool_indices_1 = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        
        # Pre-allocate buffers big enough
        indptr_out = torch.zeros((bs + 1,), dtype=torch.int32, device=self.device)
        indices_out = torch.zeros((30,), dtype=torch.int64, device=self.device)
        
        update_streamingllm_buffer_fast(
            self.req_to_token,
            sink_size,
            window_size,
            seq_lens_1,
            req_pool_indices_1,
            bs,
            self.device,
            kv_indptr_out=indptr_out,
            kv_indices_out=indices_out
        )
        
        # Verify step 1
        expected_len_1 = min(10, sink_size + window_size) # 6
        assert indptr_out[2].item() == 12 
        
        # Step 2: lengths [11, 11] (indices change)
        seq_lens_2 = torch.tensor([11, 11], dtype=torch.int32, device=self.device)
        
        update_streamingllm_buffer_fast(
            self.req_to_token,
            sink_size,
            window_size,
            seq_lens_2,
            req_pool_indices_1,
            bs,
            self.device,
            kv_indptr_out=indptr_out,
            kv_indices_out=indices_out
        )
        
        # Verify step 2
        assert indptr_out[2].item() == 12 # Length shouldn't change if window+sink is maxed
        
        # Check an index to verify update happened
        # Last token of first seq at step 2 (len 11) is index 10 (0-based)
        # It should be in the window. 
        # req_to_token[0, 10]
        token_id_10 = self.req_to_token[0, 10].item()
        
        # The window is last 4 tokens: 7, 8, 9, 10
        # Indices in buffer: sink(0,1) + window(7,8,9,10)
        # So at offset 5 should be token_id_10
        # Offset 0,1 -> sink
        # Offset 2,3,4,5 -> window
        self.assertEqual(indices_out[5].item(), token_id_10)

if __name__ == "__main__":
    unittest.main()
