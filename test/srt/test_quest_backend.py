"""
Usage:
python3 -m unittest test.srt.test_quest_backend.TestQuestAttnBackend.test_mmlu
"""

import unittest
from types import SimpleNamespace

from sglang.srt.utils import kill_process_tree
from sglang.test.run_eval import run_eval
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

# Use Qwen3-4B-Instruct-2507 as it's locally available
QUEST_TEST_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


class TestQuestAttnBackend(CustomTestCase):
    """Test Quest attention backend with triton + enable_quest."""
    
    def test_mmlu_baseline(self):
        """Test baseline Triton backend with MMLU evaluation (no Quest)."""
        model = QUEST_TEST_MODEL
        base_url = DEFAULT_URL_FOR_TEST
        process = popen_launch_server(
            model,
            base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "triton",
                "--page-size",
                16,
                "--mem-fraction-static",
                0.5,
                "--random-seed",
                "1107",
            ],
        )

        try:
            args = SimpleNamespace(
                base_url=base_url,
                model=model,
                eval_name="mmlu",
                num_examples=128,
                num_threads=32,
                temperature=0,
            )

            metrics = run_eval(args)
            # Keep threshold conservative to avoid flakiness across environments
            self.assertGreaterEqual(metrics["score"], 0.75)
        finally:
            kill_process_tree(process.pid)


class TestQuestGqaAttnBackend(CustomTestCase):
    """Test Quest with GQA models and different kernel configurations."""
    
    def test_mmlu_gqa_triton_estimate(self):
        """Test Quest with triton estimate kernel."""
        model = QUEST_TEST_MODEL  # Llama 3.1 8B is a GQA model
        base_url = DEFAULT_URL_FOR_TEST
        process = popen_launch_server(
            model,
            base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "triton",
                "--page-size",
                16,
                "--enable-quest",
                "--quest-topk",
                16,
                "--mem-fraction-static",
                0.5,
                "--random-seed",
                "1107",
                "--context-length",
                4096,
                "--quest-estimate-kernel",
                "triton",
                "--quest-topk-kernel",
                "sort",
                "--quest-skip-layer",
                0,
            ],
        )

        try:
            args = SimpleNamespace(
                base_url=base_url,
                model=model,
                eval_name="mmlu",
                num_examples=128,
                num_threads=32,
                temperature=0,
            )

            metrics = run_eval(args)
            # Keep threshold conservative to avoid flakiness across environments
            self.assertGreaterEqual(metrics["score"], 0.60)
        finally:
            kill_process_tree(process.pid)

    def test_mmlu_gqa_torch_estimate(self):
        """Test Quest with torch estimate kernel."""
        model = QUEST_TEST_MODEL
        base_url = DEFAULT_URL_FOR_TEST
        process = popen_launch_server(
            model,
            base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "triton",
                "--page-size",
                16,
                "--enable-quest",
                "--quest-topk",
                16,
                "--mem-fraction-static",
                0.5,
                "--random-seed",
                "1107",
                "--context-length",
                4096,
                "--quest-estimate-kernel",
                "torch",
                "--quest-topk-kernel",
                "sort",
                "--quest-skip-layer",
                0,
            ],
        )

        try:
            args = SimpleNamespace(
                base_url=base_url,
                model=model,
                eval_name="mmlu",
                num_examples=128,
                num_threads=32,
                temperature=0,
            )

            metrics = run_eval(args)
            # Keep threshold conservative to avoid flakiness across environments
            self.assertGreaterEqual(metrics["score"], 0.60)
        finally:
            kill_process_tree(process.pid)


if __name__ == "__main__":
    unittest.main()