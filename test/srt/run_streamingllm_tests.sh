#!/bin/bash
set -e
echo "Running Streaming LLM Unit Tests..."
python3 -m unittest test.srt.test_streamingllm_unit
echo "Running Streaming LLM Integration Tests..."
python3 -m unittest test.srt.test_streamingllm
