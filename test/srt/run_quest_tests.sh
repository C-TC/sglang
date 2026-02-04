#!/bin/bash
set -e

echo "========================================="
echo "Running Quest Attention Unit Tests..."
echo "========================================="
python3 -m unittest test.srt.test_quest_attention.TestQuestPageStatistics test.srt.test_quest_attention.TestQuestImportanceScore -v

echo "========================================="
echo "Running Quest Attention Integration Tests..."
echo "========================================="
python3 -m unittest test.srt.test_quest_attention.TestQuestIntegration test.srt.test_quest_attention.TestQuestCudaGraph -v

echo "========================================="
echo "Running Quest Triton Ops Tests..."
echo "========================================="
python3 -m unittest test.srt.test_quest_ops -v

echo "========================================="
echo "Running Quest Triton vs Torch Comparison Tests..."
echo "========================================="
python3 -m unittest test.srt.test_quest_attention.TestQuestTritonVsTorchComparison -v

echo "========================================="
echo "Running Quest CUDA Graph Correctness Tests..."
echo "========================================="
python3 -m unittest test.srt.test_quest_attention.TestQuestCudaGraphCorrectness -v

echo "========================================="
echo "Running Quest Sanity Tests..."
echo "========================================="
python3 -m unittest test.srt.test_quest_attention.TestQuestSanity -v

echo "========================================="
echo "Running Quest Skip Layers Tests..."
echo "========================================="
python3 -m unittest test.srt.test_quest_attention.TestQuestSkipLayers -v


# echo "========================================="
# echo "Running Quest E2E Backend Tests..."
# echo "(Requires model: meta-llama/Llama-3.1-8B-Instruct)"
# echo "========================================="
# python3 -m unittest test.srt.test_quest_backend -v

echo "========================================="
echo "All Quest tests passed!"
echo "========================================="
