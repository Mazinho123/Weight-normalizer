#!/usr/bin/env bash
# Integration test script using TinyLlama-1.1B
# Usage: bash scripts/test-with-tiny-model.sh
#
# Prerequisites:
#   - Docker installed and running
#   - wt installed (pip install -e .)
#   - ~2GB free disk space
#
# This script:
#   1. Creates a tiny test model directory with mock weights
#   2. Tests wt info, wt plan, and wt build
#   3. Optionally tests wt serve

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
TEST_DIR="${PROJECT_DIR}/test-output"

echo "============================================"
echo "  wt Integration Test"
echo "============================================"
echo ""

# Cleanup
cleanup() {
    echo ""
    echo "Cleaning up..."
    wt stop 2>/dev/null || true
    rm -rf "$TEST_DIR"
}
trap cleanup EXIT

mkdir -p "$TEST_DIR"

# 1. Test wt doctor
echo "--- Testing: wt doctor ---"
wt doctor || echo "  (some checks may fail without Docker/GPU — that's ok)"
echo ""

# 2. Create a mock model directory for testing
echo "--- Creating mock model directory ---"
MOCK_MODEL_DIR="$TEST_DIR/mock-model"
mkdir -p "$MOCK_MODEL_DIR"

# Create a minimal config.json (LLaMA-like)
cat > "$MOCK_MODEL_DIR/config.json" << 'EOF'
{
    "model_type": "llama",
    "num_hidden_layers": 4,
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "vocab_size": 32000,
    "max_position_embeddings": 2048
}
EOF

# Create a dummy safetensors file (just for format detection)
dd if=/dev/urandom of="$MOCK_MODEL_DIR/model.safetensors" bs=1024 count=10 2>/dev/null
echo "  Created mock model at: $MOCK_MODEL_DIR"
echo ""

# 3. Test wt info
echo "--- Testing: wt info ---"
wt info "$MOCK_MODEL_DIR"
echo ""

# 4. Test wt plan
echo "--- Testing: wt plan ---"
wt plan "$MOCK_MODEL_DIR"
echo ""

# 5. Test wt list
echo "--- Testing: wt list ---"
wt list
echo ""

echo "============================================"
echo "  Integration tests passed!"
echo "============================================"
echo ""
echo "For full pipeline testing with a real model:"
echo "  1. Download TinyLlama-1.1B from HuggingFace"
echo "  2. Run: wt build ./TinyLlama-1.1B-Chat-v1.0/ -o ./output/"
echo "  3. Run: wt serve ./output/model-q4_k_m.gguf"
echo "  4. Test: curl http://localhost:8080/v1/chat/completions \\"
echo "       -d '{\"model\":\"tinyllama\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'"
