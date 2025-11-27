# SGLang Deployment for Qwen3-VL-32B on NVIDIA GB10

Production deployment of Qwen/Qwen3-VL-32B-Instruct using SGLang on NVIDIA GB10 GPU (Compute Capability 12.1). This implementation addresses hardware compatibility issues through kernel-level patches that replace unsupported CUDA operations with PyTorch native implementations.

## System Requirements

### Hardware
- GPU: NVIDIA GB10 (Compute Capability 12.1) or compatible
- VRAM: 80GB minimum for BF16 inference
- System RAM: 120GB minimum
- Architecture: ARM64 or x86_64

### Software
- Operating System: Linux
- CUDA: 12.x or 13.x
- Docker Engine with NVIDIA Container Toolkit
- Python 3.12+ (for testing utilities)

## Architecture Overview

### Problem Statement

The NVIDIA GB10 GPU (sm_121a) exceeds the supported compute capability range for several critical components:

1. **Triton Compiler**: Does not support sm_121a target architecture
2. **FlashInfer**: Pre-compiled CUDA kernels lack GB10 binaries
3. **sgl_kernel**: Custom CUDA kernels missing GB10 compilation targets

### Solution Design

Three kernel patch files replace incompatible CUDA operations with functionally equivalent PyTorch native implementations:

**elementwise.py** (12.7 KB)
- RMSNorm: Replaces `torch.ops.sgl_kernel.rmsnorm` with native variance computation
- FusedAddRMSNorm: Implements residual addition and normalization in PyTorch
- Activation Functions: `silu_and_mul`, `gelu_and_mul` using `torch.nn.functional`

**rotary_embedding.py** (106 KB)
- M-RoPE (Multimodal Rotary Position Embedding): Bypasses Triton implementation
- Forces `_forward_native` execution path for all position encoding operations

**sampler.py** (24.6 KB)
- Top-K/Top-P Sampling: Uses `top_k_top_p_min_p_sampling_from_probs_torch`
- Eliminates dependency on custom CUDA sampling kernels

### Runtime Configuration

**Environment Variables**
```bash
TORCH_COMPILE_DISABLE=1          # Disable PyTorch 2.x compilation
TORCH_INDUCTOR_ENABLED=0         # Disable Inductor backend
SGLANG_DISABLE_FLASHINFER=1      # Force native attention implementation
```

**Launch Parameters**
```bash
--attention-backend torch_native  # PyTorch SDPA for text attention
--mm-attention-backend sdpa       # SDPA for multimodal attention
```

## Quick Start

### Option 1: Docker Compose (Recommended)

```bash
# Start service
docker-compose up -d

# Monitor logs
docker-compose logs -f

# Stop service
docker-compose down
```

### Option 2: Shell Script

```bash
# Launch server
./start_sglang.sh

# View logs
docker logs -f sglang-server

# Terminate
docker stop sglang-server && docker rm sglang-server
```

## API Usage

### Health Check
```bash
curl http://localhost:8002/health
```

### Model Information
```bash
curl http://localhost:8002/v1/models
```

### Text-Only Chat (Limited Functionality)
```bash
curl -X POST http://localhost:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    "messages": [
      {"role": "user", "content": "Explain quantum computing in simple terms."}
    ],
    "temperature": 0.7,
    "max_tokens": 200
  }'
```

**Note**: Qwen3-VL is a vision-language model optimized for multimodal inputs. Text-only queries may produce suboptimal results.

### Vision-Language Chat (Primary Use Case)

**Image URL Input**
```bash
curl -X POST http://localhost:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
          {"type": "text", "text": "What objects are in this image?"}
        ]
      }
    ],
    "temperature": 0.7,
    "max_tokens": 300
  }'
```

**Base64 Encoded Image**
```bash
# Encode image to base64
IMAGE_BASE64=$(base64 -w 0 /path/to/image.jpg)

curl -X POST http://localhost:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"/data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb\",
    \"messages\": [
      {
        \"role\": \"user\",
        \"content\": [
          {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/jpeg;base64,$IMAGE_BASE64\"}},
          {\"type\": \"text\", \"text\": \"Describe this image in detail.\"}
        ]
      }
    ],
    \"temperature\": 0.7,
    \"max_tokens\": 500
  }"
```

**Multi-Image Analysis**
```bash
curl -X POST http://localhost:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "https://example.com/image1.jpg"}},
          {"type": "image_url", "image_url": {"url": "https://example.com/image2.jpg"}},
          {"type": "text", "text": "Compare these two images and describe their differences."}
        ]
      }
    ],
    "temperature": 0.7,
    "max_tokens": 400
  }'
```

## Performance Benchmarks

### Measured Metrics (20 Concurrent Requests)

| Metric | Value | Notes |
|--------|-------|-------|
| Success Rate | 100% | All requests completed |
| Throughput | 2.8 tokens/s | Decode phase average |
| Latency | 14-15s per batch | 40 tokens per batch |
| CUDA Graph | Disabled | Incompatible with native kernels |
| Token Usage | 0.8-1.0 | Memory efficiency ratio |

### Known Limitations

**Model Design**
- **Primary Function**: Vision-language multimodal inference (image + text)
- **Text-Only Performance**: Degraded output quality when used without images
- **Expected Behavior**: The model is trained primarily for visual understanding tasks
- **Recommendation**: Always provide image inputs for optimal results

**Output Quality (Text-Only Mode)**
- Observed: Mixed language artifacts, inconsistent generation, character-level noise
- Root Cause: Combination of (1) model not optimized for text-only use and (2) numerical precision differences in PyTorch native kernels
- Impact: Text-only queries produce unreliable results
- Recommendation: Use multimodal inputs (image + text) as intended by model design

**Output Quality (Multimodal Mode)**
- Status: Requires validation with image inputs
- Potential Issues: Numerical precision differences may affect vision encoder or cross-attention layers
- Recommendation: Test with representative image-text pairs before production deployment

**Performance**
- Throughput is 5-10x slower than optimized CUDA implementations
- CUDA Graph optimization unavailable with native PyTorch operations
- Prefill latency increases linearly with sequence length

**Compatibility**
- Only tested on NVIDIA GB10 (Compute Capability 12.1)
- May work on other unsupported architectures but requires validation
- Not compatible with quantized models (AWQ/GPTQ) without additional patches

## Testing

### Concurrency Test

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate
pip install aiohttp

# Run 20 concurrent requests
python3 test_concurrency.py --count 20

# Custom model path
python3 test_concurrency.py --count 10 --model /path/to/model
```

### Multimodal (Vision-Language) Test

```bash
# Activate virtual environment
source venv/bin/activate

# Test with image URL
python3 test_multimodal.py --image-url https://example.com/sample.jpg

# Test with local image file
python3 test_multimodal.py --image-file /path/to/image.jpg

# Custom question
python3 test_multimodal.py \
  --image-file photo.jpg \
  --question "What objects are visible in this image?"

# Compare multimodal vs text-only performance
python3 test_multimodal.py --image-file image.jpg --text-only
```

## Project Structure

```
.
├── docker-compose.yml          # Container orchestration configuration
├── start_sglang.sh            # Standalone launch script
├── elementwise.py             # RMSNorm and activation patches
├── rotary_embedding.py        # M-RoPE position encoding patch
├── sampler.py                 # Sampling kernel patch
├── test_concurrency.py        # API load testing utility
├── test_multimodal.py         # Vision-language capability testing
└── README.md                  # This document
```

## Troubleshooting

### GPU Not Detected

```bash
# Verify NVIDIA runtime
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi

# Check container toolkit
sudo systemctl status nvidia-container-toolkit
```

### Model Loading Failure

```bash
# Verify model path
ls -la /data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/

# Check for errors
docker logs sglang-server 2>&1 | grep -i error
```

### Out of Memory (OOM)

**Immediate Actions**
- Reduce `--max-running-requests` in docker-compose.yml
- Decrease batch size in concurrent tests
- Monitor GPU memory: `nvidia-smi dmon -s mu`

**Long-term Solutions**
- Use model quantization (requires additional patches)
- Upgrade to GPU with larger VRAM
- Implement request queuing and rate limiting

### Poor Output Quality

**Diagnostic Steps**
1. Test with temperature=0.0 for deterministic output
2. Compare results with official Qwen inference
3. Verify patch file integrity against repository

**Potential Fixes**
- Adjust sampling parameters (top_k, top_p, temperature)
- Review numerical precision in patch implementations
- Consider using officially supported GPU hardware

## Technical References

### Model Configuration
- Model: Qwen/Qwen3-VL-32B-Instruct
- Model Type: Vision-Language Transformer (Multimodal)
- Precision: BF16
- Context Length: 262,144 tokens (max_model_len)
- Architecture: Vision-Language Transformer with cross-attention
- Supported Modalities:
  - Image inputs (JPEG, PNG, WebP, GIF)
  - Text inputs
  - Multi-image analysis
  - Image + text combined reasoning
- Primary Use Cases:
  - Visual question answering
  - Image captioning and description
  - Multi-image comparison
  - Visual reasoning and analysis

### Container Details
- Base Image: lmsysorg/sglang:latest
- Python Version: 3.12
- CUDA Version: 13.0 (container runtime)

### Volume Mounts
- `/data/hf` → Model weights (read-only)
- `./elementwise.py` → `/usr/local/lib/python3.12/dist-packages/sgl_kernel/elementwise.py`
- `./rotary_embedding.py` → `/sgl-workspace/sglang/python/sglang/srt/layers/rotary_embedding.py`
- `./sampler.py` → `/sgl-workspace/sglang/python/sglang/srt/layers/sampler.py`

## License

This project uses the SGLang framework (lmsysorg/sglang) and Qwen model weights. Refer to their respective licenses:
- SGLang: Apache 2.0
- Qwen: Tongyi Qianwen License

## Acknowledgments

- SGLang Project: https://github.com/sgl-project/sglang
- Qwen Team: https://github.com/QwenLM/Qwen
- FlashInfer: https://github.com/flashinfer-ai/flashinfer
