# Qwen3-VL-32B SGLang 部署项目

本项目提供了在 NVIDIA GB10 GPU 上使用 SGLang 部署 `Qwen/Qwen3-VL-32B-Instruct` 模型的完整解决方案。由于 GB10 GPU 的计算能力 (12.1) 超出了部分 CUDA 内核的支持范围，本项目通过打补丁的方式强制使用 PyTorch 原生实现。

## 📋 目录

- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [技术细节](#技术细节)
- [性能与限制](#性能与限制)
- [故障排查](#故障排查)

## 🔧 环境要求

- **操作系统**: Linux (ARM64)
- **GPU**: NVIDIA GB10 或其他 Compute Capability 12.1+ 的 GPU
- **CUDA**: 12.x 或 13.x
- **Docker**: 已安装 Docker 和 NVIDIA Container Toolkit
- **内存**: 至少 120GB RAM
- **显存**: 至少 80GB VRAM (用于 32B 模型的 BF16 推理)

## 🚀 快速开始

### 方法 1: 使用 Docker Compose (推荐)

```bash
# 1. 克隆或进入项目目录
cd /path/to/vector-chromosphere

# 2. 启动服务
docker-compose up -d

# 3. 查看日志
docker-compose logs -f

# 4. 停止服务
docker-compose down
```

### 方法 2: 使用启动脚本

```bash
# 1. 运行启动脚本
./start_sglang.sh

# 2. 查看日志
docker logs -f sglang-server

# 3. 停止服务
docker stop sglang-server
docker rm sglang-server
```

### 测试 API

```bash
# 健康检查
curl http://localhost:8002/health

# 发送聊天请求
curl http://localhost:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    "messages": [{"role": "user", "content": "你好，请介绍一下你自己。"}],
    "temperature": 0.7,
    "max_tokens": 100
  }'
```

### 并发测试

```bash
# 创建虚拟环境并安装依赖
python3 -m venv venv
source venv/bin/activate
pip install aiohttp

# 运行并发测试 (20 个并发请求)
python3 test_concurrency.py --count 20
```

## 📁 项目结构

```
.
├── docker-compose.yml          # Docker Compose 配置文件
├── start_sglang.sh            # 启动脚本
├── elementwise.py             # 补丁: RMSNorm, FusedAddRMSNorm, Activations
├── rotary_embedding.py        # 补丁: M-RoPE (Multimodal Rotary Position Embedding)
├── sampler.py                 # 补丁: Top-K/Top-P Sampling
├── test_concurrency.py        # 并发测试脚本
├── venv/                      # Python 虚拟环境 (用于测试)
└── README.md                  # 本文档
```

## 🔍 技术细节

### 核心问题

NVIDIA GB10 GPU 的 Compute Capability 为 12.1，超出了以下组件的支持范围：
- **Triton**: 不支持 `sm_121a` 目标
- **FlashInfer**: 预编译的 CUDA 内核不包含 GB10 的架构
- **sgl_kernel**: 自定义 CUDA 内核缺少 GB10 的编译版本

### 解决方案

通过以下三个补丁文件，将所有不兼容的 CUDA 内核替换为 PyTorch 原生实现：

#### 1. `elementwise.py`
- **RMSNorm**: `torch.ops.sgl_kernel.rmsnorm` → PyTorch 原生计算
- **FusedAddRMSNorm**: `torch.ops.sgl_kernel.fused_add_rmsnorm` → PyTorch 原生实现
- **Activations**: `silu_and_mul`, `gelu_and_mul` → `torch.nn.functional`

#### 2. `rotary_embedding.py`
- **M-RoPE**: 绕过 `_forward_triton`，强制使用 `_forward_native`

#### 3. `sampler.py`
- **Sampling**: 强制使用 `top_k_top_p_min_p_sampling_from_probs_torch`

### 环境变量

```bash
TORCH_COMPILE_DISABLE=1        # 禁用 PyTorch 编译
TORCH_INDUCTOR_ENABLED=0       # 禁用 Inductor 后端
SGLANG_DISABLE_FLASHINFER=1    # 禁用 FlashInfer
```

### 启动参数

```bash
--attention-backend torch_native    # 使用 PyTorch 原生 Attention
--mm-attention-backend sdpa         # 使用 SDPA 作为多模态 Attention 后端
```

## ⚡ 性能与限制

### 验证结果

- ✅ **API 功能**: 正常
- ✅ **并发处理**: 20 个并发请求，100% 成功率
- ⚠️ **吞吐量**: ~4.91 tokens/s (批处理解码)
- ⚠️ **延迟**: 较高 (~190s/批次)

### 已知限制

1. **生成质量**: 输出可能包含混合语言或不连贯文本
   - **原因**: PyTorch 原生实现与优化 CUDA 内核存在数值差异
   - **建议**: 生产环境使用前需进一步调试数学正确性

2. **性能**: 由于使用未优化的原生内核，推理速度较慢
   - **建议**: 考虑使用支持的 GPU (如 A100, H100) 以获得最佳性能

3. **CUDA Graph**: 未启用 (日志显示 `cuda graph: False`)
   - **原因**: PyTorch 原生实现不支持 CUDA Graph 优化

## 🛠️ 故障排查

### 容器无法启动

```bash
# 检查 GPU 是否可见
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi

# 检查 NVIDIA Container Toolkit
sudo systemctl status nvidia-container-toolkit
```

### 模型加载失败

```bash
# 确认模型路径
ls -la /data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/

# 检查容器日志
docker logs sglang-server 2>&1 | grep -i error
```

### 内存不足 (OOM)

- 减少 `--max-running-requests` 参数
- 使用量化模型 (如 AWQ, GPTQ)
- 增加系统 swap 空间

### 生成质量问题

- 调整采样参数: `temperature`, `top_k`, `top_p`
- 检查补丁文件的数学实现是否正确
- 考虑使用官方支持的 GPU

## 📝 更新日志

- **2025-11-26**: 初始版本，支持 GB10 GPU 部署

## 📄 许可证

本项目基于 SGLang 官方镜像 (`lmsysorg/sglang:latest`)，遵循其原有许可证。

## 🙏 致谢

- [SGLang](https://github.com/sgl-project/sglang)
- [Qwen Team](https://github.com/QwenLM/Qwen)
- NVIDIA CUDA Toolkit
