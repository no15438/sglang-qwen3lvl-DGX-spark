#!/bin/bash
# 启动 SGLang 服务

MODEL_PATH="/data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"

# 检查模型路径
if [ ! -d "$MODEL_PATH" ]; then
    echo "错误：模型路径不存在: $MODEL_PATH"
    exit 1
fi

echo "启动 SGLang Docker 容器..."
echo "模型路径: $MODEL_PATH"

# 停止并删除旧容器（如果存在）
docker rm -f sglang-server 2>/dev/null || true

# 启动容器
docker run -d \
    --runtime=nvidia \
    --name sglang-server \
    --user root \
    --gpus all \
    --privileged \
    --env NVIDIA_VISIBLE_DEVICES=all \
    --env SGLANG_ATTENTION_BACKEND=flashinfer \
    --env TORCH_COMPILE_DISABLE=1 \
    --env TORCH_INDUCTOR_ENABLED=0 \
    --env SGLANG_DISABLE_FLASHINFER=1 \
    --ipc=host \
    -v "/data/hf:/data/hf" \
    -v "/home/no15438/.gemini/antigravity/playground/vector-chromosphere/elementwise.py:/usr/local/lib/python3.12/dist-packages/sgl_kernel/elementwise.py" \
    -v "/home/no15438/.gemini/antigravity/playground/vector-chromosphere/rotary_embedding.py:/sgl-workspace/sglang/python/sglang/srt/layers/rotary_embedding.py" \
    -v "/home/no15438/.gemini/antigravity/playground/vector-chromosphere/sampler.py:/sgl-workspace/sglang/python/sglang/srt/layers/sampler.py" \
    -p 8002:8000 \
    lmsysorg/sglang:latest \
    python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 8000 \
    --mem-fraction-static 0.8 \
    --attention-backend torch_native \
    --mm-attention-backend sdpa \
    --trust-remote-code

echo "容器已启动。运行 'docker logs -f sglang-server' 查看日志。"
