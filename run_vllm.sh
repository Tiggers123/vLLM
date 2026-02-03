#!/bin/bash

# ตรวจสอบว่ามี vllm หรือยัง ถ้าไม่มีให้ install
# pip install vllm

# คำสั่งรัน Qwen2.5-VL-72B-Instruct
# ปรับ --tensor-parallel-size ตามจำนวน GPU ที่มี (เช่น 4 หรือ 8)
# --gpu-memory-utilization 0.95 เพื่อใช้ VRAM ให้คุ้มค่า
# --max-model-len 32768 รองรับ context ยาวๆ

# Run on GPU 0 (GPU 1 is full)
export CUDA_VISIBLE_DEVICES=0

/home/tigers12/miniconda3/envs/rag_env/bin/python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-32B-Instruct-AWQ \
    --quantization awq \
    --dtype half \
    --trust-remote-code \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.7 \
    --max-model-len 8192 \
    --host 0.0.0.0 \
    --port 8001
