import asyncio
import aiohttp
import time
import argparse

# 默认配置
# 默认配置
DEFAULT_MODEL = "/data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
API_URL = "http://localhost:8002/v1/chat/completions"

async def send_request(session, i, model_name):
    start_time = time.time()
    # 简单的文本请求用于测试并发
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": f"你好，请求 {i}。请用中文回答：1+1等于几？"}],
        "max_tokens": 50
    }

    try:
        async with session.post(API_URL, json=payload) as response:
            if response.status == 200:
                result = await response.json()
                content = result['choices'][0]['message']['content']
                latency = time.time() - start_time
                print(f"Request {i}: Status {response.status}, Latency {latency:.2f}s, Response: {content.strip()}")
                return latency, response.status
            else:
                text = await response.text()
                print(f"Request {i}: Failed with {response.status}, {text}")
                return 0, response.status
    except Exception as e:
        print(f"Request {i}: Error {e}")
        return 0, str(e)

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10, help="Number of concurrent requests")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Model name")
    args = parser.parse_args()

    print(f"Starting {args.count} concurrent requests to {args.model}...")
    start_total = time.time()
    
    async with aiohttp.ClientSession() as session:
        tasks = [send_request(session, i, args.model) for i in range(args.count)]
        results = await asyncio.gather(*tasks)
        
    total_time = time.time() - start_total
    print(f"\nTotal time: {total_time:.2f}s")
    print(f"Average QPS: {args.count / total_time:.2f}")

if __name__ == "__main__":
    asyncio.run(main())
