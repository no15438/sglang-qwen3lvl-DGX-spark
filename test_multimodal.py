#!/usr/bin/env python3
"""
Multimodal testing script for Qwen3-VL model.
Tests vision-language capabilities with image inputs.
"""

import asyncio
import aiohttp
import argparse
import base64
import json
from pathlib import Path

DEFAULT_MODEL = "/data/hf/models--Qwen--Qwen3-VL-32B-Instruct/snapshots/0cfaf48183f594c314753d30a4c4974bc75f3ccb"
API_URL = "http://localhost:8002/v1/chat/completions"


def encode_image_to_base64(image_path: str) -> str:
    """Encode local image file to base64 data URL."""
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")
    
    # Detect image format from extension
    ext = Path(image_path).suffix.lower()
    mime_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(ext, "image/jpeg")
    
    return f"data:{mime_type};base64,{image_data}"


async def test_image_url(session: aiohttp.ClientSession, model: str, image_url: str, question: str):
    """Test with image URL."""
    print(f"\n{'='*60}")
    print(f"Test: Image URL")
    print(f"URL: {image_url[:80]}...")
    print(f"Question: {question}")
    print(f"{'='*60}")
    
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": question}
                ]
            }
        ],
        "temperature": 0.7,
        "max_tokens": 300
    }
    
    try:
        async with session.post(API_URL, json=payload) as response:
            if response.status == 200:
                result = await response.json()
                content = result['choices'][0]['message']['content']
                usage = result.get('usage', {})
                
                print(f"\nResponse:")
                print(f"{content}")
                print(f"\nTokens - Prompt: {usage.get('prompt_tokens', 'N/A')}, "
                      f"Completion: {usage.get('completion_tokens', 'N/A')}, "
                      f"Total: {usage.get('total_tokens', 'N/A')}")
                return True
            else:
                error_text = await response.text()
                print(f"\nError {response.status}: {error_text}")
                return False
    except Exception as e:
        print(f"\nException: {e}")
        return False


async def test_local_image(session: aiohttp.ClientSession, model: str, image_path: str, question: str):
    """Test with local image file (base64 encoded)."""
    print(f"\n{'='*60}")
    print(f"Test: Local Image (Base64)")
    print(f"Path: {image_path}")
    print(f"Question: {question}")
    print(f"{'='*60}")
    
    try:
        image_data_url = encode_image_to_base64(image_path)
        print(f"Encoded image size: {len(image_data_url)} bytes")
    except Exception as e:
        print(f"\nFailed to encode image: {e}")
        return False
    
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": question}
                ]
            }
        ],
        "temperature": 0.7,
        "max_tokens": 300
    }
    
    try:
        async with session.post(API_URL, json=payload) as response:
            if response.status == 200:
                result = await response.json()
                content = result['choices'][0]['message']['content']
                usage = result.get('usage', {})
                
                print(f"\nResponse:")
                print(f"{content}")
                print(f"\nTokens - Prompt: {usage.get('prompt_tokens', 'N/A')}, "
                      f"Completion: {usage.get('completion_tokens', 'N/A')}, "
                      f"Total: {usage.get('total_tokens', 'N/A')}")
                return True
            else:
                error_text = await response.text()
                print(f"\nError {response.status}: {error_text}")
                return False
    except Exception as e:
        print(f"\nException: {e}")
        return False


async def test_text_only(session: aiohttp.ClientSession, model: str, question: str):
    """Test text-only mode (for comparison - expected to be poor quality)."""
    print(f"\n{'='*60}")
    print(f"Test: Text-Only (Baseline - Expected Poor Quality)")
    print(f"Question: {question}")
    print(f"{'='*60}")
    
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": question}
        ],
        "temperature": 0.7,
        "max_tokens": 100
    }
    
    try:
        async with session.post(API_URL, json=payload) as response:
            if response.status == 200:
                result = await response.json()
                content = result['choices'][0]['message']['content']
                usage = result.get('usage', {})
                
                print(f"\nResponse:")
                print(f"{content}")
                print(f"\nTokens - Prompt: {usage.get('prompt_tokens', 'N/A')}, "
                      f"Completion: {usage.get('completion_tokens', 'N/A')}, "
                      f"Total: {usage.get('total_tokens', 'N/A')}")
                print(f"\nNote: Text-only output quality is expected to be poor for this vision-language model.")
                return True
            else:
                error_text = await response.text()
                print(f"\nError {response.status}: {error_text}")
                return False
    except Exception as e:
        print(f"\nException: {e}")
        return False


async def main():
    parser = argparse.ArgumentParser(description="Test Qwen3-VL multimodal capabilities")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Model path")
    parser.add_argument("--image-url", type=str, help="URL of image to test")
    parser.add_argument("--image-file", type=str, help="Local image file path")
    parser.add_argument("--question", type=str, default="Describe this image in detail.", help="Question about the image")
    parser.add_argument("--text-only", action="store_true", help="Run text-only test for comparison")
    args = parser.parse_args()
    
    print(f"Qwen3-VL Multimodal Testing")
    print(f"API Endpoint: {API_URL}")
    print(f"Model: {args.model}")
    
    async with aiohttp.ClientSession() as session:
        results = []
        
        # Test with image URL if provided
        if args.image_url:
            success = await test_image_url(session, args.model, args.image_url, args.question)
            results.append(("Image URL", success))
        
        # Test with local image if provided
        if args.image_file:
            success = await test_local_image(session, args.model, args.image_file, args.question)
            results.append(("Local Image", success))
        
        # Test text-only mode if requested
        if args.text_only:
            success = await test_text_only(session, args.model, "What is the capital of France?")
            results.append(("Text-Only", success))
        
        # Show no tests were run
        if not results:
            print("\n" + "="*60)
            print("No tests specified. Use --image-url, --image-file, or --text-only")
            print("\nExamples:")
            print("  # Test with image URL")
            print("  python3 test_multimodal.py --image-url https://example.com/image.jpg")
            print("\n  # Test with local image")
            print("  python3 test_multimodal.py --image-file /path/to/image.jpg")
            print("\n  # Test with custom question")
            print("  python3 test_multimodal.py --image-file image.jpg --question 'What colors are in this image?'")
            print("\n  # Compare with text-only mode")
            print("  python3 test_multimodal.py --image-file image.jpg --text-only")
            print("="*60)
            return
        
        # Summary
        print(f"\n{'='*60}")
        print(f"Test Summary")
        print(f"{'='*60}")
        for test_name, success in results:
            status = "PASS" if success else "FAIL"
            print(f"{test_name}: {status}")
        print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
