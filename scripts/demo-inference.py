#!/usr/bin/env python3
"""
Demo script for testing inference on Inferentia2.

This script demonstrates:
- Connecting to the inference endpoint
- Sending generation requests
- Measuring latency and throughput
- Comparing different configurations
"""

import os
import sys
import time
import json
import argparse
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    sys.exit(1)


# Sample prompts for demo
DEMO_PROMPTS = [
    "Explain the concept of machine learning in simple terms.",
    "Write a Python function to calculate the Fibonacci sequence.",
    "What are the main benefits of using Kubernetes for container orchestration?",
    "Describe the architecture of a transformer neural network.",
    "How does distributed training work in deep learning?",
    "What is the difference between supervised and unsupervised learning?",
    "Explain the concept of attention mechanism in neural networks.",
    "Write a SQL query to find the top 10 customers by total order value.",
    "What are the key considerations when deploying ML models to production?",
    "Describe the role of AWS Trainium in accelerating machine learning workloads.",
]

# Chat prompts for demo
CHAT_PROMPTS = [
    [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What is AWS Inferentia2?"},
    ],
    [
        {"role": "system", "content": "You are a Python programming expert."},
        {"role": "user", "content": "How do I optimize a for loop in Python?"},
    ],
    [
        {"role": "system", "content": "You are a cloud architecture consultant."},
        {"role": "user", "content": "What are best practices for running LLMs on Kubernetes?"},
    ],
]


class InferenceClient:
    """Client for interacting with the inference API."""
    
    def __init__(self, base_url: str, timeout: int = 60):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
    
    def health_check(self) -> Dict[str, Any]:
        """Check if the service is healthy."""
        response = self.session.get(
            f"{self.base_url}/health",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Dict[str, Any]:
        """Generate text from a prompt."""
        start_time = time.time()
        
        response = self.session.post(
            f"{self.base_url}/v1/generate",
            json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        
        result = response.json()
        result["client_latency_ms"] = (time.time() - start_time) * 1000
        return result
    
    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """Send a chat completion request."""
        start_time = time.time()
        
        response = self.session.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": "mistral-7b",
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        
        result = response.json()
        result["client_latency_ms"] = (time.time() - start_time) * 1000
        return result


def run_latency_test(
    client: InferenceClient,
    prompts: List[str],
    max_tokens: int = 256,
) -> Dict[str, Any]:
    """Run latency test with sequential requests."""
    
    print("\n" + "=" * 60)
    print("  Latency Test (Sequential Requests)")
    print("=" * 60)
    
    latencies = []
    tokens_per_second = []
    
    for i, prompt in enumerate(prompts):
        print(f"\n[{i+1}/{len(prompts)}] Prompt: {prompt[:50]}...")
        
        try:
            result = client.generate(prompt, max_tokens=max_tokens)
            
            latency = result["client_latency_ms"]
            completion_tokens = result["completion_tokens"]
            tps = (completion_tokens / latency) * 1000 if latency > 0 else 0
            
            latencies.append(latency)
            tokens_per_second.append(tps)
            
            print(f"  Latency: {latency:.2f}ms")
            print(f"  Tokens: {completion_tokens}")
            print(f"  Tokens/sec: {tps:.2f}")
            print(f"  Response: {result['generated_text'][:100]}...")
            
        except Exception as e:
            print(f"  Error: {e}")
    
    # Calculate statistics
    stats = {
        "total_requests": len(prompts),
        "successful_requests": len(latencies),
        "mean_latency_ms": statistics.mean(latencies) if latencies else 0,
        "median_latency_ms": statistics.median(latencies) if latencies else 0,
        "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0,
        "min_latency_ms": min(latencies) if latencies else 0,
        "max_latency_ms": max(latencies) if latencies else 0,
        "mean_tokens_per_second": statistics.mean(tokens_per_second) if tokens_per_second else 0,
    }
    
    return stats


def run_throughput_test(
    client: InferenceClient,
    prompts: List[str],
    concurrency: int = 4,
    max_tokens: int = 256,
) -> Dict[str, Any]:
    """Run throughput test with concurrent requests."""
    
    print("\n" + "=" * 60)
    print(f"  Throughput Test (Concurrency: {concurrency})")
    print("=" * 60)
    
    latencies = []
    total_tokens = 0
    errors = 0
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {
            executor.submit(client.generate, prompt, max_tokens): prompt
            for prompt in prompts
        }
        
        for future in as_completed(futures):
            prompt = futures[future]
            try:
                result = future.result()
                latencies.append(result["client_latency_ms"])
                total_tokens += result["completion_tokens"]
                print(f"  Completed: {prompt[:30]}... ({result['client_latency_ms']:.2f}ms)")
            except Exception as e:
                errors += 1
                print(f"  Failed: {prompt[:30]}... ({e})")
    
    total_time = time.time() - start_time
    
    stats = {
        "total_requests": len(prompts),
        "successful_requests": len(latencies),
        "failed_requests": errors,
        "concurrency": concurrency,
        "total_time_seconds": total_time,
        "requests_per_second": len(latencies) / total_time if total_time > 0 else 0,
        "total_tokens_generated": total_tokens,
        "tokens_per_second": total_tokens / total_time if total_time > 0 else 0,
        "mean_latency_ms": statistics.mean(latencies) if latencies else 0,
    }
    
    return stats


def run_chat_demo(client: InferenceClient) -> None:
    """Run interactive chat demo."""
    
    print("\n" + "=" * 60)
    print("  Chat Completion Demo")
    print("=" * 60)
    
    for i, messages in enumerate(CHAT_PROMPTS):
        print(f"\n--- Chat {i+1} ---")
        print(f"System: {messages[0]['content']}")
        print(f"User: {messages[1]['content']}")
        
        try:
            result = client.chat_completion(messages)
            response = result["choices"][0]["message"]["content"]
            print(f"Assistant: {response}")
            print(f"Latency: {result['client_latency_ms']:.2f}ms")
            print(f"Tokens: {result['usage']['total_tokens']}")
        except Exception as e:
            print(f"Error: {e}")


def print_summary(
    latency_stats: Dict[str, Any],
    throughput_stats: Dict[str, Any],
) -> None:
    """Print summary of test results."""
    
    print("\n" + "=" * 60)
    print("  Test Summary")
    print("=" * 60)
    
    print("\n  Latency Test Results:")
    print(f"    Mean Latency:     {latency_stats['mean_latency_ms']:.2f} ms")
    print(f"    Median Latency:   {latency_stats['median_latency_ms']:.2f} ms")
    print(f"    P95 Latency:      {latency_stats['p95_latency_ms']:.2f} ms")
    print(f"    Min/Max:          {latency_stats['min_latency_ms']:.2f} / {latency_stats['max_latency_ms']:.2f} ms")
    print(f"    Tokens/Second:    {latency_stats['mean_tokens_per_second']:.2f}")
    
    print("\n  Throughput Test Results:")
    print(f"    Concurrency:      {throughput_stats['concurrency']}")
    print(f"    Total Time:       {throughput_stats['total_time_seconds']:.2f} s")
    print(f"    Requests/Second:  {throughput_stats['requests_per_second']:.2f}")
    print(f"    Tokens/Second:    {throughput_stats['tokens_per_second']:.2f}")
    print(f"    Success Rate:     {(throughput_stats['successful_requests'] / throughput_stats['total_requests'] * 100):.1f}%")
    
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Demo script for Inferentia2 inference testing"
    )
    
    parser.add_argument(
        "--endpoint",
        type=str,
        default=os.environ.get("INFERENCE_ENDPOINT", "http://localhost:8000"),
        help="Inference endpoint URL",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Number of concurrent requests for throughput test",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=5,
        help="Number of prompts to use for testing",
    )
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        help="Skip latency test",
    )
    parser.add_argument(
        "--skip-throughput",
        action="store_true",
        help="Skip throughput test",
    )
    parser.add_argument(
        "--skip-chat",
        action="store_true",
        help="Skip chat demo",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode",
    )
    
    args = parser.parse_args()
    
    # Create client
    client = InferenceClient(args.endpoint)
    
    # Check health
    print("\n" + "=" * 60)
    print("  EKS Trainium & Inferentia2 Demo - Inference Testing")
    print("=" * 60)
    print(f"\n  Endpoint: {args.endpoint}")
    
    try:
        health = client.health_check()
        print(f"  Status: {health['status']}")
        print(f"  Model Loaded: {health['model_loaded']}")
        print(f"  Neuron Cores: {health['neuron_cores']}")
    except Exception as e:
        print(f"\n  Error connecting to endpoint: {e}")
        print("  Make sure the inference service is running.")
        sys.exit(1)
    
    # Select prompts
    prompts = DEMO_PROMPTS[:args.num_prompts]
    
    # Run tests
    latency_stats = {}
    throughput_stats = {}
    
    if not args.skip_latency:
        latency_stats = run_latency_test(client, prompts, args.max_tokens)
    
    if not args.skip_throughput:
        throughput_stats = run_throughput_test(
            client, prompts * 2, args.concurrency, args.max_tokens
        )
    
    if not args.skip_chat:
        run_chat_demo(client)
    
    # Print summary
    if latency_stats and throughput_stats:
        print_summary(latency_stats, throughput_stats)
    
    # Interactive mode
    if args.interactive:
        print("\n" + "=" * 60)
        print("  Interactive Mode (type 'quit' to exit)")
        print("=" * 60)
        
        while True:
            try:
                prompt = input("\nYou: ").strip()
                if prompt.lower() == "quit":
                    break
                if not prompt:
                    continue
                
                result = client.generate(prompt, max_tokens=args.max_tokens)
                print(f"\nAssistant: {result['generated_text']}")
                print(f"[Latency: {result['client_latency_ms']:.2f}ms, Tokens: {result['completion_tokens']}]")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")
    
    print("\nDemo complete!")


if __name__ == "__main__":
    main()

