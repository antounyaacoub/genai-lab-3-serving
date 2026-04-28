import time
from vllm import LLM, SamplingParams

# 1. Simulate the same ETL batch of 50 tasks
prompts = [
    f"Extract the main error from this log: [ERROR {i}] Database connection timed out in region us-east-1. User was attempting to checkout." 
    for i in range(50)
]

print("Loading vLLM Inference Engine... (Initializing PagedAttention)")

# Initialize the vLLM engine. 
# It takes over the GPU and pre-allocates KV-Cache blocks using OS-level pagination.
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Set generation parameters
sampling_params = SamplingParams(max_tokens=50, temperature=0.0)

print("\nStarting vLLM Continuous Batching Processing...")
start_time = time.time()
total_generated_tokens = 0

# 2. Pass the entire list of prompts at once. 
# vLLM automatically batches them and dynamically manages the KV-Cache.
outputs = llm.generate(prompts, sampling_params)

# Calculate exact tokens generated
for output in outputs:
    total_generated_tokens += len(output.outputs[0].token_ids)

end_time = time.time()
duration = end_time - start_time

print("-" * 40)
print(f"vLLM ENGINE RESULTS:")
print(f"Total Time: {duration:.2f} seconds")
print(f"Throughput: {(total_generated_tokens / duration):.2f} tokens/second")
print("-" * 40)
print("Observe the massive speedup. The GPU is now fully saturated using Continuous Batching!")