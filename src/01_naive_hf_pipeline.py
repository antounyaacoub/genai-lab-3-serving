import time
import torch
from transformers import pipeline

# 1. Simulate an ETL batch of 50 tasks
prompts = [
    f"Extract the main error from this log: [ERROR {i}] Database connection timed out in region us-east-1. User was attempting to checkout." 
    for i in range(50)
]

print("Loading Naive HuggingFace Pipeline... (Downloading TinyLlama)")
# We use TinyLlama because it fits easily into any GPU for fast lab testing
pipe = pipeline(
    "text-generation", 
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", 
    device_map="cuda", # Load onto the GPU
    torch_dtype=torch.float16
)

print("\nStarting Naive Sequential Processing...")
start_time = time.time()
total_generated_tokens = 0

# 2. Process sequentially (The Bottleneck)
for prompt in prompts:
    # Max_new_tokens=50 forces the model to generate a solid chunk of text
    output = pipe(prompt, max_new_tokens=50, do_sample=False, return_full_text=False)
    
    # Roughly estimating tokens based on word count for logging purposes
    generated_text = output[0]['generated_text']
    total_generated_tokens += len(generated_text.split()) 

end_time = time.time()
duration = end_time - start_time

print("-" * 40)
print(f"NAIVE PIPELINE RESULTS:")
print(f"Total Time: {duration:.2f} seconds")
print(f"Throughput: {(total_generated_tokens / duration):.2f} tokens/second")
print("-" * 40)
print("The GPU compute cores are sitting idle 90% of the time, waiting for weights to load from HBM to SRAM.")