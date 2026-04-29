import sys
import io
import time
from vllm import LLM, SamplingParams

# Save original stdout/stderr
original_stdout = sys.stdout
original_stderr = sys.stderr

# Define a dummy file class that provides a fileno method
class DummyFile(io.TextIOBase):
    def write(self, s):
        # Optionally, you can pipe this to the original stdout/stderr
        # to still see some vLLM internal output if desired.
        # For now, we'll just discard it to avoid further fileno issues.
        pass
    def fileno(self):
        return 1 # Return an arbitrary valid file descriptor number

# Patch sys.stdout and sys.stderr with our dummy
sys.stdout = DummyFile()
sys.stderr = DummyFile()

# We scale the load up to 200 concurrent tasks
prompts = [
    f"Analyze this server metric. CPU usage at {i}%. Is this anomalous?" 
    for i in range(200)
]

print("Loading vLLM Engine for Stress Test...")

# TODO: ENGINEERING CHALLENGE
# By default, vLLM reserves 90% of your GPU VRAM for the KV-Cache.
# The current setting below restricts it to 20% (0.2).
# This will likely crash or cause massive performance degradation because the KV-Cache has no room to store the 200 concurrent sequences.

# Task:
# 1. Tune `gpu_memory_utilization` to find the highest safe value for your T4 GPU (usually between 0.8 and 0.95).
# 2. Tune `max_model_len` (Context window limit). Reducing it frees up KV-cache memory blocks. TinyLlama supports 2048, but our prompts are short. Try setting it to 512.
# 3. Add the `max_num_seqs` parameter to explicitly control how many sequences can be in the Continuous Batch simultaneously (try 100 or 256).

try:
    llm = LLM(
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        gpu_memory_utilization=0.2, # TODO: Fix this. 
        # max_model_len=...         # TODO: Add this to optimize memory blocks
        # max_num_seqs=...          # TODO: Add this to maximize batch size
        enforce_eager=True            # Bypasses the CUDA Graph memory spike
    )

    sampling_params = SamplingParams(max_tokens=50, temperature=0.0)

    print("\nStarting vLLM Stress Test...")
    start_time = time.time()
    outputs = llm.generate(prompts, sampling_params)

    total_tokens = sum([len(o.outputs[0].token_ids) for o in outputs])
    duration = time.time() - start_time

    print("-" * 40)
    print(f"STRESS TEST SUCCESS:")
    print(f"Total Time: {duration:.2f} seconds")
    print(f"Throughput: {(total_tokens / duration):.2f} tokens/second")
    print("-" * 40)

except ValueError as e:
    print("\n[CRASH] Value Error: ", e)
    print("Hint: Your max_model_len or memory utilization is incorrectly configured.")
except Exception as e:
    print("\n[CRASH] Engine Error: ", e)
    print("Hint: You likely ran out of KV-Cache memory blocks! Increase gpu_memory_utilization.")