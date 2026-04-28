# Lab 3: Serving & Scaling Open-Weight LLMs

## Objective
Deploying LLMs in production is a systems engineering problem, not just a data science problem. Naive deployments process requests sequentially and pre-allocate contiguous chunks of VRAM for the KV-Cache, wasting up to 80% of GPU memory (Internal Fragmentation).

In this lab, you will:
1. Run a batch ETL job using the standard HuggingFace `transformers` library and observe the GPU bottleneck.
2. Swap the backend engine to **vLLM**, which uses **PagedAttention** and **Continuous Batching**.
3. Observe a massive 5x to 10x increase in Tokens-Per-Second (Throughput) on the exact same GPU hardware.
4. Tune the physical VRAM allocation of the GPU to prevent Out-Of-Memory (OOM) crashes under heavy load.

## ⚠️ Crucial Environment Setup
**You cannot run this lab on a MacBook.** `vLLM` requires an NVIDIA GPU and CUDA. 
You must run this in **Google Colab** or on a **GCP Compute Engine VM** with an attached T4 or L4 GPU.

### If using Google Colab:
1. Open [Google Colab](https://colab.research.google.com/).
2. Go to **Runtime** -> **Change runtime type** -> Select **T4 GPU**.
3. Create a new cell and clone this repo: 
   `!git clone https://github.com/antounyaacoub/genai-lab-3-serving.git`
4. Change directory: 
   `%cd genai-lab-3-serving`
5. Install dependencies (this takes ~2 minutes to install vLLM's CUDA wheels):
   `!pip install -r requirements.txt`

---

## Part 1: The Naive Bottleneck
Look at `src/01_naive_hf_pipeline.py`. This simulates a data pipeline trying to process 50 logs using a local open-source model. It uses the standard HuggingFace pipeline.

**Your Task:**
1. Run the script: `!python src/01_naive_hf_pipeline.py`
2. Look at the total execution time and the **Tokens Per Second**. The GPU is severely underutilized because it is processing requests sequentially, bottlenecked by memory bandwidth.

## Part 2: The PagedAttention Revolution
Look at `src/02_vllm_paged_attention.py`. We replace the inference engine with `vLLM`. Instead of running a loop, we pass all 50 prompts to the engine at once. vLLM uses OS-level virtual memory pagination to dynamically allocate KV-Cache blocks, saturating the GPU compute cores.

**Your Task:**
1. Run the script: `!python src/02_vllm_paged_attention.py`
2. Compare the Tokens Per Second. You should see a massive throughput multiplier. This is how enterprise cloud APIs are built.

## Part 3: The VRAM Tuning Challenge
In production, you must explicitly manage how much VRAM the KV-Cache is allowed to consume. If you allow too much, the GPU crashes. If you allow too little, the batch size drops and throughput dies.

Open `src/03_vram_tuning_challenge.py`.

**Your Engineering Tasks:**
1. Run the script. It will likely **crash or refuse to start** because `gpu_memory_utilization` is set to `0.2` (20%), which leaves no room for the KV-Cache.
2. Read the vLLM documentation and tune `gpu_memory_utilization`, `max_model_len`, and `max_num_seqs` to successfully process a massive batch of 200 logs as fast as physically possible on your T4 GPU without crashing.