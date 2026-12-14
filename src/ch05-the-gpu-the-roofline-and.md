# Chapter 5: The GPU, the Roofline, and Why Your Expensive Chip Is Bored




> **The 10-second version**
> GPUs have far more math than memory bandwidth. A single user leaves the math idle; batching makes one weight read serve many users. That is the biggest lever you have, and it's free.

Morgan has a question. "We pay for GPUs that do a thousand trillion operations per second. The dashboard says utilization is 97 percent. Yet we generate text slower than a person types. Which number is lying?"

Neither, Priya explains. They are measuring different things. And the roofline model is how you reconcile them.

## A GPU in one minute

A modern data-center GPU is a large collection of **streaming multiprocessors (SMs)**, each with many arithmetic units, including specialized tensor cores for matrix math. Feeding them is a memory hierarchy:

| Level | Size (H100-class, approx.) | Bandwidth | Analogy |
|---|---|---|---|
| Registers | Tiny, per thread | Instant | The cutting board in your hands |
| Shared memory / L1 (SRAM) | Hundreds of KB per SM | Very high | The counter next to the stove |
| L2 cache | Tens of MB | High | The pantry down the hall |
| HBM (device memory) | 80 GB | ~3.35 TB/s | The warehouse across town |
| Host RAM over PCIe | Hundreds of GB | Tens of GB/s | A different city |

![Figure 5.1  The memory hierarchy, explained with a kitchen and a warehouse.](fig/f05_memory_hierarchy.png)

Model weights and the KV cache live in HBM. Every decode step drives a truck from the warehouse to the kitchen and back. The arithmetic is quick; the driving is the job.

> **Reality check**
> The "GPU utilization" metric from many monitoring tools only reports whether a kernel was running during the sample interval, not how much of the GPU it used. A GPU can show 97 percent "utilization" while its tensor cores are mostly idle, waiting on memory. For real insight, look at SM occupancy, achieved memory bandwidth, and tensor-core activity with a profiler.

## The roofline model

The roofline model, introduced by Williams, Waterman, and Patterson, answers one question: given how many FLOPs your kernel performs per byte it moves, what is the best performance you can hope for?

- If your kernel does little math per byte, you hit the **sloped roof**: performance = intensity × memory bandwidth. You are memory-bound.
- If it does a lot of math per byte, you hit the **flat roof**: peak compute. You are compute-bound.
- The corner where they meet is the **ridge point**: peak FLOPs ÷ bandwidth. For our H100-class numbers: 989 × 10¹² ÷ 3.35 × 10¹² ≈ **295 FLOPs per byte**.

![Figure 5.2  Roofline for an H100-class GPU](fig/f05_roofline.png)

Plot the three workloads from Chapter 3:

- **Decode at batch 1**: about 1 FLOP per byte. Deep in memory-bound territory, attaining about 0.3 percent of peak compute. The GPU is a sports car stuck behind a tractor.
- **Decode at batch 32**: about 32 FLOPs per byte (ignoring KV reads). Better, still memory-bound.
- **Prefill of 2,000 tokens**: thousands of FLOPs per byte. Compute-bound. This is where the advertised FLOPs actually matter.

## What batching really buys you

Let us compute decode at batch 32, including KV cache reads. Each of 32 sequences has a 2,048-token context. Per step, the GPU reads the weights once (16 GB) plus each sequence's KV cache (2,048 tokens × 128 KiB = 256 MiB each, 8 GiB total).

```python
bw = 3.35e12                                  # bytes per second
weights = 16e9
kv_per_token = 2 * 32 * 8 * 128 * 2           # 128 KiB
kv_read = 32 * 2048 * kv_per_token            # 32 sequences x 2K context
step = (weights + kv_read) / bw
print(f"step time      : {step*1e3:.2f} ms")
print(f"aggregate rate : {32/step:,.0f} tokens/s")
print(f"per-stream rate: {1/step:,.0f} tokens/s")
```

```text
step time      : 7.34 ms
aggregate rate : 4,360 tokens/s
per-stream rate: 136 tokens/s
```

Batch 1 gives one user about 209 tokens per second (ceiling). Batch 32 gives each user about 136 tokens per second, but serves 32 of them: about **21 times more total throughput** for a modest per-user slowdown. That trade is the economic engine of LLM serving.

![Figure 5.3  Batching: far more total throughput for a modest per-user slowdown.](fig/f05_batch_scaling.png)

Notice the KV reads: at batch 32 with 2K contexts, the cache adds 8 GiB of traffic per step on top of 16 GB of weights. At longer contexts, KV reads dominate. Long context is not just a memory capacity problem; it is a bandwidth problem.

## Measuring, not guessing

Two tools you should be comfortable with:

```bash
# Live view of memory and coarse utilization, once per second
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 1

# A timeline of every CUDA kernel, memory copy, and CPU thread
nsys profile -o serve_trace --trace=cuda,nvtx,osrt python run_benchmark.py
```

And from inside PyTorch (Chapter 18 explains `inference_mode` and the rest of the incantations):

```python
import torch
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True) as prof:
    with torch.inference_mode():
        model(**inputs)

print(prof.key_averages().table(sort_by="device_time_total", row_limit=15))   # older versions: "cuda_time_total"
prof.export_chrome_trace("trace.json")   # open in chrome://tracing or Perfetto
```

What to look for in a decode profile: the matrix multiplications (GEMMs) should dominate, and their achieved bandwidth should be a healthy fraction of peak. If you see many tiny kernels with gaps between them, you are paying CPU launch overhead; that is what CUDA graphs and fused kernels fix. If you see memory copies between host and device in the hot loop, someone is moving tensors to the CPU for no good reason, possibly to print them.

## Kernel tricks you should recognize

**Fusion.** Combine several small operations (for example, a matrix multiply, a bias add, and an activation) into one kernel so intermediate results stay in fast on-chip memory instead of round-tripping to HBM.

**CUDA graphs.** Record a sequence of kernel launches once and replay it, cutting CPU launch overhead, which matters a lot for small decode steps.

**FlashAttention.** Computes attention in tiles that fit in SRAM, never writing the full attention matrix to HBM. Same math, far less memory traffic. Covered in Chapter 13.

## Common mistakes

- Trusting "GPU utilization" as a measure of efficiency.
- Comparing GPUs by peak FLOPs for decode-heavy workloads. Compare memory bandwidth and capacity.
- Profiling the first request. Warm up first; the first call pays for compilation, memory allocation, and caching.

> **Try it**
> Using the snippet above, compute aggregate tokens per second for batch sizes 1, 8, 32, 128 at 2K context, then at 16K context. Plot both curves. At what batch size does the KV traffic exceed the weight traffic for each context length? (For 2K context it happens at batch 60; for 16K, at batch 8. Also notice that at 16K context, batch 32 already needs 64 GiB of KV cache: past about 24 sequences, that point does not fit on one 80 GB GPU at all. Math is happy to compute numbers your hardware will refuse to run.)

