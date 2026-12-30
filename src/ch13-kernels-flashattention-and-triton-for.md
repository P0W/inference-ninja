# Chapter 13: Kernels, FlashAttention, and Triton for the Mildly Brave




> **The 10-second version**
> Kernels are the GPU functions doing the actual work. FlashAttention tiles attention into fast on-chip memory, Triton makes writing kernels approachable, and profiling always comes before heroics.

Priya's profile shows attention taking a growing share of step time as contexts get longer. Dave suggests "turning attention down a bit." Priya explains that attention is not a volume knob. But it can be made much cheaper to move around.

## What a kernel is

A **kernel** is a function that runs on the GPU across thousands of threads in parallel. Every operation in a model (matrix multiply, softmax, layer norm, activation) is one or more kernels. Inference performance is, at the bottom, the performance of a few dozen kernels and the gaps between them.

Kernel work is where inference engineering meets GPU programming. Not everyone needs to write kernels, but everyone should be able to read a profile and say which kernel is slow and **why**: too much memory traffic, poor occupancy, launch overhead, or bad data layout.

## FlashAttention: same math, fewer trips to the warehouse

Standard attention computes a score matrix of size (sequence × sequence), writes it to HBM, reads it back for softmax, writes the probabilities, then reads them again to multiply by the values. For long sequences, that matrix is enormous, and the traffic dominates.

FlashAttention (Dao and colleagues) restructures the computation:

- Split queries, keys, and values into **tiles** that fit in on-chip SRAM.
- For each tile, compute partial scores, apply an **online softmax** (keeping a running maximum and running sum so tiles can be combined exactly), and accumulate the output.
- Never write the full score matrix to HBM.

The result is exact attention with far less memory traffic, and memory usage that grows linearly rather than quadratically with sequence length. Later versions improved parallelism and use newer hardware features. For decode, specialized variants (sometimes called flash-decoding) split long KV caches across many thread blocks so a single query can still use the whole GPU.

![Figure 13.1  FlashAttention keeps tiles on chip and never writes the giant matrix.](fig/f13_flash_tiling.png)

## The online softmax trick

The idea that makes tiling possible is worth seeing once:

```python
import numpy as np

def softmax_weighted_sum_streaming(scores, values, tile=4):
    """Exact softmax(scores) @ values, processed tile by tile."""
    m = -np.inf                     # running max
    s = 0.0                         # running sum of exp(score - m)
    acc = np.zeros(values.shape[1]) # running weighted sum
    for i in range(0, len(scores), tile):
        sc, v = scores[i:i + tile], values[i:i + tile]
        m_new = max(m, sc.max())
        scale = np.exp(m - m_new)   # rescale what we accumulated so far
        p = np.exp(sc - m_new)
        s = s * scale + p.sum()
        acc = acc * scale + p @ v
        m = m_new
    return acc / s

rng = np.random.default_rng(1)
scores, values = rng.normal(size=10), rng.normal(size=(10, 3))
ref = np.exp(scores - scores.max()) / np.exp(scores - scores.max()).sum() @ values
print(np.allclose(softmax_weighted_sum_streaming(scores, values), ref))
```

```text
True
```

Each tile only needs the running max, running sum, and running output. That is why the full matrix never has to exist.

## Triton: writing kernels in Python

Triton, created by OpenAI, is a language and compiler for writing GPU kernels in Python-like syntax. You think in **blocks** of data rather than individual threads, and the compiler handles much of the low-level scheduling. It is the most approachable path from "I can read a profile" to "I can fix the kernel."

The classic first kernel, vector addition:

```python
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                  # which block am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)     # the elements this block owns
    mask = offs < n                              # do not run off the end
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

def add(x, y, block=1024):
    out = torch.empty_like(x)
    n = out.numel()
    grid = (triton.cdiv(n, block),)              # the grid and BLOCK must agree
    add_kernel[grid](x, y, out, n, BLOCK=block)
    return out

x = torch.randn(1_000_000, device="cuda")
y = torch.randn(1_000_000, device="cuda")
print(torch.allclose(add(x, y), x + y))
```

Vector add is memory-bound (one FLOP per 12 bytes moved), so on arrays too big for the GPU's caches its speed is a pure test of memory bandwidth: measure it and compare to your GPU's peak. The next steps in the official Triton tutorials (fused softmax, matrix multiplication, fused attention) are an excellent curriculum.

## CUDA, CUTLASS, and friends

When Triton is not enough, engineers write CUDA C++ directly, or use template libraries such as CUTLASS for high-performance matrix multiplication building blocks. This is deep water: warps, shared-memory bank conflicts, tensor-core instruction shapes, asynchronous copies. You do not need it on day one. You do need to know it exists, so you know when a problem has moved past configuration into kernel engineering.

## A profiling workflow

1. Reproduce the slowness with a fixed workload (Chapter 9).
2. Capture a timeline (Nsight Systems or the PyTorch profiler).
3. Find the biggest bucket of time. Is it kernels, gaps between kernels, host-device copies, or CPU work?
4. For the top kernel, compute its expected time from bytes and FLOPs (Chapter 5). Is it near the roofline?
5. If near the roofline: change the algorithm or data size (batching, quantization, fusion).
6. If far below: investigate the kernel (Nsight Compute shows occupancy, memory throughput, and stalls).
7. Change one thing. Measure again. Write it down.

![Figure 13.2  Sometimes the bottleneck is the gaps between kernels, not the kernels.](fig/f13_kernel_gaps.png)

> **War story**
> A team spent a week hand-optimizing a custom kernel that took 4 percent of step time. The profile, once anyone looked at it carefully, showed 30 percent of step time in gaps between tiny kernel launches. Enabling CUDA graphs fixed that in an afternoon. Profile first; heroics second.

> **Try it**
> Time the Triton add kernel for 100 million elements and compute achieved bandwidth as (3 × 4 bytes × n) ÷ time. Time it properly: use `triton.testing.do_bench(lambda: add(x, y))`, which returns milliseconds, or call `torch.cuda.synchronize()` before and after your timer, because GPU launches are asynchronous (Chapter 18 explains the trap). Otherwise you will measure a bandwidth that beats physics. How close to your GPU's peak bandwidth do you get? Now try `block` sizes of 128, 512, 1024, and 4096. Which wins, and why might it differ on another GPU?

