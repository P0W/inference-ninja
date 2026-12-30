# Chapter 11: Quantization, or How to Lose Weight Without Losing Your Mind




> **The 10-second version**
> Fewer bits per weight means less memory and faster decode, at some quality cost. Per-channel or per-group scales beat one scale for everything, and only a task-shaped eval tells you whether it's safe to ship.

Morgan has heard that "4-bit" models are four times cheaper. Dave has heard they are "basically the same." The model team has heard nothing, because nobody asked them. Priya schedules an evaluation, which is the least exciting and most important word in this chapter.

## Why quantize

Quantization stores numbers with fewer bits. For inference, it does three things:

1. **Shrinks memory**, so bigger models or more users fit (Chapter 3's table).
2. **Speeds up memory-bound decode**, because fewer bytes move per token (Chapter 5).
3. **Can speed up compute**, if the hardware has fast low-precision math (for example, FP8 tensor cores on recent GPUs).

The price: approximation error, which may or may not matter for your task.

## The formats

| Format | Bits | Typical use | Notes |
|---|---|---|---|
| BF16 / FP16 | 16 | Baseline serving | Usually the quality reference |
| FP8 (E4M3 / E5M2) | 8 | Weights, activations, KV cache on supporting GPUs | Often a small quality cost; hardware support matters |
| INT8 | 8 | Weights and sometimes activations | Outliers in activations make it tricky |
| INT4 (weight-only) | 4 | Memory-constrained serving, local models | Larger quality risk; calibration methods help a lot |
| GGUF k-quants (for example Q4_K_M) | ~4–6 | llama.cpp local inference | Block-wise schemes with per-block scales |

Common methods for weight-only 4-bit quantization include **GPTQ** (which uses approximate second-order information to compensate for rounding error) and **AWQ** (which protects weights that matter most for activations). Both use a small calibration dataset.

## How quantization works, in fifteen lines

The simplest scheme is symmetric linear quantization: pick a scale so the largest magnitude maps to 127, divide, round, clip. The crucial question is how many numbers share one scale.

```python
import numpy as np

rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, size=(4096, 4096)).astype(np.float32)
w[0, :8] = 0.9                       # a few outliers, because real weights are rude

def per_tensor(w):
    s = np.abs(w).max() / 127
    return np.clip(np.round(w / s), -127, 127).astype(np.int8), s

def per_channel(w):
    s = np.abs(w).max(axis=1, keepdims=True) / 127
    return np.clip(np.round(w / s), -127, 127).astype(np.int8), s

for name, fn in [("per-tensor", per_tensor), ("per-channel", per_channel)]:
    q, s = fn(w)
    err = np.abs(q.astype(np.float32) * s - w)
    zeros = (q[1:] == 0).mean()      # rows without the outliers
    print(f"{name:12s} mean abs err {err.mean():.6f} | normal rows rounded to zero: {zeros:.1%}")
```

```text
per-tensor   mean abs err 0.001772 | normal rows rounded to zero: 14.1%
per-channel  mean abs err 0.000150 | normal rows rounded to zero: 1.2%
```

Eight outlier values in one row forced a per-tensor scale so coarse that 14 percent of all the other weights rounded to exactly zero. Giving each row its own scale cut the error by about **12x**. This is why real schemes use per-channel or per-group scales (for example, one scale per 128 weights), and why outliers are the central villain of quantization research.

![Figure 11.1  Who shares a scale decides how much error you get.](fig/f11_quant_scales.png)

## Memory math with scales

Scales are not free. INT4 with one FP16 scale per group of 128 weights adds 16 bits per 128 weights, about 0.125 bits per weight. So "4-bit" is really about 4.1 to 4.5 bits per weight in practice, depending on group size and extra zero-points. Budget accordingly.

![Figure 11.2  One 70B model on three diets.](fig/f11_bits_memory.png)

## What to quantize

- **Weights only**: the most common and safest starting point; big win for memory-bound decode.
- **Weights and activations** (for example, FP8 W8A8): can speed up compute-bound prefill on hardware with fast FP8 math.
- **KV cache**: halves cache memory with FP8; huge for long-context capacity. Validate on long-context tasks specifically.

## The evaluation checklist

Quality checks must be task-shaped. A general benchmark score is a smoke alarm, not a building inspection.

1. Your own task suite: real prompts with graded expected outputs, at least a few hundred items.
2. Long-context tasks, if you serve long context (retrieval from deep in the document).
3. Structured output validity: does JSON still parse? Do tool calls still match the schema?
4. Safety and refusal behavior, unchanged within tolerance.
5. Multilingual behavior, if you serve multiple languages; low-resource languages often degrade first.
6. Performance: TTFT, TPOT, throughput, memory at your operating point.
7. Side-by-side human review of a random sample. Numbers miss weirdness.

> **War story**
> A team quantized an assistant to INT4, saw a tiny drop on a general benchmark, and shipped. Two days later, customers reported that generated JSON occasionally contained a trailing comma. The general benchmark had no JSON. A 200-item structured-output test would have caught it in ten minutes.

## Common mistakes

- Trusting a single benchmark number.
- Quantizing the KV cache and testing only short prompts.
- Comparing a quantized model against a different baseline prompt template.
- Forgetting that a quantization format must be supported by your engine and hardware to actually run fast. Unsupported formats may be dequantized on the fly, saving memory but not time.

> **Try it**
> Change the quantization code to use groups of 128 columns per scale instead of whole rows, and measure the error. Then try 4-bit: change **both** the divisor (127 → 7) and the clip (−7..7). Change only the clip and you will measure your own bug. How much does grouping rescue 4-bit? This is the intuition behind every modern weight-only scheme.

