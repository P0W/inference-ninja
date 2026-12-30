# Chapter 3: The Transformer Math You Actually Need




> **The 10-second version**
> Six formulas (weight memory, FLOPs per token, decode ceiling, arithmetic intensity, KV per token, Little's Law) let you estimate almost anything on a napkin, before you burn a GPU-hour on a benchmark.

Dave forwards an article titled "Why your LLM is slow: the hidden truth." Priya reads it. The hidden truth is arithmetic. It is always arithmetic.

You do not need to derive backpropagation to be an excellent inference engineer. You do need about six formulas, and you need them so well that you can do them in a meeting without a laptop.

![Figure 3.1  The six formulas. Laminate them.](fig/f03_formulas.png)

## Tokens, parameters, and layers

A decoder-only transformer turns a sequence of tokens into a probability distribution over the next token. It does this by passing each token's vector through a stack of identical layers. Each layer has two big parts:

- **Attention**, which lets each token look at earlier tokens. This is where the KV cache comes from.
- **The MLP (feed-forward network)**, which transforms each token independently. This is where most of the parameters live.

For our running example, a Llama-3.1-8B-shaped model has 32 layers, a hidden size of 4,096, 32 query heads, 8 key/value heads, a head dimension of 128, and about 8 billion parameters.

## Formula 1: weight memory

Weight memory is parameters times bytes per parameter.

| Precision | Bytes per parameter | 8B model | 70B model |
|---|---|---|---|
| FP32 | 4 | 32 GB | 280 GB |
| FP16 / BF16 | 2 | 16 GB | 140 GB |
| FP8 / INT8 | 1 | 8 GB | 70 GB |
| INT4 | 0.5 | 4 GB (+ scales) | 35 GB raw, ~37 GB with group scales |

![Figure 3.2  Bytes per parameter decide how many GPUs you're buying.](fig/f03_weight_memory.png)

This one table explains half of all deployment decisions. A 70B model in BF16 does not fit on a single 80 GB GPU. In FP8 it fits, but leaves little room for anything else. In INT4 it fits comfortably, with quality trade-offs you must measure.

## Formula 2: FLOPs per token

A forward pass costs roughly **2 × parameters** floating-point operations per token: one multiply and one add for each weight. Attention adds a term that grows with context length, but for moderate contexts the parameter term dominates.

For the 8B model: 2 × 8 × 10⁹ = 16 GFLOPs per token.

A 2,000-token prompt therefore needs about 32 TFLOPs of prefill work. On a GPU with 989 TFLOP/s of dense BF16 compute, that is about 32 ms in a perfect world; at a realistic 50 percent utilization it is about **65 milliseconds**. Real numbers will be higher still, because attention, memory traffic, and scheduling all want a cut.

## Formula 3: bytes per token in decode

During decode, each step produces one token per sequence, but the GPU must read essentially every weight from memory to do it. At batch size 1, that is 16 GB of reads to produce one token.

With 3.35 TB/s of memory bandwidth: 16 GB ÷ 3.35 TB/s ≈ **4.8 ms per token**, so the ceiling for ordinary one-token-per-step decode is about **209 tokens per second** for a single stream, before reading any KV cache and before any overhead. You will not hit it. The only ways past it are moving fewer bytes per output token: lower-precision weights (Chapter 11), or tricks that accept several tokens per weight read (Chapter 12).

This is the single most important insight in inference: **single-stream decode is limited by how fast you can move the weights, not by how fast you can multiply them.**

## Formula 4: arithmetic intensity

Arithmetic intensity is FLOPs performed per byte moved. At batch size 1 in BF16, decode does about 2 FLOPs per parameter while moving 2 bytes per parameter: an intensity of about **1 FLOP per byte**. The GPU can sustain about 295 FLOPs per byte before it becomes compute-bound (Chapter 5 explains why). So at batch 1, the roofline caps you at about 1/295, roughly 0.3 percent, of peak compute: more than 99 percent of the math the chip could do never gets done. The arithmetic units are not lazy; they are starving.

Batching helps because the same weight read serves every sequence in the batch. At batch 32, one weight read produces 32 tokens, and intensity rises roughly 32-fold. This is why batching is the most important optimization in LLM serving.

## Formula 5: KV cache per token

For every token in context, every layer stores a key vector and a value vector for each KV head:

KV bytes per token = 2 × layers × KV heads × head dimension × bytes per element

For the 8B model in FP16: 2 × 32 × 8 × 128 × 2 = 131,072 bytes = **128 KiB per token**. (Why 8 KV heads when the model has 32 attention heads? That's grouped-query attention, GQA, and Chapter 6 explains it.) Chapter 6 is entirely about the consequences, which are dramatic.

## Formula 6: Little's Law

Little's Law connects throughput and latency in any stable system:

concurrency in the system = arrival rate × average time in the system

If NovaChat receives 50 requests per second and each takes 4 seconds end to end, there are, on average, **200 requests in flight**. Careful, though: only the requests actually running on a GPU hold KV cache; the ones waiting in a queue hold nothing but a grudge. (Parked conversations and cached prefixes hold memory too; budget for those separately.) So apply Little's Law to the time a request is **resident on the GPU** (prefill plus decode). If 1 of those 4 seconds is GPU time, about 50 sequences need cache at once on average, and you size memory for the peak, not the average. Little's Law is the bridge between "requests per second" (what Dave talks about) and "concurrent sequences" (what your GPU memory cares about).

## A napkin calculator

```python
def napkin(params_b=8, bytes_per_param=2, layers=32, kv_heads=8, head_dim=128,
           kv_bytes=2, bw_tbps=3.35, peak_tflops=989, mfu=0.5):
    # mfu = "model FLOPs utilization": the fraction of peak compute you actually achieve
    weights = params_b * 1e9 * bytes_per_param
    kv_per_tok = 2 * layers * kv_heads * head_dim * kv_bytes
    print(f"weights            : {weights/1e9:.1f} GB")
    print(f"KV per token       : {kv_per_tok/1024:.0f} KiB")
    print(f"decode ceiling b=1 : {bw_tbps*1e12/weights:.0f} tok/s")
    for prompt in (500, 2000, 8000):
        ms = 2 * params_b * 1e9 * prompt / (peak_tflops * 1e12 * mfu) * 1e3
        print(f"prefill {prompt:5d} tok : {ms:6.1f} ms (at {mfu:.0%} MFU)")

napkin()
```

Output:

```text
weights            : 16.0 GB
KV per token       : 128 KiB
decode ceiling b=1 : 209 tok/s
prefill   500 tok :   16.2 ms (at 50% MFU)
prefill  2000 tok :   64.7 ms (at 50% MFU)
prefill  8000 tok :  258.8 ms (at 50% MFU)
```

> **War story**
> A team swore their new GPU was "broken" because single-user generation only improved 15 percent over the old one, while the spec sheet promised 3x more FLOPs. The new GPU had 3x the compute but only 1.2x the memory bandwidth. Single-stream decode is bandwidth-bound. The GPU was fine; the expectation was the bug.

## Common mistakes

- Quoting FLOPs for a memory-bound workload.
- Forgetting that the KV cache, activations, and the runtime itself need memory too, not just the weights.
- Confusing tokens with words. Budget in tokens, always.

> **Try it**
> Run napkin() for a 70B model (80 layers, 8 KV heads) in BF16 and in FP8. What is the single-stream decode ceiling in each case? Why does FP8 nearly double it even though the GPU's arithmetic did not change? (Answer: half the bytes per token to read.)

