# Chapter 6: The KV Cache, a Love Story with Memory Problems




> **The 10-second version**
> The KV cache is the model's notebook: past keys and values, saved so it doesn't re-read the whole conversation every word. Fast, but it grows with every token of every user, so memory decides how many users you serve.

NovaChat ships a "chat with your documents" feature. Users can now upload a 300-page contract. Within an hour, Kenji reports out-of-memory errors on GPUs that were fine yesterday. "We did not change the model," says Dave, wounded. "We changed the context," says Priya. "Same thing, to the memory allocator."

## The KV cache in plain English

Imagine reading a mystery novel aloud, one word at a time, and before every new word you must re-read the entire book from page one to remember who did what. That is generation without a KV cache. Now imagine keeping a notebook: after each word you jot down the important facts about it, and before the next word you glance at your notes instead of re-reading. That notebook is the KV cache.

In transformer terms: for every token, each attention layer computes a **query** (what this token is looking for), a **key** (what this token offers to others), and a **value** (the information it carries). A new token's query is compared against the keys of all previous tokens, and their values are blended accordingly. The keys and values of old tokens never change once computed, because a causal model never lets earlier tokens look at later ones. So we compute them once, store them, and reuse them at every later step. "KV" is simply **K**eys and **V**alues.

![Figure 6.1  The KV cache in one picture](fig/f06_kv_explained.png)

The measurement in the figure above comes from a toy attention layer of width 1,024 generating 2,000 tokens in NumPy. Without the cache, the key and value projections cost 8,393 GFLOPs; with it, 8.4 GFLOPs, a 1,000x reduction in that work. The wall-clock speedup was 6.9x, because the attention reads themselves still grow with length and do not go away. The outputs were identical. In Chapter 18 the same experiment on a small GPT-style model in PyTorch gives about 4x faster generation, again with identical tokens.

Three facts follow, and they drive the rest of this chapter:

1. The cache makes generation fast, so every serving engine uses it.
2. The cache grows by a fixed amount for **every token of every active sequence**, so it consumes memory in proportion to context length times concurrency.
3. The cache must be **read** at every decode step, so it also consumes memory bandwidth (Chapter 5).

## What the cache stores and why

Attention lets each new token look at every earlier token through their keys and values. Without a cache, generating token number 5,000 would require recomputing keys and values for the previous 4,999 tokens, at every layer. With a cache, you compute each token's keys and values exactly once and keep them.

The KV cache turns quadratic recomputation into linear memory. That is a great trade until the memory runs out.

## The formula, again, because it matters

KV bytes per token = 2 × layers × KV heads × head dimension × bytes per element

```python
GiB = 1024**3

def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_elem=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_elem

models = [
    ("8B (GQA, 8 KV heads)",       32,  8, 128),
    ("8B if no GQA (32 KV heads)", 32, 32, 128),
    ("70B (GQA, 8 KV heads)",      80,  8, 128),
]
for name, L, H, D in models:
    b = kv_bytes_per_token(L, H, D)
    print(f"{name:30s} {b/1024:4.0f} KiB/token | 8K ctx {b*8192/GiB:5.2f} GiB"
          f" | 128K ctx {b*131072/GiB:6.2f} GiB")
```

```text
8B (GQA, 8 KV heads)            128 KiB/token | 8K ctx  1.00 GiB | 128K ctx  16.00 GiB
8B if no GQA (32 KV heads)      512 KiB/token | 8K ctx  4.00 GiB | 128K ctx  64.00 GiB
70B (GQA, 8 KV heads)           320 KiB/token | 8K ctx  2.50 GiB | 128K ctx  40.00 GiB
```

Read that last column slowly. One user with a 128K-token context needs 16 GiB (about 17.2 GB) of KV cache on the 8B model: a bit **more** than the model's own 16 GB of weights. On the 70B model, one such user needs 40 GiB.

![Figure 6.2  KV cache growth with context length](fig/f06_kv_growth.png)

## GQA and MQA: the architecture fights back

Originally, every attention head had its own keys and values (multi-head attention, MHA). **Multi-query attention (MQA)** shares one key/value head across all query heads. **Grouped-query attention (GQA)** is the compromise: groups of query heads share a key/value head. Our 8B model uses 32 query heads and 8 KV heads, a 4x reduction in KV cache versus MHA, with a small quality cost that model builders consider well worth it.

As an inference engineer you do not choose the architecture, but you must read it. The number of KV heads in the model config is one of the first things to check, because it determines how many users you can serve.

## MLA: when the formula stops working

Some newer models (DeepSeek-V2 popularized it) use **multi-head latent attention (MLA)**. Instead of caching full keys and values for every KV head, each layer caches one small compressed **latent** vector per token (plus a small positional piece), and reconstructs keys and values from it on the fly. DeepSeek reported cutting KV cache by more than 90 percent compared with their earlier dense model.

The napkin formula changes accordingly. For MLA, KV bytes per token ≈ layers × (latent size + positional key size) × bytes per element. A DeepSeek-V3-shaped model (61 layers, a 512-value latent, a 64-value positional key) in BF16 needs about 61 × 576 × 2 ≈ **69 KiB per token**, for a model with hundreds of billions of parameters. So before you buy GPUs, read two things in the config: `num_key_value_heads`, and whether the attention is latent-compressed. Using GQA on an MLA model will make you buy several times more memory than you need, which Morgan will notice. And some newer **hybrid** architectures mix ordinary attention layers with linear-attention or state-space layers (Mamba-style) whose per-sequence state stays a fixed size instead of growing with context. Same rule: read the config before you do the math.

## Capacity planning: how many users fit?

Take one 80 GB GPU serving the 8B model in BF16. (A unit footnote that will save you an argument: GPU memory sizes are binary, so an "80 GB" card has about 80 **GiB**, and `nvidia-smi` shows roughly 81,500 MiB. The math below uses decimal GB, which quietly leaves you a few percent of extra headroom.)

1. Usable memory with a 10 percent safety margin: about 72 GB.
2. Minus weights: 16 GB. Remaining: 56 GB.
3. Minus activations, CUDA graphs, runtime buffers: assume 4 GB. Remaining: about **52 GB for KV cache**.
4. At 8K context per user (1 GiB each): about **48 concurrent users**, since 52 GB is about 48.4 GiB.
5. At 32K context per user (4 GiB each): about **12 users**.
6. At 128K context per user: **3 users**, and Morgan faints.

![Figure 6.3  Where 80 GB goes, and how many users it actually buys.](fig/f06_gpu_budget.png)

Now combine with Little's Law from Chapter 3. If 200 sequences are **resident on GPUs** at once (actively prefilling or decoding, not merely queued) at 8K context, you need about 200 GiB of KV cache: at least five such GPUs (four hold only 192 sequences, and the last eight users will write reviews), before considering compute. Size for the peak, and discount for prefix sharing only if you have measured it.

> **War story**
> A team set max_model_len to 128K "to be safe" on an engine that reserved cache space per sequence based on the maximum length. Their throughput collapsed, because the engine could admit only a handful of sequences. Most users sent 2K tokens. They were reserving a stadium for a dinner party. The fix was a sensible max length, a paged allocator, and a separate long-context pool for the rare giant request.

## Shrinking the cache

| Technique | What it does | Trade-off |
|---|---|---|
| GQA / MQA | Fewer KV heads in the architecture | Chosen at training time |
| KV cache quantization (FP8, INT8) | Store keys/values at lower precision | Small quality risk; measure on long context |
| Paged allocation | Allocate in blocks, avoid reservation waste | Engine support needed (Chapter 7) |
| Prefix sharing | One copy of a shared prefix for many requests | Needs identical prefixes |
| Sliding window / local attention | Only keep the last N tokens for some layers | Architecture-dependent; loses distant context |
| Offloading | Move cold cache to CPU memory or disk | Transfer latency when you need it back |
| Smaller max context per pool | Route long requests to a dedicated pool | More operational complexity |

## Common mistakes

- Planning capacity from weights alone.
- Assuming context is free because the model "supports 128K."
- Measuring with short prompts, then shipping a document feature.
- Forgetting the cache also adds bandwidth cost per decode step (Chapter 5).

> **Try it**
> For a 70B model (80 layers, 8 KV heads) on two 80 GB GPUs with FP8 weights (70 GB total) and FP16 KV cache, how many concurrent 16K-context users fit, assuming 10 percent headroom and 6 GB of runtime overhead total? (Work it: 144 GB usable, minus 70 GB weights, minus 6 GB, leaves 68 GB; each user needs 5 GiB, about 5.4 GB, so about 12 users. Then repeat with an FP8 KV cache and watch the number double.)

