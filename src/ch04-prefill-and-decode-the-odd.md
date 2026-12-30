# Chapter 4: Prefill and Decode, the Odd Couple




> **The 10-second version**
> Prefill swallows the whole prompt at once and is usually compute-bound. Decode emits one token at a time and is usually memory-bound. Half of modern serving exists to stop these two roommates from fighting.

Dave has a theory. "Users complain the first word is slow, but after that it is fine. So the first word is the hard one. Can we just make the first word easier?"

Annoyingly, Dave is half right. The first token and the rest are genuinely different workloads, with different bottlenecks, different metrics, and different fixes. Inference engineers call them prefill and decode, and most of modern serving is about keeping them from ruining each other's day.

![Figure 4.1  Prefill versus decode on a timeline](fig/f04_prefill_decode.png)

## Prefill: one big gulp

When a request starts, the model must process every prompt token. Because all prompt tokens are known up front, the GPU processes them in parallel, as large matrix multiplications. This is exactly what GPUs love: high arithmetic intensity, compute-bound, efficient. (A tiny prompt on its own is too small a gulp to keep the math units busy.)

Prefill produces two things: the first output token, and the KV cache entries for every prompt token. Its cost grows with prompt length, linearly in the MLP and super-linearly in attention for very long contexts.

The user-facing metric is **time to first token (TTFT)**, which is queue wait plus prefill plus network.

## Decode: a thousand tiny sips

After the first token, the model generates one token per step. Each step processes only one new token per sequence, but it must read all the weights and that sequence's whole KV cache. Small math, big memory traffic. Memory-bound, as Chapter 3 calculated.

The user-facing metric is **time per output token (TPOT)**: the average gap between tokens. Each individual gap is an **inter-token latency (ITL)**, and that is where the ugly stalls hide. For comfortable reading, roughly 20 to 50 ms per token feels smooth; much slower than about 100 ms and the stream feels like a dial-up modem with stage fright.

## How they fight

In a shared batch, prefill and decode compete for the same GPU. Imagine 40 users happily streaming answers at 25 ms per token. Then someone pastes a 30,000-token document. Its prefill is one enormous chunk of compute. While it runs, every one of the 40 streaming users waits. Their smooth stream freezes for hundreds of milliseconds. This is called **prefill interference**. Sneakily, it barely moves a request's **mean** TPOT (one 500 ms stall spread over 500 tokens adds only about 1 ms per token), but it shows up loudly in the **maximum gap between tokens**. Even p99 ITL can miss it: one freeze among 499 gaps is only 0.2 percent of them. Record each stream's largest gap, then look at the distribution of those.

## The fixes

**Chunked prefill.** Split long prompts into chunks (for example, 512 or 2,048 tokens) and interleave them with decode steps. Each step does a bit of prefill and a bit of decode, so streams keep flowing. Better still, engines pack one prefill chunk and the waiting decode tokens into the **same** forward pass, so both ride on a single read of the weights. Chunking never reduces the total prefill work: the long prompt's TTFT gets slightly worse, while everyone else's stream stops freezing. Most modern engines support this.

![Figure 4.2  Chunked prefill: the big prompt learns to take turns.](fig/f04_chunked_prefill.png)

**Prefix caching.** If the prompt starts with text that was already processed (a system prompt, a shared document, earlier turns of the same conversation), reuse its KV cache instead of recomputing it. Chapter 7 covers this.

**Disaggregation.** Run prefill and decode on separate GPU pools and transfer the KV cache between them. Expensive to build, powerful at scale. Chapter 14 covers this.

**Prompt hygiene.** The cheapest token is the one you never send. Bloated system prompts, repeated tool schemas, and entire chat histories resent on every turn are a silent tax on TTFT.

## Worked example: where did the second go?

NovaChat's support bot has a 1,500-token system prompt, adds 800 tokens of retrieved documents, and the user types 60 tokens. Total prompt: 2,360 tokens. Using our napkin numbers, prefill's estimate is about 76 ms at 50 percent utilization; measured, it is 140 ms on a loaded GPU. Yet users see 1.1 s TTFT.

Priya's breakdown: 850 ms queue wait, 140 ms prefill, 110 ms network and proxy. The fix is not a faster GPU kernel. The fix is scheduling (continuous batching and admission control) plus prefix caching of the 1,500-token system prompt, which lets every cache hit skip about 64 percent of its prompt tokens.

## A toy decode loop with a KV cache

This tiny single-head example shows the essential mechanic: each step computes the newest token's key and value, appends them to the cache, and attends over everything cached so far. Nothing earlier is recomputed. (New to PyTorch? Chapter 18 is a crash course; this snippet only needs matrix multiply, `@`, and softmax.)

```python
import torch

torch.manual_seed(0)
d = 64
Wq, Wk, Wv = (torch.randn(d, d) / d**0.5 for _ in range(3))
k_cache, v_cache = [], []

def decode_step(x):
    """x: embedding of the newest token, shape [d]."""
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    k_cache.append(k)                      # this is the KV cache growing
    v_cache.append(v)
    K = torch.stack(k_cache)               # [t, d]
    V = torch.stack(v_cache)               # [t, d]
    scores = (K @ q) / d**0.5              # attend to every cached token
    weights = torch.softmax(scores, dim=0)
    return weights @ V                     # [d]

for t in range(5):
    out = decode_step(torch.randn(d))
    print(f"step {t}: cache holds {len(k_cache)} tokens, output norm {out.norm():.3f}")
```

Without the cache, step t would recompute keys and values for all t previous tokens: quadratic work for a linear job. With the cache, each step does a constant amount of projection work plus one pass over the cache. The price is memory, which is the plot of Chapter 6.

## Common mistakes

- Reporting one "latency" number. Always split TTFT and TPOT; they have different causes.
- Benchmarking with tiny prompts. A 20-token prompt tells you nothing about a product that ingests documents.
- Ignoring prefill interference. If inter-token gaps spike when long prompts arrive, you need chunked prefill or separation.

> **Try it**
> On a local server with room for a 16,000-token prompt plus its output, start 10 concurrent streams that each generate 500 tokens and record `max_gap_ms` (from the Chapter 2 script) for each. Run it again, but send one 16,000-token prompt while they stream. Then compare with chunked prefill off and on (many engines now enable it by default, so check your engine's documentation for the switch). You have just reproduced a real production incident in a safe place.
