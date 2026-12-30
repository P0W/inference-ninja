# Chapter 7: PagedAttention and Prefix Caching, or Virtual Memory Strikes Again




> **The 10-second version**
> PagedAttention hands out KV memory in small blocks instead of reserving a stadium per request. Prefix caching computes shared prompt beginnings once. Both are close to free performance, if you don't sabotage them.

Priya inspects NovaChat's old serving stack. For every request, it reserved a contiguous KV buffer sized for the maximum allowed length, 8,192 tokens, even though the median request used 1,100. "So most of our KV memory is reserved for tokens that will never exist," she says. Dave asks if that is bad. Morgan, who has started attending these meetings voluntarily, answers for her.

## The fragmentation problem

When each sequence gets one contiguous buffer, you face two kinds of waste:

- **Internal fragmentation**: you reserve for the maximum length, but the sequence stops early. The unused tail is wasted.
- **External fragmentation**: free memory exists, but in scattered pieces too small for a new contiguous buffer.

The vLLM team measured that earlier systems wasted a large share of KV memory this way, and their answer borrowed one of computer science's greatest hits.

## PagedAttention

PagedAttention, introduced with vLLM by Kwon and colleagues, treats the KV cache like an operating system treats RAM:

- The cache is divided into fixed-size **blocks** (for example, 16 tokens each).
- Each sequence has a **block table** mapping its logical token positions to physical blocks, which can be anywhere in memory.
- Blocks are allocated on demand as the sequence grows and returned to a free pool when it finishes.
- The attention kernel reads keys and values through the block table.

Waste drops to at most one partly filled block per sequence. Freed blocks are immediately available to new requests, which means more sequences in the batch, which means (Chapter 5) more throughput.

![Figure 7.1  Contiguous versus paged KV allocation](fig/f07_paged.png)

## A toy block allocator

```python
class BlockAllocator:
    """Minimal paged KV allocator: blocks on demand, released on completion."""

    def __init__(self, num_blocks, block_size=16):
        self.block_size = block_size
        self.free = list(range(num_blocks))
        self.tables = {}     # seq_id -> list of physical block ids
        self.lengths = {}    # seq_id -> tokens stored

    def can_admit(self, prompt_tokens):
        needed = -(-prompt_tokens // self.block_size)   # ceiling division
        return needed <= len(self.free)

    def append_token(self, seq_id):
        n = self.lengths.get(seq_id, 0)
        if n % self.block_size == 0:                   # current block full
            if not self.free:
                raise MemoryError("out of KV blocks: preempt, swap, or queue")
            self.tables.setdefault(seq_id, []).append(self.free.pop())
        self.lengths[seq_id] = n + 1

    def release(self, seq_id):
        self.free.extend(self.tables.pop(seq_id, []))
        self.lengths.pop(seq_id, None)

alloc = BlockAllocator(num_blocks=8)
for _ in range(40):
    alloc.append_token("A")
print("A uses blocks", alloc.tables["A"], "| free:", len(alloc.free))
alloc.release("A")
print("after release, free:", len(alloc.free))
```

```text
A uses blocks [7, 6, 5] | free: 5
after release, free: 8
```

Forty tokens at 16 per block need three blocks; the third is half empty. That half block is the only waste. Real engines add reference counts (so blocks can be shared), copy-on-write, preemption policies, and very careful GPU kernels, but the core idea fits on one page.

## What happens when blocks run out

Eventually the pool is empty and a running sequence needs a new block. The scheduler has options:

- **Queue new requests** rather than admitting them. Cheapest, and the reason admission control matters.
- **Preempt** a running sequence: free its blocks, and later either recompute its cache from the tokens so far, or restore it from CPU memory if it was swapped out.
- **Fail** the request. Least kind, occasionally necessary.

Preemption is visible in metrics as sudden latency spikes for unlucky requests. If you see many preemptions, you are over-admitting: memory pressure is too high for your traffic shape.

## Prefix caching

Many requests begin with identical text: the same system prompt, the same tool definitions, the same few-shot examples, or the earlier turns of one conversation. Their KV entries for that prefix are identical too, as long as the model version, LoRA adapter, and positions also match. **Prefix caching** stores those blocks and reuses them, so the shared prefix is prefilled once instead of once per request. Block-based engines usually reuse only **full** blocks, and multi-tenant services should keep tenants in separate cache namespaces where privacy policy requires it.

With paged blocks, sharing is natural: two sequences' block tables can point at the same physical blocks, with a reference count. SGLang popularized a radix-tree variant (RadixAttention) that finds the longest cached prefix efficiently across many requests.

![Figure 7.2  Shared prefixes are computed once and reused by everyone below them.](fig/f07_prefix_tree.png)

## Worked example: the system prompt tax

NovaChat's assistant uses a 1,500-token system prompt and serves 1,000 requests per minute.

- Without prefix caching: 1.5 million prefill tokens per minute spent on the identical system prompt.
- At roughly 16 GFLOPs per token, that is 24 PFLOPs per minute of identical work, about 400 TFLOPs per second, which is a large fraction of a GPU's realistic sustained compute, burned to re-read the same instructions.
- With prefix caching and a high hit rate: that work nearly disappears, and every hit skips the prefill of nearly all 1,500 tokens. The new tokens still read the cached ones, so measure the TTFT win instead of promising it to Dave.

## Making prefix caching actually hit

Caches only help if prefixes are byte-for-byte identical in token terms. Common ways teams accidentally sabotage their own cache:

- Putting a timestamp or request ID at the top of the system prompt.
- Reordering tool definitions between requests.
- Inserting user-specific data before the shared instructions instead of after.
- Routing each turn of a conversation to a different replica, so the replica with the cached history never sees the next turn. Use cache-aware or session-affine routing.

![Figure 7.3  Anything that changes per request belongs at the END of the prompt.](fig/f07_prefix_sabotage.png)

> **Reality check**
> Prefix caching does not change the model's output for the same input; it skips recomputing identical work. That makes it one of the rare optimizations with essentially no quality risk. Turn it on, structure prompts so it hits, and measure the hit rate.

## Common mistakes

- Enabling prefix caching and never checking the hit rate.
- Dynamic content at the start of prompts.
- Assuming paging reduces total cache needed. It reduces waste, not the cost of tokens that really exist.

> **Try it**
> Start a server with prefix caching enabled (for vLLM, check the --enable-prefix-caching option for your version). Send 50 requests sharing a 2,000-token prefix, then 50 with a random first line. Compare mean TTFT. Then move the random line to the end of the prompt and watch the cache come back to life.

