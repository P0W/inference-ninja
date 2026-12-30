# Chapter 23: The Roadmap and the Interview




> **The 10-second version**
> A skills map, a 30/60/90-day plan, and interview questions with model answers. The goal isn't to sound smart; it's to have measured something and know why it happened.

You now know more about inference than many people who talk about it confidently. This chapter turns that into a plan and a performance.

## The skills map

| Layer | Must know | Good to know | Deep specialty |
|---|---|---|---|
| Model math | Tokens, attention, KV cache, FLOPs and bytes per token | GQA, MLA, MoE, positional encodings | Architecture co-design for inference |
| Hardware | Memory hierarchy, roofline, bandwidth vs compute | Interconnects, NVLink, PCIe | Kernel-level tuning per GPU generation |
| Engines | One engine deeply; continuous batching; paging | Two or three engines; their trade-offs | Contributing to an engine |
| Optimization | Quantization basics, prefix caching, chunked prefill | Speculative decoding, FP8, KV quantization | Custom kernels, Triton, CUDA |
| Systems | Benchmarking, percentiles, Little's Law, queues | Autoscaling, routing, multi-tenant fairness, reasoning-model token budgets | Disaggregated serving, global scheduling |
| Operations | Health checks, retries, deadlines, rollouts | Canary analysis, eval gates | Capacity planning at fleet scale |
| Economics | Cost per 1M tokens, utilization | Cascades, routing ROI | Hardware procurement strategy |

## The 30/60/90-day plan

**Days 1 to 30: foundations and first measurements.**

- Learn the six formulas in Chapter 3 until you can do them without notes.
- Serve a small model locally with one engine. Complete Labs 1 and 2.
- Read the PagedAttention and FlashAttention papers' introductions and figures.
- Write your first benchmark card (Chapter 9).

**Days 31 to 60: systems.**

- Complete Labs 3 and 4. Find the knee for one replica.
- Learn continuous batching and scheduler knobs by changing them one at a time.
- Instrument a request end to end with a trace card.
- Run Lab 5 and write a quantization decision memo.

**Days 61 to 90: specialization and proof.**

- Pick a direction: data-center serving, on-device inference, or kernels.
- Complete Lab 6 and one deeper project in your direction (for example, a Triton kernel, a disaggregation prototype, or an on-device provider comparison).
- Contribute something public: a benchmark write-up, a documentation fix, or a small bug fix in an open-source engine.
- Produce one portfolio piece: "I changed X, measured Y, and here is why Z happened, including what did not work."

![Figure 23.1  Your 90-day path. It is not straight. Nobody's is.](fig/f23_roadmap.png)

## Interview questions with model answers

**"What happens between sending a prompt and seeing the first token?"**

Gateway and auth, routing, tokenization, queueing, scheduling, prefill (which computes the KV cache for the whole prompt and the first token), then detokenization and streaming. TTFT is mostly queue wait plus prefill. Then mention how you would measure each hop. Bonus points for mentioning proxy buffering.

**"Why is decode memory-bound?"**

Each decode step produces one token per sequence but must read all model weights from HBM (for a dense model; an MoE reads the experts it picked). At batch 1 that is about 2 FLOPs per 2 bytes, an arithmetic intensity near 1, while the GPU's ridge point is in the hundreds. Batching raises intensity because one weight read serves many sequences.

**"How big is the KV cache for model M at context N?"**

First ask what kind of attention M uses; MLA and sliding windows change the answer. For ordinary full attention, write the formula: 2 × layers × KV heads × head dimension × bytes per element × tokens. Then compute it out loud. Then mention GQA, KV quantization, and paging as levers.

**"Static versus continuous batching?"**

Static waits for the whole batch to finish; continuous refills slots every step. Continuous dramatically improves utilization and tail latency when output lengths vary, which they always do.

**"How would you decide whether to ship a quantized model?"**

Define quality and performance acceptance criteria up front, run a task-shaped eval suite including structured outputs and long context, measure performance at the real operating point, review samples, canary, and keep a rollback path.

**"Design a service for a 70B model, 500 concurrent users, p99 TTFT under 2 seconds."**

A strong structure: clarify prompt and output length distributions; compute weight and KV memory; pick precision and TP size per replica; estimate per-replica capacity from a concurrency sweep; size replicas with headroom; add prefix caching, chunked prefill, admission control, and autoscaling; define metrics and alerts; discuss failure modes and rollout. Say "I would measure before committing" at least once, and mean it.

## Red flags interviewers notice

- Quoting peak FLOPs to explain decode speed.
- Reporting averages only.
- Proposing a bigger GPU as the first fix.
- No mention of quality when discussing optimizations.
- No mention of what happens under overload.

## Green flags interviewers love

- Back-of-envelope math done confidently, with units.
- Separating TTFT and TPOT.
- Mentioning goodput and objectives instead of raw throughput.
- Describing a real measurement you made, including one that surprised you.

