# Chapter 22: Hands-On Labs




> **The 10-second version**
> Six labs that turn reading into muscle memory. Each fits in an afternoon and ends with one sentence you could defend in a design review.

Reading about inference is like reading about swimming. These labs get you wet. Each one runs on a single GPU workstation or cloud instance; Labs 1 and 3 can also run on a laptop using llama.cpp and a small quantized model, and Lab 6 has a CPU-only track using the TinyLM from Chapter 18.

## Lab 1: Measure TTFT and TPOT honestly

**Goal:** build intuition for prefill versus decode.

1. Start any OpenAI-compatible server with a small instruct model.
2. Use the measure() function from Chapter 2.
3. Create prompts of roughly 100, 1,000, 4,000, and 7,500 tokens (repeat a paragraph if needed; on an 8K-context server, leave room for the output).
4. Run each 10 times after 3 warm-up requests; record p50 TTFT and p50 TPOT. Start every request with a different random number, or turn prefix caching off: otherwise the repeats hit the cache and you are timing a lookup, not a prefill.
5. Plot TTFT and TPOT against prompt length.

**Expected:** TTFT grows roughly linearly with prompt length; TPOT stays nearly flat, rising slightly at long contexts as KV reads grow.

**Stretch:** repeat while a second process runs 8 concurrent streams. Which metric degrades more?

## Lab 2: KV capacity, predicted versus measured

**Goal:** trust your napkin math, then catch it lying.

1. Read your model's config: layers, KV heads, head dimension.
2. Compute KV bytes per token and predict how many concurrent sequences of 4K tokens fit in the memory your engine reports for the cache.
3. Most engines log the number of KV blocks or cache size at startup. Compare with your prediction.
4. Send increasing numbers of concurrent 4K-token requests, all with **different** prompts, until the KV-usage metric nears 100 percent or preemptions appear. Raise the engine's limit on running sequences first: a queue can also mean the scheduler hit its cap, and a queue is not a memory meter.

**Expected:** within about 10 to 20 percent of prediction. If not, find what you forgot: block granularity, reserved memory, CUDA graphs, or a different KV precision.

## Lab 3: Find the knee

**Goal:** determine real per-replica capacity.

1. Use the Chapter 9 sweep harness with a realistic prompt set (your own; the book doesn't ship one). Warm up on different prompts than the ones you measure, and decide up front whether the prefix cache is part of workload W: the harness stamps every prompt to keep the cache cold, so to measure a warm one, remove the stamp, run the whole sweep twice, and keep only the second result, labeled warm (the first run is still filling the cache). Confirm it with the cache-hit metric, because a small cache forgets.
2. Sweep concurrency 1, 2, 4, 8, 16, 32, 64, 128.
3. Plot throughput and p99 TTFT on the same chart.
4. Choose a TTFT objective (for example, 1 second) and mark the highest concurrency where at least 99 percent of **all** requests, failures included, meet it.

**Deliverable:** one sentence. "This replica sustains N concurrent requests and X tokens per second while meeting a p99 TTFT of 1 s on workload W." That sentence is worth more than a hundred screenshots.

## Lab 4: Prefix caching, sabotage and rescue

**Goal:** see a cache hit rate move latency.

1. Build a 2,000-token system prompt.
2. Send 100 requests with the prompt unchanged, then 100 with a timestamp prepended.
3. Then 100 with the timestamp appended at the end of the **user message** (not inside the shared system prompt, or you break the cache for everything that follows it).
4. Compare mean TTFT and, if exposed, the cache hit metrics.

**Expected:** the prepended timestamp destroys the benefit; the appended one preserves it. You will never put a timestamp at the top of a prompt again.

## Lab 5: Quantization A/B with a quality gate

**Goal:** make a ship/no-ship decision like an adult.

1. Serve the same model in BF16 and in a quantized variant (FP8 or 4-bit, whatever your engine supports).
2. Build a 200-item task suite from your use case, with an automatic grader (exact match, JSON validity, or a rubric).
3. Measure quality, TTFT, TPOT, throughput, and memory for both.
4. Decide using a written rule set before you look at the results, for example: "ship if quality drops less than 1 point and throughput rises more than 25 percent."
5. Mind the statistics. On 200 pass/fail items, one percentage point is two answers. Count the four cases (both right, only baseline right, only candidate right, both wrong), and if the uncertainty is wider than your allowed drop, the verdict is "inconclusive: grow the eval," not "ship." Also check slices: an unchanged average can hide a structured-output regression.

**Expected lesson:** deciding the rule before seeing the data is the entire difference between engineering and rationalizing.

## Lab 6: Read a profile

**Goal:** connect the roofline to reality. Pick a track.

**CPU track (any laptop):** profile 50 decode steps of the Chapter 18 TinyLM with the PyTorch profiler. List the top five operators, find the matrix multiplies (`addmm`), and estimate the bytes of weights they read per step. Spot the `cat` operations from the naive KV cache, and explain why paged engines avoid them.

**GPU track (CUDA machine):**

1. Profile 50 decode steps with the PyTorch profiler or Nsight Systems.
2. List the top five kernels by time.
3. For the largest matrix multiplication, compute bytes moved (weights read) and the time it should take at peak bandwidth.
4. Compare with measured time; compute achieved bandwidth as a percentage of peak.
5. Look for gaps between kernels and any host-device copies.

**Expected (GPU track):** large decode GEMMs reaching a substantial fraction of peak bandwidth; if many tiny kernels have visible gaps, try enabling CUDA graphs (or your engine's equivalent) and measure again.

