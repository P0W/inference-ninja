# Chapter 9: Benchmarking Without Lying to Yourself




> **The 10-second version**
> Measure TTFT and TPOT as percentiles, with realistic prompts, open-loop traffic, warm-up, and a quality check. Optimize goodput, the requests that met their target, not the requests you merely touched.

Dave posts a screenshot in the team channel: "New engine is 4x faster!!" The screenshot shows a benchmark with one request, a 12-token prompt, max_tokens set to 16, run once, on a GPU nobody else was using. Priya replies with a single emoji. It is not a party emoji.

Benchmarks are the most persuasive and least trustworthy artifacts in engineering. This chapter is about building ones that deserve to be believed.

## The metrics that matter

| Metric | Definition | Who cares |
|---|---|---|
| TTFT | Request sent → first token received (in practice: first visible text) | Users of interactive apps |
| TPOT / ITL | Average (or distribution of) time between output tokens | Users reading a stream |
| E2E latency | Request sent → last token received | API callers, agents, batch jobs |
| Throughput | Output tokens per second across all requests | Capacity planners, Morgan |
| Request rate | Completed requests per second | Capacity planners |
| Goodput | Requests per second that **met their latency objectives** | Anyone who wants the truth |
| Cost per 1M tokens | Total serving cost × 1,000,000 ÷ output tokens delivered | Morgan, with feelings |
| Error / timeout rate | Failed or abandoned requests | Kenji |

**Goodput** deserves a spotlight. A system that serves 100 requests per second where 40 of them miss the TTFT objective has a goodput of 60, not 100. Raw throughput rewards overloading the system; goodput punishes it. Optimize goodput.

## Percentiles, not averages

If 98 requests take 200 ms and 2 take 20 seconds, the average is about 600 ms, a number that describes nobody's experience. Report p50 (typical), p90 or p95 (bad day), and p99 (worst common experience). For interactive products, p99 TTFT is often the number that matches complaints.

![Figure 9.1  Averages hide incidents; percentiles find them.](fig/f09_percentiles.png)

## The seven ways benchmarks lie

1. **Unrealistic prompts.** Tiny prompts hide prefill cost. Use your real prompt-length distribution, or a public dataset with a similar shape.
2. **Unrealistic outputs.** Forcing max_tokens=16 hides decode. Use realistic output lengths, and know whether the benchmark ignores end-of-sequence tokens.
3. **No warm-up.** The first requests pay for compilation, memory pool growth, and cache population. Discard a warm-up phase.
4. **Closed-loop only.** A fixed number of concurrent clients each waiting for a response before sending the next one self-throttles: when the server slows, load drops. Real users arrive independently. Also test an **open-loop** arrival rate (for example, Poisson arrivals at N requests per second).
5. **Single run.** Run several times and report variance. If two configurations differ by less than run-to-run noise, they do not differ.
6. **Cache flattery.** Identical prompts make prefix caching look miraculous. Match your real cache hit rate, not the best possible one.
7. **Quality ignored.** A faster configuration that produces worse answers is not faster; it is different. Pair every performance benchmark with a quality check.

![Figure 9.2  Closed-loop load is polite. Real traffic is not.](fig/f09_open_closed.png)

## A concurrency-sweep harness

This harness runs a prompt set at several concurrency levels and reports TTFT percentiles, real token throughput, failures, and goodput. It works against any OpenAI-compatible endpoint. Two design choices matter: failures are **counted**, not allowed to crash the sweep (or worse, sneak in as "fast" results), and the SDK's automatic retries are **off**, so you measure single attempts.

```python
import asyncio, math, random, time
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="unused", max_retries=0)
MODEL = "meta-llama/Llama-3.1-8B-Instruct"

def pct(xs, q):
    """Nearest-rank percentile; None for an empty list."""
    xs = sorted(xs)
    return xs[math.ceil(q * len(xs)) - 1] if xs else None

async def one(prompt, max_tokens, timeout=60):
    t0 = time.perf_counter()
    first = tokens = finish = None
    try:
        async with asyncio.timeout(timeout):  # total deadline (Python 3.11+); the SDK's timeout only limits silence
            stream = await client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, stream=True,
                stream_options={"include_usage": True})
            async for chunk in stream:
                if chunk.usage is not None:
                    tokens = chunk.usage.completion_tokens
                if chunk.choices:
                    finish = chunk.choices[0].finish_reason or finish
                    if chunk.choices[0].delta.content and first is None:
                        first = time.perf_counter()
    except Exception as e:                    # timeouts, 429s, disconnects: count them, don't crash
        return {"ok": False, "error": type(e).__name__}
    end = time.perf_counter()
    if first is None:
        return {"ok": False, "error": "empty"}
    if finish not in ("stop", "length"):      # the stream ended, but the answer didn't
        return {"ok": False, "error": f"finish={finish}"}
    return {"ok": True, "ttft": first - t0, "e2e": end - t0, "tokens": tokens}

async def sweep(prompts, levels=(1, 4, 16, 64), max_tokens=256, slo_ttft=1.0):
    run = f"{time.time_ns():x}"                  # new stamp per run, so reruns start cold too
    for i in range(20):                         # warm-up, discarded
        await one(f"[{run}-warm-{i}] " + prompts[i % len(prompts)], max_tokens)
    for c in levels:
        n = max(len(prompts), 8 * c)            # enough requests that most of the run is AT concurrency c
        batch = [f"[{run}-{c}-{i}] " + prompts[i % len(prompts)] for i in range(n)]   # no two requests alike
        sem = asyncio.Semaphore(c)
        async def guarded(p):
            async with sem:
                return await one(p, max_tokens)
        t0 = time.perf_counter()
        rs = await asyncio.gather(*(guarded(p) for p in batch))
        wall = time.perf_counter() - t0
        ok = [r for r in rs if r["ok"]]
        ttft = [r["ttft"] for r in ok]
        on_time = sum(1 for r in ok if r["ttft"] <= slo_ttft)
        p50, p99 = pct(ttft, 0.5), pct(ttft, 0.99)      # successful requests only
        toks = [r["tokens"] for r in ok]
        tps = sum(toks) / wall if None not in toks else float("nan")   # no usage data means unknown, not zero
        met = on_time >= 0.99 * len(rs)                 # failures stay in the denominator
        print(f"c={c:3d} | ok {len(ok)}/{len(rs)}"
              f" | TTFT p50 {p50 * 1e3 if p50 else float('nan'):6.0f} ms"
              f"  p99 {p99 * 1e3 if p99 else float('nan'):6.0f} ms"
              f" | {tps:7.0f} tok/s"
              f" | on-time {on_time}/{len(rs)} {'PASS' if met else 'FAIL'} | goodput {on_time / wall:5.2f} req/s")

random.seed(0)
topics = ["GPU memory", "refund policy", "KV cache", "batching", "quantization", "a haiku about latency"]
prompts = [f"Request {i}: explain {random.choice(topics)} in {random.choice([2, 5, 10])} sentences. "
           + "Background: " + "lorem ipsum " * random.choice([10, 100, 400])
           for i in range(200)]   # varied lengths; sweep() stamps each one so prefix caching can't flatter you
asyncio.run(sweep(prompts))
```

Replace the synthetic prompts with a sample of your real traffic as soon as you can. The stamp at the front of each prompt keeps the prefix cache cold, even when prompts repeat. If your real traffic shares prefixes, that is too pessimistic: put the stamp after the shared part, and label which curve you measured.

> **Reality check**
> Serving engines usually ship their own benchmark tools (for example, vLLM includes a serving benchmark that supports datasets, request rates, and percentile reporting). Use them; they handle many subtleties. Still write a small harness of your own once, because it teaches you exactly what is being measured.

## Reading a sweep

A typical result has this shape: as concurrency rises, throughput climbs and then flattens, while p99 TTFT stays low and then shoots up. The right operating point is the **highest load at which you still meet the objective**: if the SLO is "p99 TTFT under 1 second," at least 99 percent of requests must be on time. That means 99 percent of **all** requests, failures included: a server that rejects most of its traffic can have a gorgeous p99 on the survivors. Pick that point, then leave headroom for bursts. Careful: this is usually **below** the load where raw goodput peaks, because goodput can keep rising for a while even as more and more users miss the target. Write the number down. That is the capacity of one replica, and it is the number autoscaling should target.

![Figure 9.3  Throughput keeps climbing past the knee; goodput tells the truth.](fig/f09_goodput.png)

## What to record with every run

```text
date / commit       : 2026-12-10 / a41c9e2
hardware            : 1x H100 80GB SXM, driver 550.x, CUDA 12.x
engine / version    : <engine> <version>, flags: --max-model-len 8192 ...
model / precision   : 8B instruct, BF16 weights, FP16 KV cache
workload            : 200 prompts, input p50/p95 = 1.1K/3.8K tok, output p50/p95 = 220/610 tok
arrival             : closed loop, concurrency 1/4/16/64; warm-up 20 requests discarded
results             : (table)
quality check       : 300-item eval, score 0.812 (baseline 0.815)
```

If someone cannot reproduce your benchmark from this card, it is an anecdote with a chart.

## Common mistakes

- Comparing engines with different default settings (max length, cache fraction, batch limits) and calling it an engine comparison.
- Benchmarking from a laptop over Wi-Fi and measuring the café's network.
- Reporting tokens per second without saying whether that is per stream or aggregate.

> **Try it**
> Run the sweep at concurrency 1, 4, 16, 64, and 128. Plot p99 TTFT against throughput. Mark your latency objective as a horizontal line. Where does the curve cross it? Now check the PASS column: your capacity is the highest tested load where 99 percent of **all** requests finish successfully and get their first token on time. The rejects don't get to disappear from the chart.

