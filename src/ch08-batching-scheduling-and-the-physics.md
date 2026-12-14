# Chapter 8: Batching, Scheduling, and the Physics of Queues




> **The 10-second version**
> Continuous batching refills GPU slots every step instead of waiting for the slowest request. Operate below the latency knee, and when overloaded, say no quickly instead of timing out slowly.

The 2 AM incident from Chapter 2 had a root cause: static batching with a fixed batch size. Priya replaces it. TTFT p99 drops from 12 seconds to 1.4 seconds on the same hardware. Dave asks what new GPUs she bought. She bought none. She bought a better scheduler.

## Static batching

Static batching collects a group of requests, runs them together until **all** of them finish, then starts the next group. It is simple and it wastes enormous capacity, because generation lengths vary wildly. A batch containing a 20-token answer and a 2,000-token essay keeps the short answer's slot occupied (doing nothing) until the essay ends. Meanwhile new requests wait outside.

## Continuous batching

Continuous batching (also called iteration-level scheduling, from the Orca paper, or in-flight batching in some vendor docs) re-forms the batch **every decode step**. When a sequence finishes, its slot is immediately given to a waiting request. The GPU stays full; short requests leave early; long ones keep going.

![Figure 8.1  Static versus continuous batching](fig/f08_batching.png)

## Simulating the difference

This simulation sends 64 requests with mixed output lengths (20, 50, or 400 tokens) through 8 slots, using each policy. Time is measured in decode steps.

```python
import math
import random

random.seed(7)
reqs = [random.choice([20, 50, 400]) for _ in range(64)]   # output lengths

def p95(xs):
    """Nearest-rank p95: the smallest value with at least 95% of samples at or below it."""
    return sorted(xs)[math.ceil(0.95 * len(xs)) - 1]

def static(reqs, slots):
    t, lat = 0, []
    for i in range(0, len(reqs), slots):
        batch = reqs[i:i + slots]
        lat += [t + r for r in batch]         # each finishes at its own length...
        t += max(batch)                       # ...but the next batch waits for the longest
    return t, sum(lat) / len(lat), p95(lat)

def continuous(reqs, slots):
    queue, running, t, lat = list(reqs), [], 0, []
    while queue or running:
        while queue and len(running) < slots:  # refill free slots every step
            running.append(queue.pop(0))
        t += 1
        running = [r - 1 for r in running]
        lat += [t for r in running if r == 0]
        running = [r for r in running if r > 0]
    return t, sum(lat) / len(lat), p95(lat)

for name, fn in [("static", static), ("continuous", continuous)]:
    total, mean, tail = fn(reqs, 8)
    useful = sum(reqs) / (total * 8)
    print(f"{name:10s} total {total:5d} steps | mean latency {mean:7.1f}"
          f" | p95 {tail:5d} | slot utilization {useful:.0%}")
```

```text
static     total  3200 steps | mean latency  1568.1 | p95  3200 | slot utilization 42%
continuous total  1500 steps | mean latency   595.5 | p95  1380 | slot utilization 90%
```

Same requests, same hardware. Continuous batching finishes the workload in **less than half the time**, cuts **mean latency by 62 percent**, and cuts the p95 by 57 percent, simply by not letting slots sit idle. Static batching wasted 58 percent of the GPU's slot-time on sequences that had already finished.

## The latency-throughput knee

Throughput rises as you add load, until it does not. Past a certain utilization, requests mostly wait for each other, and latency climbs steeply. Queueing theory gives the shape: for a simple queue, latency is roughly service time divided by (1 − utilization). At 50 percent utilization, latency doubles; at 90 percent, it is 10x.

![Figure 8.2  The latency-throughput knee](fig/f08_knee.png)

Real LLM servers are more complicated (batching makes service time depend on load), but the lesson holds: **choose an operating point below the knee**, and define it with your latency objective, not with peak throughput.

![Figure 8.3  Little's Law: latency is capacity.](fig/f08_littles_law.png)

## Scheduler knobs you will meet

| Knob | What it controls | If too low | If too high |
|---|---|---|---|
| Max concurrent sequences | How many requests share a step | Idle GPU, low throughput | Memory pressure, preemption, high TPOT |
| Max batched tokens per step | Prefill + decode tokens per step | Slow prefill | Long steps, TPOT spikes |
| Chunked prefill size | Max prefill tokens per step per request | Slow TTFT for long prompts | Prefill interference |
| GPU memory fraction for cache | How much HBM the engine claims | Fewer concurrent users | Out-of-memory from other allocations |
| Max model length | Longest allowed context | Rejected long requests | Admission limits, wasted reservations |
| Queue timeout / deadline | When to give up on waiting requests | Rejects under small bursts | Serves requests nobody is waiting for |

## Admission control and load shedding

A scheduler that admits everyone is not generous; it is reckless. When load exceeds capacity, something must give. Options, from kindest to harshest:

1. Route to another replica or region with spare capacity.
2. Degrade gracefully: smaller model, shorter max_tokens, disable expensive features.
3. Queue with a deadline, and tell the client how long to wait.
4. Reject quickly with a clear retry-after signal.

![Figure 8.4  How to say no, from kindest to harshest.](fig/f08_admission_ladder.png)

Rejecting a request in 5 ms is better than accepting it and timing out after 30 seconds, because the timed-out request consumed capacity that could have served someone else.

## Fairness

Continuous batching optimizes throughput, not fairness. A flood of requests from one tenant can starve others. Production schedulers add priority classes (interactive versus batch), per-tenant limits, and sometimes token-based fair queueing, where tenants are charged by tokens processed rather than requests sent.

## Common mistakes

- Tuning for peak throughput, then wondering why latency is terrible.
- One giant queue for interactive chat and offline batch jobs.
- No deadlines: the server faithfully serves requests whose clients gave up long ago.
- Reading only averages; the queue lives in the tail.

> **Try it**
> Modify the simulation so 5 percent of requests have length 4,000. Compare static and continuous again. Then add a rule to continuous batching that reserves 2 of the 8 slots for requests with length 50 or less. What happens to the short requests' p95, and what does it cost the long ones? Congratulations, you have invented priority scheduling.
