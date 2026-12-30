# Chapter 21: Case Study, the NovaChat Dinner Rush




> **The 10-second version**
> One product launch, almost every mistake in this book, minute by minute, and how the same six GPUs ended up serving nearly three times the traffic.

This chapter puts everything together in one realistic incident, minute by minute. Read it like a detective story; at each step, try to guess the next move before Priya makes it.

## The setup

NovaChat runs an 8B assistant model on 6 replicas, each one 80 GB GPU, behind a load balancer. The configuration was set during a quiet beta:

- Static batching, batch size 16.
- Contiguous KV allocation sized for max length 16K tokens (16 slots × 16K tokens × 128 KiB = 32 GiB reserved up front, whether anyone uses it or not).
- An old attention kernel that, for prefill, writes the full token-by-token score matrix to GPU memory (the thing FlashAttention avoids, Chapter 13), with no chunked prefill.
- No prefix caching. The 1,800-token system prompt is prefilled on every request.
- Retries: clients retry up to 3 times on timeout, immediately, with a 10-second timeout.
- Readiness check: returns 200 if the web server is up.
- Monitoring: average latency, request count, "GPU utilization."

A marketing campaign is scheduled for 6:00 PM. Nobody tells the inference team. This is, statistically, how most incidents begin.

## The timeline

**6:00 PM.** Traffic doubles from 20 to 40 requests per second. Average latency rises from 1.9 s to 2.6 s. Dashboards stay green; the average-latency alert threshold is 5 s.

**6:07 PM.** Traffic hits 70 requests per second. Static batches fill instantly. Requests queue behind long generations. TTFT p99, which nobody is graphing, passes 9 seconds.

**6:09 PM.** Client timeouts (10 s) begin. Each timeout triggers an immediate retry. The original request is still generating on the server, because cancellation is not propagated. Effective load: about 110 requests per second, of which about 40 are duplicates or zombies.

**6:12 PM.** A user uploads a 14,000-token document. The KV space was already reserved, but the long unchunked prefill stalls one replica's batch for over a second. That replica's queue grows; the load balancer keeps sending it traffic because it uses blind round-robin instead of queue-aware routing. (Readiness checks will join the party at 6:16.)

**6:15 PM.** A burst of 14,000-token documents arrives. The KV reservation is fine (it was paid for up front), but prefilling several of those prompts in one unchunked batch makes the old attention kernel allocate gigabytes of temporary score matrices on top of the weights and the 32 GiB reservation. (Napkin: with the 1,800-token system prompt, each prefill is about 15,800 tokens. Its scores for 32 heads in BF16 are 15,800² × 32 × 2 bytes ≈ 16 GB per layer; three at once is about 48 GB, and only about 30 GB was left after 16 GB of weights and 34 GB of reservations.) Two replicas run out of memory and crash. The other four absorb their traffic plus retries. Average latency finally crosses 5 s, and the first alert fires. Kenji's phone buzzes.

**6:16 PM.** Kenji restarts the crashed replicas. They take 4 minutes to load weights and compile. While loading, their readiness checks pass (the web server is up), so they receive traffic and fail it, which triggers more retries.

**6:21 PM.** Priya joins the call. "First question: what is the p99 TTFT, the queue depth, and the retry rate?" Nobody knows. They know the average latency, which is 6.8 seconds and describes no one.

![Figure 21.1  The dinner rush, minute by minute.](fig/f21_incident.png)

## The investigation

Priya pulls traces for 50 slow requests and builds a breakdown:

| Component | Share of TTFT for slow requests |
|---|---|
| Queue wait | 78% |
| Prefill (of which system prompt: 62%) | 14% |
| Network and proxy | 3% |
| Failed attempts before a retry succeeded | 5% |

The GPUs were not slow; the system was badly scheduled and was feeding itself duplicate work.

## The immediate mitigations (same evening)

1. **Stop the bleeding**: enable a server-side retry budget and add jittered backoff to the client config pushed via feature flag. Duplicate load drops by about 30 percent within minutes.
2. **Fix readiness**: replicas now report ready only after a real warm-up generation succeeds.
3. **Shed load intentionally**: requests that have waited more than 8 seconds in queue receive a fast "busy, retry after" response instead of timing out later.
4. **Cap input length** temporarily to 8K tokens for the free tier; route long documents to one dedicated replica, **one at a time**, so the old kernel never meets two giants at once.

By 7:05 PM, error rates are back to normal and p99 TTFT is 3.1 s: still bad, but stable.

## The real fixes (the following two weeks)

1. Switch to an engine with continuous batching and paged KV allocation.
2. Enable prefix caching and move all dynamic content after the system prompt. Measured result: 91 percent of requests reuse the cached system prompt.
3. Enable chunked prefill to protect streaming users from long prompts.
4. Propagate client disconnects so abandoned generations stop immediately.
5. Add per-request deadlines and admission control based on free KV blocks.
6. Replace average-latency alerts with p95/p99 TTFT, TPOT, queue depth, and goodput alerts.
7. Run a concurrency sweep (Chapter 9) to find the real per-replica capacity and configure autoscaling to that number.
8. Create a launch checklist that requires the inference team's sign-off for campaigns.

## The results

An illustrative replay of the same traffic shape on the same 6 GPUs, estimated with the models from Chapters 3 to 9 (NovaChat is fictional, so this is a story with careful arithmetic, not a lab measurement):

| Metric | Before | After |
|---|---|---|
| TTFT p50 | 1.4 s | 0.31 s |
| TTFT p99 | 11.2 s | 1.6 s |
| TPOT p99 | 140 ms | 48 ms |
| Sustainable requests/s at SLO | ~35 | ~95 |
| Duplicate work from retries | ~35% | <2% |
| Cost per 1M output tokens (at the SLO limit) | 1.00 (baseline) | 0.37 |

No new hardware. No new model. The same GPUs served nearly three times the traffic within objectives, because the system stopped wasting memory, stopped waiting for the wrong requests, stopped recomputing the same prompt, and stopped doing work nobody was waiting for.

![Figure 21.2  Same hardware, fewer bad decisions.](fig/f21_before_after.png)

> **The lesson**
> Most inference performance problems are not GPU problems. They are scheduling, memory, and feedback-loop problems that happen to run on GPUs.

## The postmortem questions worth stealing

- What was the first user-visible symptom, and when did we first know?
- Which metric would have shown it ten minutes earlier?
- Which mechanism amplified the problem (retries, health checks, autoscaling)?
- What work did we do that no user was waiting for?
- What did we learn about capacity that our benchmarks did not tell us?

