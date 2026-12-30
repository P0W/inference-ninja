# Appendix A: The One-Page Cheat Sheet

```text
WEIGHTS        bytes = params x bytes_per_param            (8B BF16 = 16 GB)
FLOPs/TOKEN    ~ 2 x params                                (8B = 16 GFLOPs)
PREFILL TIME   ~ 2 x params x prompt_tokens / (peak x MFU) (2K tok, 8B: ~32 ms ideal, ~65 ms at 50%)
DECODE CEILING tok/s ~ bandwidth / weight_bytes (b=1)      (1 token per weight read: 3.35 TB/s / 16 GB = ~209)
KV PER TOKEN   2 x layers x kv_heads x head_dim x bytes    (8B GQA FP16 = 128 KiB)
RIDGE POINT    peak_flops / bandwidth                      (H100-class: ~295 FLOP/B)
LITTLE'S LAW   in_flight = arrival_rate x time_in_system   (50 rps x 4 s = 200)
QUEUE KNEE     mean latency ~ service / (1 - utilization)  (simple M/M/1 queue: 90% busy = 10x)
SPEC DECODE    E[tokens] = (1 - a^(k+1)) / (1 - a)         (a=0.8, k=4: 3.36)
COST           $/1M = gpu_hr / (tok_s x util x 3600) x 1e6 ($2.50, 2500, 25%: $1.11)
```

**Ten rules to tape to your monitor:**

1. Split TTFT and TPOT. Always.
2. Report percentiles. Averages hide incidents.
3. Decode is bandwidth; prefill is compute.
4. Batching is the biggest lever; continuous beats static.
5. The KV cache is the memory budget; context is not free.
6. Cache shared prefixes; keep dynamic content at the end.
7. Every optimization needs a quality check.
8. Measure goodput against objectives, not raw throughput.
9. Retries need budgets; requests need deadlines; disconnects need cancellation.
10. Profile before heroics.

