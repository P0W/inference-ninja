# Chapter 17: Cost Engineering, the Ghost in the GPU




> **The 10-second version**
> Cost per token depends on utilization as much as on hardware. Kill idle capacity and waste, shrink oversized prompts and models, and route easy requests to cheaper models.

Morgan's quarterly review contains a slide titled "Where did the money go?" It has a pie chart with one slice. The slice says "GPUs." Priya volunteers to add more slices.

## The basic formula

Cost per 1M output tokens = GPU cost per hour ÷ (output tokens per second per GPU at full load × utilization × 3,600) × 1,000,000

Here "utilization" means the fraction of that full-load throughput you actually realize over the period, not the "GPU utilization" number from `nvidia-smi`. For after-the-fact accounting, the simplest honest version is: total cost in a period × 1,000,000 ÷ output tokens actually delivered in that period.

```python
def cost_per_million(gpu_hour, tok_per_s, util):
    return gpu_hour / (tok_per_s * util * 3600) * 1e6

for u in (1.0, 0.6, 0.25):
    print(f"utilization {u:4.0%}: ${cost_per_million(2.50, 2500, u):.2f} per 1M output tokens")
```

```text
utilization 100%: $0.28 per 1M output tokens
utilization  60%: $0.46 per 1M output tokens
utilization  25%: $1.11 per 1M output tokens
```

The same hardware, the same engine, the same model: a 4x difference in unit cost, purely from utilization. Idle GPUs are not free. Their cost is simply spread over the tokens you did produce.

![Figure 17.1  Utilization drives cost per token](fig/f17_cost.png)

## Where the money really goes

- **Idle capacity**: provisioning for peak traffic and paying for it at 3 AM.
- **Waste inside busy GPUs**: static batching gaps, reservation-based KV waste, recomputing shared prefixes.
- **Oversized models**: using the largest model for requests a small one handles fine.
- **Oversized prompts**: resending long histories and tool schemas on every turn.
- **Retries and abandoned generations**: tokens generated for nobody.
- **Over-precision**: BF16 where FP8 meets the quality bar.

## Routing and cascades

Not every request needs the biggest model. A **router** sends each request to an appropriate model; a **cascade** starts small and escalates when needed.

```python
def route(req):
    if req.input_tokens > 16_000:
        return "long-context-pool"
    if req.task in {"classify", "extract", "short_answer"}:
        return "small-8b"
    return "large-70b"

def cascade(req, small, large, verifier):
    draft = small.generate(req)
    if verifier.accepts(req, draft):      # schema check, confidence, or a grader model
        return draft
    return large.generate(req)            # escalate the hard cases
```

## Worked example: the cascade bet

Suppose the small model costs one fifth as much per request as the large model, and handles 70 percent of requests acceptably. Everything goes to the small model first; 30 percent escalate and pay for both.

Cost relative to "everything on the large model" = 1.0 × 0.2 (everyone tries small) + 0.3 × 1.0 (escalations) = **0.5**

Half the cost, provided that the verifier is reliable, nearly free, and the added latency for escalated requests is acceptable. (A grader model runs on **every** request, so add its cost to the bill: at a tenth of the large model's price, 0.5 becomes 0.6.) If the small model only succeeds 30 percent of the time, cost becomes 0.2 + 0.7 = 0.9, and latency is worse for most users. Cascades reward accurate routing and punish optimism.

![Figure 17.2  The cascade bet, with arithmetic.](fig/f17_cascade.png)

## The cost dashboard

| Panel | Why |
|---|---|
| Cost per 1M output tokens, by model and route | The headline unit cost |
| Cost per successful task | Catches cheap-but-useless configurations |
| GPU utilization and goodput over 24 hours | Shows idle capacity and the shape of demand |
| Prefix cache hit rate | Wasted prefill shows up here first |
| Average prompt tokens per request, trended | Prompt bloat creeps in silently |
| Retry and cancellation rates | Tokens paid for and never delivered |
| Escalation rate for cascades | Routing quality over time |

## Common mistakes

- Optimizing cost per token while cost per successful task gets worse.
- Ignoring utilization; buying faster GPUs that sit idle.
- Hiding prompt growth: the system prompt doubles over six months, one helpful paragraph at a time.

> **Try it**
> Your service runs 12 GPUs at $2.50 per hour around the clock. Daytime traffic needs 12; overnight (10 hours) needs 3. What do you save per month by autoscaling down at night, assuming perfect scaling? Now add 10 minutes of warm-up per scale-up event and recompute. (Answer to the first part: 9 GPUs × 10 hours × $2.50 × 30 days = $6,750 per month.)
