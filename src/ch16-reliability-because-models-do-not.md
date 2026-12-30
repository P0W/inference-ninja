# Chapter 16: Reliability, Because Models Do Not Live in a Notebook




> **The 10-second version**
> Most big outages are feedback loops: retries, health checks, and rollouts amplifying a small problem. Use retry budgets, deadlines, cancellation, real readiness checks, and canary rollouts.

Friday, 5:40 PM. A new model version rolls out. Within ten minutes, error rates climb, the load balancer marks replicas unhealthy, retries triple the load on the remaining replicas, those replicas fall over too, and the whole fleet is down. The model was fine. The rollout plan, the health checks, and the retry policy were not. Kenji names this incident "The Friday Cascade" and refuses to deploy on Fridays for a year.

## Failure modes specific to inference

| Failure | Symptom | Defense |
|---|---|---|
| Out of KV memory | Preemptions, latency spikes, OOM crashes | Admission control, sane max lengths, memory headroom |
| Long-prompt storm | TPOT spikes for everyone | Chunked prefill, long-context pool, input limits |
| Cold start | New replicas are slow for minutes | Warm-up requests, preloaded weights, readiness gating |
| Model load failure | Replica never becomes ready | Readiness probes that actually run inference |
| Bad model version | Quality or format regressions | Canary rollout, automated eval gates, fast rollback |
| Retry storm | Load multiplies during an incident | Retry budgets, jittered backoff, deadlines |
| Zombie generations | GPU busy with abandoned requests | Propagate client cancellation to the engine |
| Silent quality degradation | HTTP 200, wrong answers | Output validation, sampled human review, eval canaries |

## Health checks that mean something

A **liveness** check answers "is the process alive?" A **readiness** check answers "is this replica able to serve?" For an inference server, prove readiness at startup with a tiny real generation that verifies the output is sane, and keep checking cheap things afterward (model loaded, engine responsive, memory headroom). A readiness check that only returns 200 from a web framework will happily route traffic to a replica whose model failed to load. The opposite mistake is just as bad: if readiness fails whenever a replica is merely **busy**, the load balancer ejects healthy replicas during a spike and dumps their traffic onto the others, which is a cascade with extra steps. Add hysteresis (several failures before ejecting), and handle ordinary overload with admission control and routing, not health checks.

## Retries without storms

Retries are necessary and dangerous. When a system is overloaded, retries add load exactly when it hurts most. Two defenses: **exponential backoff with jitter** (spread retries out randomly) and a **retry budget** (retries limited to a fraction of normal traffic).

```python
import random
import time

class TransientError(Exception):
    pass

class RetryBudget:
    """Retries may consume at most `ratio` of recent request volume."""

    def __init__(self, ratio=0.1, initial=10.0, cap=100.0):
        self.ratio, self.tokens, self.cap = ratio, initial, cap

    def on_request(self):
        self.tokens = min(self.cap, self.tokens + self.ratio)

    def try_spend(self):
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False

def call_with_retries(fn, budget, attempts=3, base=0.2, max_sleep=2.0):   # 1 try + up to 2 retries
    budget.on_request()
    for attempt in range(attempts):
        try:
            return fn()
        except TransientError:
            last = attempt == attempts - 1
            if last or not budget.try_spend():
                raise                                   # fail fast; do not pile on
            time.sleep(random.uniform(0, min(max_sleep, base * 2 ** attempt)))  # full jitter
```

With a 10 percent budget, retries add only about 10 percent extra load in steady state, instead of up to tripling it (three attempts per request). It gets worse when retries are layered: if the client, the gateway, and the router each make three attempts, one failing request can become 3 × 3 × 3 = 27 attempts. The red line in Figure 16.1 shows an even worse bug: every failed attempt, retries included, spawns three more on the next tick, with no limit at all. A full bucket can still spend its saved-up tokens in a short burst, so size the cap for the burst you can absorb. And note what a budget does **not** do: it limits amplification, it doesn't restore lost capacity. In Figure 16.1 the budgeted line levels off around 935 attempts per second against 800 of capacity; you still need load shedding for the excess, but you are now fighting a fire instead of an explosion.

![Figure 16.1  A retry budget turns a cascade into a mere annoyance.](fig/f16_retry_storm.png)

## Deadlines and cancellation

Every request should carry a deadline. Each hop subtracts the time it used and passes the remainder along. If the remaining time is less than the expected work, fail early. And when a client disconnects, propagate the cancellation all the way to the engine, so it frees the sequence's batch slot and KV blocks immediately.

## Rolling out a new model

1. **Offline eval gate**: the new version must pass the task suite and safety checks.
2. **Warm before serving**: load weights, run warm-up generations, populate common prefixes, before any real traffic arrives.
3. **Shadow traffic**: send a copy of real requests to the new version, compare outputs and performance, discard its responses. Shadowing is a second consumer of user data: make sure that use is authorized, redact or sample as needed, and keep shadow requests away from tools with real side effects (nobody wants the shadow model issuing a second refund).
4. **Canary**: route 1 percent, then 5 percent, then 25 percent of traffic, with automated rollback on error rate, latency, or quality-metric regressions.
5. **Keep the old version hot** until the new one has survived a full traffic peak.

![Figure 16.2  Climb the rollout stairs one step at a time.](fig/f16_rollout.png)

## Observability checklist

- Per-request: TTFT, TPOT, tokens in and out, queue time, cache hit tokens, finish reason, model version.
- Per-replica: running and waiting sequences, KV block usage, preemptions, batch size distribution, GPU memory.
- Fleet: goodput against objectives, error rates by type, cost per 1M tokens, saturation forecasts.
- Quality: sampled outputs, validation failure rates (for example, JSON parse failures), user feedback signals.

## Common mistakes

- Readiness checks that do not run the model.
- Retrying non-idempotent or very expensive requests blindly.
- Deploying a new model to all replicas at once.
- Treating HTTP 200 as success. For generative systems, a confident wrong answer is the most expensive kind of failure.

> **Try it**
> Simulate the Friday Cascade on paper: 10 replicas each handle 100 requests per second at capacity; normal load is 800, and evening traffic pushes it to 850 just as two replicas fail. Everything above the 800 of remaining capacity fails, and each failure is retried 3 times on the next second without a budget. Track the offered load for five seconds. Now cap retries at 10 percent of traffic and recompute. Which world survives?

