# Chapter 12: Speculative Decoding, Hiring an Intern to Guess Ahead




> **The 10-second version**
> A small draft model guesses several tokens; the big model checks them all in one pass. A big win when the guesses are usually right, an expensive hobby when they aren't.

Decode is slow because each token needs a full pass over the weights, and tokens are generated one at a time. Speculative decoding asks a cheeky question: what if a cheap model guesses several tokens ahead, and the expensive model checks them all at once?

## How it works

1. A small, fast **draft** mechanism proposes k tokens.
2. The large **target** model processes all k proposals in a single forward pass (like a tiny prefill), which costs about as much memory traffic as generating one token.
3. Proposals are checked from left to right. With greedy decoding, the rule is simple: keep each draft token that matches what the target would have picked; at the first mismatch, use the target's token instead and throw away the rest. With sampling, the rule is a little fancier (Leviathan et al.; Chen et al.): accept a draft token x with probability min(1, p(x) / q(x)), where p is the target's distribution and q the draft's; on a rejection, sample a replacement from the leftover probability, max(p − q, 0), renormalized, and stop the round.
4. If all k drafts are accepted, the target's same pass also gives you one **bonus** token for free, which is why a round can yield up to k + 1 tokens.
5. With that acceptance rule, the output distribution is exactly the target model's. Speed changes; quality does not.

The draft can be a smaller model from the same family, extra prediction heads on the target model (Medusa-style), a feature-level draft like EAGLE, or even n-gram lookup from the prompt (great for code editing and document rewriting, where the output repeats the input).

![Figure 12.1  A greedy example: the intern drafts, the boss verifies, several tokens land per big pass.](fig/f12_spec_flow.png)

## The math of the bet

If each draft token is accepted with probability α (independently, as a simplification), the expected number of tokens produced per target pass with k draft tokens is:

expected tokens = (1 − α^(k+1)) ÷ (1 − α)

The draft is not free. If one draft token costs c relative to a target step, a speculation round costs (k × c + 1) target-step equivalents.

```python
def expected_tokens(alpha, k):
    if alpha >= 1:                  # every draft accepted, plus the bonus token
        return k + 1
    return (1 - alpha ** (k + 1)) / (1 - alpha)

def speedup(alpha, k, c=0.05):
    return expected_tokens(alpha, k) / (k * c + 1)

for a in (0.5, 0.7, 0.8, 0.9):
    row = "  ".join(f"k={k}: {expected_tokens(a, k):.2f} tok, {speedup(a, k):.2f}x"
                    for k in (2, 4, 8))
    print(f"alpha={a}: {row}")
```

```text
alpha=0.5: k=2: 1.75 tok, 1.59x  k=4: 1.94 tok, 1.61x  k=8: 2.00 tok, 1.43x
alpha=0.7: k=2: 2.19 tok, 1.99x  k=4: 2.77 tok, 2.31x  k=8: 3.20 tok, 2.28x
alpha=0.8: k=2: 2.44 tok, 2.22x  k=4: 3.36 tok, 2.80x  k=8: 4.33 tok, 3.09x
alpha=0.9: k=2: 2.71 tok, 2.46x  k=4: 4.10 tok, 3.41x  k=8: 6.13 tok, 4.38x
```

![Figure 12.2  Speculative decoding speedup versus acceptance rate](fig/f12_specdec.png)

Two lessons jump out. First, acceptance rate is everything: at α = 0.9 speculation is spectacular; at α = 0.5, long drafts are mostly wasted. Second, longer drafts only pay off when acceptance is high. At α = 0.5, going from k = 4 to k = 8 makes things **slower**.

> **Reality check**
> These are idealized numbers: they assume the verification pass costs the same as one normal decode step and that acceptances are independent. In real systems, verification of k tokens costs a bit more, acceptance varies by content (boilerplate is easy to guess; creative writing is not), and speculation competes with batching for GPU time.

## When it helps and when it hurts

Helps most:

- Low-to-moderate batch sizes, where decode is badly memory-bound and there is spare compute to verify drafts.
- Predictable outputs: code, structured data, summaries that quote the source, translation of formulaic text.
- Latency-critical single-user paths.

Helps less, or hurts:

- Very large batches: the GPU is already busy, so extra verification work competes with other users.
- Highly creative, high-temperature sampling: acceptance drops.
- Memory-tight deployments: the draft model needs memory and possibly its own KV cache.

## How to evaluate it

Measure acceptance rate on **your** traffic, per task type. Measure TPOT and throughput at your real concurrency, not at batch 1. Confirm output equivalence on a sample (for greedy decoding, outputs should match except for the occasional near-tie flipped by floating-point rounding; frequent mismatches are a bug, not a personality). Then decide per traffic class; many teams enable speculation for latency-sensitive routes and disable it for bulk batch jobs.

## Common mistakes

- Benchmarking at batch 1, shipping at batch 64.
- Choosing a draft model with a different tokenizer, which breaks or complicates verification.
- Ignoring the draft model's memory footprint in capacity planning.

> **Try it**
> Using the formula, find the best k for α = 0.6 and c = 0.1. Then ask: if verifying k tokens actually costs 1 + 0.05k target steps instead of 1, how does the best k change? (Hint: it shrinks. Overheads always punish ambition.)
