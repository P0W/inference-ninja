# Chapter 19: Hallucinations, or Confidently Wrong at Scale




> **The 10-second version**
> Models hallucinate because fluent text is all they know how to produce. You can't remove that, but you control what the model sees, how it picks tokens, and what gets verified before it ships.

A customer asks NovaChat's support bot about the refund policy. The bot replies, warmly and with perfect grammar, that refunds can be requested by fax within 90 days. NovaChat does not own a fax machine. The policy is 14 days. Dave asks Priya to "turn off the hallucinations." Priya explains, gently, that there is no such switch, but there are about ten dials.

## What a hallucination actually is

A language model does not look things up. It predicts the next token from patterns it learned. When the patterns are strong and correct, the output is correct. When they are weak, missing, or contradicted by the prompt, the model still produces fluent text, because **fluent text is the only thing it knows how to produce**. A hallucination is fluent text that is not supported by facts or by the provided context.

The model is not lying. Lying requires knowing the truth. It is more like an extremely well-read improv performer who has never once said "I don't know" on stage.

![Figure 19.1  Where hallucinations come from](fig/f19_causes.png)

## Your column: what the serving stack controls

Inference engineers cannot teach a model facts. They can control **what it sees**, **how it picks tokens**, and **what gets shipped**. That third column in the figure is yours.

## Logits, softmax, and temperature

At each step, the model outputs a score (a **logit**) for every token in its vocabulary. Softmax turns scores into probabilities. **Temperature** divides the logits before softmax: low temperature sharpens the distribution toward the top choice; high temperature flattens it.

```python
import numpy as np

tokens = ["Canberra", "Sydney", "Melbourne", "Auckland", "banana"]
logits = np.array([5.0, 3.6, 2.4, 1.0, -2.0])     # "The capital of Australia is ..."

def softmax_t(z, T):
    if T <= 0:
        raise ValueError("T must be > 0; APIs treat temperature=0 as plain argmax (greedy)")
    z = z / T
    e = np.exp(z - z.max())
    return e / e.sum()

for T in (0.2, 0.7, 1.0, 1.5, 2.0):
    p = softmax_t(logits, T)
    print(f"T={T:3.1f}: " + "  ".join(f"{t}={x:.3f}" for t, x in zip(tokens, p))
          + f" | P(wrong)={1 - p[0]:.3f}")
```

```text
T=0.2: Canberra=0.999  Sydney=0.001  Melbourne=0.000  Auckland=0.000  banana=0.000 | P(wrong)=0.001
T=0.7: Canberra=0.860  Sydney=0.116  Melbourne=0.021  Auckland=0.003  banana=0.000 | P(wrong)=0.140
T=1.0: Canberra=0.746  Sydney=0.184  Melbourne=0.055  Auckland=0.014  banana=0.001 | P(wrong)=0.254
T=1.5: Canberra=0.606  Sydney=0.238  Melbourne=0.107  Auckland=0.042  banana=0.006 | P(wrong)=0.394
T=2.0: Canberra=0.517  Sydney=0.257  Melbourne=0.141  Auckland=0.070  banana=0.016 | P(wrong)=0.483
```

![Figure 19.2  Same logits, four temperatures](fig/f19_sampling.png)

At temperature 1.0, this toy model names the wrong capital one time in four, even though it "knows" Canberra is most likely. At 2.0, banana enters the chat. For factual tasks, extraction, and code, use low temperature (0 to 0.3). Most serving APIs treat temperature 0 as a special signal for greedy decoding (always pick the top token; in Transformers you say `do_sample=False` instead), which is why the function above refuses to divide by zero.

## Top-k and top-p

**Top-k** keeps only the k most likely tokens. **Top-p** (nucleus sampling) keeps the smallest set of tokens whose probabilities add up to p.

```python
def top_p_filter(p, top_p):
    order = np.argsort(p)[::-1]
    keep, total = [], 0.0
    for i in order:
        keep.append(i)
        total += p[i]
        if total >= top_p:
            break
    q = np.zeros_like(p)
    q[keep] = p[keep]
    return q / q.sum()

p = softmax_t(logits, 1.0)
for tp in (1.0, 0.9, 0.8):
    q = top_p_filter(p, tp)
    print(f"top_p={tp}: kept={[tokens[i] for i in np.nonzero(q)[0]]} P(wrong)={1 - q[0]:.3f}")
```

```text
top_p=1.0: kept=['Canberra', 'Sydney', 'Melbourne', 'Auckland', 'banana'] P(wrong)=0.254
top_p=0.9: kept=['Canberra', 'Sydney'] P(wrong)=0.198
top_p=0.8: kept=['Canberra', 'Sydney'] P(wrong)=0.198
```

![Figure 19.3  top-p trims the silly tail](fig/f19_topp.png)

Top-p removes absurd options (goodbye, banana) but keeps **plausible mistakes**. Sydney survives every cut, because the model genuinely thinks it is a reasonable answer. Sampling settings reduce random nonsense; they cannot fix confident misconceptions. For those, you need grounding.

## Grounding: give it the answer key

The strongest lever is putting the facts in the prompt and instructing the model to answer only from them: retrieval-augmented generation (Chapter 20). Practical rules:

- Retrieve from trusted, current sources, and include identifiers so the model can cite them.
- Instruct explicitly: answer only from the provided documents; if the answer is not there, say so.
- Put the retrieved context where the model attends to it reliably, and keep it focused: ten relevant chunks beat fifty vaguely related ones.
- Watch for **truncation**: if the context window overflows, something gets silently dropped, sometimes the very document with the answer (Chapter 20).

## Constrained output: make invalid answers impossible

If the output must be JSON, a category label, or a function call, do not ask nicely; **constrain decoding** so only valid tokens can be produced. Engines support grammars or JSON schemas that mask invalid tokens at every step (Chapter 20 shows the mechanism). The model can still choose the wrong valid value, but a **completed** output cannot break the grammar: no stray trailing comma, no category that doesn't exist, and no extra fields if your schema forbids them (set `additionalProperties: false`). Two caveats: an output cut off by max_tokens is still invalid, so check the finish reason; and always parse and validate before you use the result.

## Verify before you ship

A cheap verifier catches a surprising share of problems. This one checks that every sentence cites a retrieved document and that the cited document actually supports the claim's key words:

```python
import re

sources = {
    "doc-7": "Refunds are processed within five business days of approval.",
    "doc-9": "Premium plans can be cancelled at any time from billing settings.",
}
answer = ("Refunds are processed within five business days of approval [doc-7]. "
          "Premium plans include free lifetime upgrades [doc-9]. "
          "You can also get a refund by fax [doc-12]. "
          "Refunds are not processed within five business days [doc-7].")

def check(answer, sources, min_support=0.6):
    problems = []
    for sentence in re.split(r"(?<=\.)\s+", answer.strip()):
        cites = re.findall(r"\[(doc-\d+)\]", sentence)
        claim = re.sub(r"\s*\[doc-\d+\]", "", sentence).rstrip(".").lower()
        if not cites:
            problems.append(("no citation", sentence))
            continue
        for c in cites:
            if c not in sources:
                problems.append(("cites a document that was never retrieved", sentence))
                continue
            words = {w for w in re.findall(r"[a-z]+", claim) if len(w) > 3}
            found = {w for w in words if w in sources[c].lower()}
            if len(found) / max(1, len(words)) < min_support:
                problems.append((f"weak support in {c} ({len(found)}/{len(words)} key words)", sentence))
    return problems

for kind, sentence in check(answer, sources):
    print(f"- {kind}: {sentence}")
```

```text
- weak support in doc-9 (2/6 key words): Premium plans include free lifetime upgrades [doc-9].
- cites a document that was never retrieved: You can also get a refund by fax [doc-12].
```

Word overlap is a crude heuristic, and the output proves it in both directions. It caught the invented upgrade and the imaginary fax document. It also **passed** the last sentence, which says the exact opposite of the source, because word overlap can't see negation. It even throws away "not" for being short, but keeping it wouldn't help: six of the seven words would still match. Treat a checker like this as citation linting: it finds missing and bogus citations cheaply. Actual support checking needs something that understands meaning, such as an entailment classifier or a second model acting as a judge.

## Logprobs: the model's own confidence

Many OpenAI-compatible servers can return per-token log probabilities. Low-probability tokens in names, numbers, and dates are a useful warning sign (not proof) of guessing:

```python
import math
resp = client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": "In what year was the company founded?"}],
    max_tokens=30, temperature=0, logprobs=True, top_logprobs=3)
for t in resp.choices[0].logprobs.content:
    alts = ", ".join(f"{a.token!r}:{math.exp(a.logprob):.2f}" for a in t.top_logprobs)
    print(f"{t.token!r:14} p={math.exp(t.logprob):.2f}  alternatives: {alts}")
```

If the year's digits come out at p = 0.31 with three close alternatives, the model is flipping a coin and announcing the result with confidence. Route that answer to verification, or have it say it is not sure.

## When the serving stack causes hallucinations

These are the ones that land on your desk:

- **Wrong chat template**: the model sees a malformed conversation and gets measurably worse at following instructions and grounding.
- **Silent truncation**: the context overflows and the retrieved document, or the system prompt saying "only answer from the documents," gets dropped.
- **Aggressive quantization**: rare facts, names, and numbers degrade first; general benchmarks miss it.
- **High default temperature**: a library default of 1.0 on a factual endpoint.
- **max_tokens too small**: answers cut mid-sentence, sometimes mid-number. "The refund window is 1" is technically a hallucination with extra steps.

![Figure 19.4  A hallucination defense pipeline](fig/f19_hallucination.png)

## Measuring it

You cannot reduce what you do not measure. Build an evaluation set of questions with known answers and known **unanswerable** questions, and track three numbers per release: accuracy on answerable questions, correct abstention on unanswerable ones, and the rate of unsupported claims in sampled production answers. A model that never says "I don't know" will score suspiciously well on the first number and terribly on the second.

## Common mistakes

- Treating hallucination as a model-only problem.
- Cranking temperature to make answers "more natural" on a factual product.
- Trusting citations without checking that they exist and support the claim.
- Evaluating only on questions that have answers.

> **Try it**
> Build a 50-question set from your own docs, including 10 questions the docs cannot answer. Run it at temperature 0 and 1.0, with and without retrieval. Count wrong answers and missed abstentions in each of the four configurations. You will have the most persuasive slide in your next planning meeting.

