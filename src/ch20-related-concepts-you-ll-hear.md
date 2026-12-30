# Chapter 20: Related Concepts You'll Hear Every Week




> **The 10-second version**
> Embeddings, RAG, context windows, chat templates, streaming, constrained decoding, LoRA, MoE, RoPE, multimodal inputs, agents, reasoning models, and file formats: what each one is, and why it eventually shows up in your on-call rotation.

Sam survives the first two weeks and now has a new problem: every meeting contains three acronyms nobody defines. This chapter is the decoder ring. Each concept gets what it is, why an inference engineer cares, and, where it helps, a picture and a snippet.

## Embeddings and vector search

An **embedding** is a list of numbers (a vector, often 384 to 4,096 values) that represents the meaning of a piece of text. Texts with similar meanings get vectors that point in similar directions. Search becomes geometry: embed the query, find the nearest stored vectors.

![Figure 20.1  Embeddings: meaning as coordinates](fig/f20_embeddings.png)

Here is the mechanism with a toy "embedder" (word counts), so it runs anywhere:

```python
import re
import numpy as np

docs = [
    "Reset your password from the account settings page.",
    "Refunds are processed within five business days.",
    "The GPU ran out of memory during long prompts.",
    "Enable two-factor authentication for better account security.",
]
vocab = sorted({w for d in docs for w in re.findall(r"[a-z]+", d.lower())})

def embed(text):
    words = re.findall(r"[a-z]+", text.lower())
    v = np.array([words.count(w) for w in vocab], dtype=float)
    return v / (np.linalg.norm(v) or 1.0)              # unit length -> dot product = cosine

index = np.stack([embed(d) for d in docs])
scores = index @ embed("how do I change my account password")
for i in np.argsort(scores)[::-1][:2]:
    print(f"  {scores[i]:.3f}  {docs[i]}")
```

```text
  0.500  Reset your password from the account settings page.
  0.250  Enable two-factor authentication for better account security.
```

Real embedding models understand that "change" and "reset" are related; word counts do not. But the search mechanics (normalize, dot product, top-k) are identical.

**Why inference engineers care:** embedding models are served differently from chat models. There is no decode loop: one forward pass per text, so they batch beautifully, become compute-bound once the batch is big enough, and are measured in embeddings per second. Storage adds up, too: one million chunks × 1,024 dimensions × 4 bytes = 4.1 GB of vectors, which is why vector databases quantize embeddings as well.

## RAG: retrieval-augmented generation

RAG is an open-book exam. Before generating, fetch the most relevant chunks from your own documents and put them in the prompt.

![Figure 20.2  Retrieval-augmented generation](fig/f20_rag.png)

**Why you care:** RAG trades hallucinations for **prefill**. Every retrieved chunk is input tokens: more TTFT, more KV cache, more cost. Chunk size, the number of chunks (k), and prefix-cache-friendly prompt layout all become performance knobs.

## Context windows and truncation

The context window is the maximum number of tokens (input plus output) the model can handle at once. When the input is too long, something must go, and silent truncation drops whatever is in the wrong place.

```python
window, reserve_out = 8192, 1024                    # keep room for the answer!
system, history, docs_tok, question = 1500, 5200, 2400, 60
need = system + history + docs_tok + question
budget = window - reserve_out
print(f"need {need:,} input tokens, budget {budget:,} -> over by {need - budget:,}")
```

```text
need 9,160 input tokens, budget 7,168 -> over by 1,992
```

Decide the policy explicitly: keep the system prompt and the question, trim the **oldest** chat history first, summarize long histories, and cap retrieved documents. Never let the tokenizer or the server decide for you, because "truncate from the left" may cut off the system prompt, and the model will cheerfully forget all its rules.

## Chat templates and special tokens

Models do not see a list of messages. A **chat template** flattens messages into a single token sequence with special tokens marking roles and turns.

![Figure 20.3  Anatomy of a chat template](fig/f20_chat_template.png)

```python
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(text)    # always look at the exact string at least once per model
```

**Why you care:** each model family has its own template, and using the wrong one does not crash anything. The model just becomes quietly worse, which is the most expensive kind of bug. When migrating engines or models, diff the rendered prompt string, byte for byte.

## Streaming (server-sent events)

OpenAI-compatible servers stream tokens as server-sent events: plain text lines starting with `data:`, ending with a sentinel.

```text
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"The"},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":" KV"},"finish_reason":null}]}

data: [DONE]
```

**Why you care:** every proxy, load balancer, and CDN between the server and the user must pass these through without buffering (Chapter 2), and the server must notice when the client disconnects so it can stop generating (Chapter 16).

## Structured output and constrained decoding

To guarantee valid JSON or a fixed label set, the engine **masks** tokens that would make the output invalid before sampling. Here is the core idea:

```python
vocab_toks = ['{', '}', '"ok"', ':', 'true', 'false', 'banana', 'Sure! Here is']
logits = np.array([1.0, 0.2, 0.5, 0.3, 0.9, 0.8, 0.4, 3.0])   # the model REALLY wants to chat
allowed_first = {'{'}                                          # this toy grammar requires an object
mask = np.array([t in allowed_first for t in vocab_toks])
masked = np.where(mask, logits, -np.inf)
print("unconstrained pick:", vocab_toks[int(np.argmax(logits))])
print("constrained pick  :", vocab_toks[int(np.argmax(masked))])
```

```text
unconstrained pick: Sure! Here is
constrained pick  : {
```

Real engines compile a JSON schema or grammar into a state machine and compute the allowed set at every step. **Why you care:** it removes a whole class of parse failures and retries, but computing masks has a per-step cost, and very complex schemas can slow decoding. Measure TPOT with constraints on.

## LoRA adapters and multi-LoRA serving

**LoRA** (low-rank adaptation) fine-tunes a model by learning two skinny matrices per layer instead of changing the big one. The adapted weight is W + B·A (usually times a small scaling factor, which can be folded into B).

```python
d, r = 4096, 16
full, lora = d * d, r * (d + d)
print(f"full weight: {full:,} params | LoRA rank {r}: {lora:,} params ({lora/full:.2%})")
print(f"adapter for 32 layers x 4 attention matrices in BF16: {32 * 4 * lora * 2 / 1e6:.1f} MB")
```

```text
full weight: 16,777,216 params | LoRA rank 16: 131,072 params (0.78%)
adapter for 32 layers x 4 attention matrices in BF16: 33.6 MB
```

That 33.6 MB assumes four square 4096 × 4096 projections per layer. With GQA, the key and value projections are smaller (4096 × 1024 on our running model), so the same rank-16 adapter is about 27 MB. Close enough for napkins; not close enough for an invoice.

![Figure 20.4  LoRA adapters](fig/f20_lora.png)

**Why you care:** one GPU can hold one base model plus dozens or hundreds of adapters, so each customer or task gets "its own model" for a few tens of megabytes. Engines such as vLLM can serve many LoRA adapters on one base model and batch requests across them (check the LoRA options for your engine and version). You can also merge an adapter into W (same math up to rounding, no per-request overhead, but one adapter per deployment).

## Mixture of experts (MoE)

An MoE model replaces some MLP layers with many **experts** and a **router** that sends each token to only a few of them. A quick napkin with made-up but realistic numbers: suppose 2B shared parameters plus 8 experts of 5.6B each, and each token visits 2 experts.

```text
total 46.8B params in memory | active per token 13.2B | compute like a 13B model, memory like a 47B model
```

(The real-world cousin, Mixtral 8x7B, reports 46.7B total and 12.9B active. Same shape of surprise.)

![Figure 20.5  Mixture of experts](fig/f20_moe.png)

**Why you care:** MoE breaks the usual link between size and speed, with a catch. Memory capacity always scales with **total** parameters, and FLOPs per token scale with **active** ones. Memory **bandwidth** is the sneaky part: at batch 1 you only read the 2 chosen experts, but in a batch, different tokens pick different experts. With 8 experts and top-2 routing, a batch of 8 tokens touches about 90 percent of the experts on an average step (if routing is evenly spread), so the GPU streams roughly 42B of the 46.8B parameters anyway, while each expert sees only a few tokens. MoE serving therefore wants big batches (and often expert parallelism) to pay off. Serving at scale brings expert parallelism and load-imbalance headaches (Chapter 14): when every token loves expert 3, expert 3's GPU has a bad day.

## Positional encodings and RoPE

Attention by itself has no idea which token came first. Many modern models use **RoPE** (rotary position embeddings): each query and key vector is rotated by an angle proportional to its position. The dot product between a query and a key then depends only on the **distance** between them.

```python
def rope(v, pos, base=10000.0):
    half = len(v) // 2
    freqs = base ** (-np.arange(half) / half)
    ang = pos * freqs
    v1, v2 = v[:half], v[half:]
    return np.concatenate([v1 * np.cos(ang) - v2 * np.sin(ang), v1 * np.sin(ang) + v2 * np.cos(ang)])

rng = np.random.default_rng(0)
q, k = rng.normal(size=64), rng.normal(size=64)
for qp, kp in [(10, 7), (110, 107), (5010, 5007)]:
    print(f"q at {qp:5d}, k at {kp:5d} (distance 3): score = {rope(q, qp) @ rope(k, kp):.6f}")
```

```text
q at    10, k at     7 (distance 3): score = -10.512923
q at   110, k at   107 (distance 3): score = -10.512923
q at  5010, k at  5007 (distance 3): score = -10.512923
```

For the same q and k vectors, shifting both positions by the same amount leaves the score unchanged. The content of the vectors still matters, of course; RoPE just makes **position** enter the score only as a relative offset.

![Figure 20.6  RoPE as rotations](fig/f20_rope.png)

**Why you care:** context-length extension methods (position interpolation, NTK-aware scaling, YaRN and friends) work by adjusting these rotations so a model can handle more tokens than it was trained on. Quality beyond the trained length is not guaranteed; if you serve long contexts, test long-context retrieval specifically, not just "does it run."

## Multimodal inference: a picture is worth 576 tokens

Vision-language models don't see pixels directly. An **image encoder** (often a vision transformer) cuts the image into patches and turns each patch into a token-like vector. A 336 × 336 image with 14-pixel patches becomes 24 × 24 = **576 tokens** before the user has typed a word; high-resolution modes tile big images and multiply that. Audio works similarly: a speech encoder like Whisper's turns 30 seconds of audio into 1,500 encoder positions.

**Why you care:**

- Images are **prefill**. A chat with three screenshots can carry thousands of tokens of prompt, with everything that means for TTFT and KV cache (Chapters 4 and 6).
- The encoder is a **separate stage** with its own batching and its own compute profile. Some engines run it on the same GPU, some split it out; either way, measure it on its own.
- Cache what repeats. The same product photo uploaded a thousand times should be encoded once (key a cache by image hash plus encoder version and preprocessing settings), and prefix caching only helps if the image tokens are byte-for-byte identical, which means identical preprocessing.

## Agents: long pauses, parked caches, and nosy neighbors

An agent alternates between generating and waiting: call a tool, wait two seconds (or two minutes) for a search, a database, or a human, then continue. During each pause, that conversation's KV cache has nowhere useful to be. You have three options, and they are all compromises:

1. **Keep it on the GPU.** Instant resume, but parked caches eat the memory that active users need.
2. **Drop it and recompute later.** Frees memory, but every resume pays the prefill again (prefix caching softens the blow if the blocks survive).
3. **Offload it** to CPU memory or SSD and copy it back on resume. A middle ground that systems such as LMCache and Mooncake build tiered KV stores around.

One more agent-era wrinkle: a shared prefix cache can leak information. If tenant A's request gets a suspiciously fast TTFT, the prefix it sent was probably already cached, which means **someone else sent it recently**. For multi-tenant services, namespace caches by tenant (or by whatever privacy boundary applies), and accept the slightly lower hit rate.

## Serving reasoning models: when the answer thinks first

Reasoning models write a long chain of intermediate "thinking" tokens before the final answer, sometimes thousands of them, often hidden from the user. Everything in this book still applies, but the balance flips:

- **Decode dominates.** A 300-token answer behind 4,000 thinking tokens is a decode-bound job. TPOT and output-token cost matter far more than TTFT, so the batching and bandwidth chapters (5 and 8) become the main event.
- **Hidden tokens are real tokens.** They occupy KV cache, consume GPU time, and usually appear on the bill, even if the user never sees them. Capacity plans built on "average answer is 300 tokens" will be off by an order of magnitude.
- **Slots are held for minutes.** One request can sit in a batch slot for a long time, so Little's Law (Chapter 3) says concurrency, and therefore KV memory, balloons at the same request rate. Admission control and per-request token budgets matter more.
- **"Time to first token" can mislead.** If thinking is hidden, the user's real wait is time to first **answer** token. Define the SLO around what the user sees, and consider streaming progress indicators.
- **Budgets become product decisions.** A separate limit on thinking tokens versus answer tokens trades quality for cost and latency. Measure answer quality at several thinking budgets before picking one; more thinking is not always better, but it is always more expensive.

A quick napkin: at 50 requests per second, if each request decodes 4,000 thinking tokens plus a 300-token answer at 25 ms per token, each stays resident for about 108 seconds. Little's Law gives roughly 5,400 concurrent sequences. With a ~4,800-token context each on our 8B model (about 0.6 GiB of KV cache apiece at full length), that is roughly 3 TiB of KV cache. Compare with the 300-token answer alone: about 7.5 seconds resident, about 375 sequences, and roughly 37 GiB of KV cache at full length (~800 tokens each). Same request rate, about 14x the concurrent sequences and roughly 85x the memory. Morgan has questions.

## Model file formats

| Format | What's inside | Typical runtime | Gotcha |
|---|---|---|---|
| safetensors | Tensors only, memory-mappable | Hugging Face, vLLM, SGLang | The safe default: no code execution on load |
| PyTorch .bin / .pt | Pickled objects | Older checkpoints | Loading untrusted pickles can execute code; prefer safetensors |
| GGUF | Quantized weights + tokenizer + metadata in one file | llama.cpp and friends | Quantization type in the filename (e.g. Q4_K_M) matters |
| ONNX | Graph + weights | ONNX Runtime | Models over 2 GB store weights as external data files |
| SavedModel | TF graph + weights + signatures | TF Serving | Directory, versioned by folder number |
| TFLite / LiteRT | Flatbuffer graph, often quantized | Mobile / edge interpreters | Operator support varies by delegate |
| TensorRT engine | Compiled for one GPU type and version | TensorRT | Not portable by default; plan to rebuild per GPU and version |

**Why you care:** half of "it works on my machine" in inference is a format, version, or conversion mismatch. Record the format, the tool versions used to produce it, and the parity test results alongside every artifact.

## Common mistakes

- Treating embeddings as free; at scale, storage and embedding throughput are real costs.
- Letting the server truncate context however it likes.
- Migrating models or engines without diffing the rendered chat template.
- Loading pickled checkpoints from strangers.
- Assuming MoE "13B active" means "fits like a 13B model." It doesn't.

> **Try it**
> Pick one model you use. Find its tokenizer vocabulary size, chat template, context window, number of KV heads, file format, and whether it is MoE. Write them on one index card. That card answers roughly half the questions you'll be asked about deploying it.
