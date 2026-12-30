# Chapter 2: The Life of a Request




> **The 10-second version**
> A request crosses ten stages between "Enter" and the last word. Give every stage a latency budget, measure TTFT (time to first token) and TPOT (time per output token) from the client's side, and remember that text becomes tokens before anything interesting happens.

> **Decoder ring for this chapter**
> **TTFT** (time to first token) is how long the user stares at nothing. **TPOT** (time per output token) is the average gap between words once they start flowing; a single gap is an **ITL** (inter-token latency). **p99** means 99 percent of requests were at least this fast; the other 1 percent are the ones writing angry reviews. An **SLO** (service-level objective) is the target you promised, such as "p99 TTFT under 1 second."

Kenji pages Priya at 2:14 AM. "TTFT p99 is 12 seconds. GPUs are at 40 percent. Nothing is broken. Everything is slow."

Priya opens the trace for one slow request and reads it like a detective reads a timeline. Gateway: 4 ms. Router: 2 ms. Queue: 10,900 ms. Prefill: 180 ms. First token: 11,090 ms after arrival. The GPU was not slow. The request spent eleven seconds standing in line because the scheduler had a fixed batch size of 8 and every slot was occupied by someone generating a 2,000-word essay.

The lesson of this chapter: a request is a journey, and latency hides in the hops you did not instrument.

![Figure 2.1  The life of one LLM request](fig/f02_request_flow.png)

## Walking the path

**1. Client.** The user's app sends a prompt, usually over HTTPS, often asking for a streamed response. The client controls timeouts, retries, and cancellation. A client that retries aggressively on timeout can double your load at exactly the wrong moment.

**2. API gateway.** Authentication, rate limits, quotas, request validation, and logging. Cheap per request, but it is your first chance to reject work you cannot serve. Rejecting early is kinder than timing out late.

**3. Router.** Chooses which model and which replica should handle the request. Smart routers consider queue depth, cache locality (which replica already has this conversation's prefix cached), model version, and region.

**4. Tokenizer.** Converts text into integer token IDs. Roughly, one token is about three-quarters of an English word, but this varies by tokenizer and language. Tokenization is fast, and serving engines do it on arrival, **before** the queue, for a good reason: it's the moment you discover how many tokens the user actually sent. An over-length prompt should be rejected in milliseconds, not after ten seconds in line, and the scheduler needs the token count to decide whether there's KV memory for the request.

**5. Queue.** Absorbs bursts. A queue is not a bug; an unbounded queue with no deadline is. If a request has already waited longer than the user will tolerate, serving it is pure waste.

**6. Scheduler.** The heart of the serving engine. It decides which requests run together in the next GPU step, whether a new request can be admitted (is there KV memory for it?), and whether a long prompt should be split into chunks.

**7. Prefill.** The model processes all prompt tokens in parallel, producing the first output token and populating the KV cache. This is compute-heavy. Chapter 4 lives here.

**8. Decode loop.** The model generates one token per step, reusing the KV cache, until it emits an end-of-sequence token or hits max_tokens. This is memory-bandwidth-heavy. Chapter 4 lives here too, sadly.

**9. Detokenize and stream.** Token IDs become text and are pushed to the client, typically as server-sent events. Detokenization has edge cases: a single emoji or non-Latin character can span several tokens, so you cannot always emit text token by token.

**10. Telemetry.** Time to first token, time per output token, token counts, cache hits, errors, cost. If you do not record it, it did not happen, and you cannot prove it to Dave.

## Deep dive: what a tokenizer actually is

Models do not read text. They read integers. A **tokenizer** is the translator that turns text into a sequence of integer IDs from a fixed **vocabulary** (typically 32,000 to 260,000 entries), and turns generated IDs back into text. It is a separate artifact that ships with the model, and the model only works with the exact tokenizer it was trained with. Swap the tokenizer and you have not changed the font; you have changed the language.

![Figure 2.2  What a tokenizer does](fig/f02_tokenizer.png)

### Why not just use words or characters?

- **Words** need an enormous vocabulary and still fail on new words, typos, names, and code.
- **Characters** make sequences very long, and since cost scales with tokens (prefill compute, KV cache, decode steps), long sequences are expensive.
- **Subwords** are the compromise. Common words become one token; rare words split into a few familiar pieces. "Tokenization" becomes "Token" + "ization."

### How a BPE tokenizer learns its vocabulary

The most common family, **byte-pair encoding (BPE)**, starts from single characters (or bytes) and repeatedly merges the most frequent adjacent pair into a new token. Here is the whole algorithm in miniature:

```python
from collections import Counter

def train_bpe(corpus, num_merges):
    words = Counter(tuple(w) + ("</w>",) for w in corpus.split())
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for word, freq in words.items():
            for a, b in zip(word, word[1:]):
                pairs[(a, b)] += freq
        if not pairs:
            break
        best = max(pairs, key=pairs.get)            # most frequent adjacent pair
        merges.append(best)
        merged = Counter()
        for word, freq in words.items():
            out, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    out.append(word[i] + word[i + 1]); i += 2
                else:
                    out.append(word[i]); i += 1
            merged[tuple(out)] += freq
        words = merged
    return merges

def encode(word, merges):
    parts = list(word) + ["</w>"]
    for a, b in merges:                               # replay merges in learned order
        out, i = [], 0
        while i < len(parts):
            if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                out.append(a + b); i += 2
            else:
                out.append(parts[i]); i += 1
        parts = out
    return parts

corpus = "low lower lowest newer newest wider widest slow slower slowest " * 10
merges = train_bpe(corpus, 10)
print("first merges:", merges[:6])
for w in ["lowest", "slower", "newer", "glowing"]:
    print(f"{w:8s} -> {encode(w, merges)}")
```

```text
first merges: [('l', 'o'), ('lo', 'w'), ('low', 'e'), ('r', '</w>'), ('s', 't'), ('st', '</w>')]
lowest   -> ['lowest</w>']
slower   -> ['s', 'lower</w>']
newer    -> ['ne', 'w', 'e', 'r</w>']
glowing  -> ['g', 'low', 'i', 'n', 'g', '</w>']
```

Frequent words ("lowest") collapse into a single token. A word never seen in training ("glowing") still encodes, by falling back to known pieces and single characters. (Our toy is generous: it hands back `g` even though the corpus never taught it one. A real tokenizer needs every character in its starting alphabet, or a fallback.) Many LLM tokenizers use **byte-level** BPE, which starts from the 256 possible byte values instead of characters, so any ordinary UTF-8 text, emoji included, can be represented without an "unknown" token. (Older schemes such as WordPiece do have an unknown token, and use it with the enthusiasm of a customs officer.)

### A real tokenizer, measured

Using a widely used production BPE vocabulary (cl100k_base, about 100,000 tokens):

```python
import tiktoken                                  # pip install tiktoken

enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("Tokenization is surprisingly important.")
print(ids)
print([enc.decode([t]) for t in ids])
```

```text
[3404, 2065, 374, 29392, 3062, 13]
['Token', 'ization', ' is', ' surprisingly', ' important', '.']
```

Notice the leading spaces: " is" and " important" are different tokens from "is" and "important." Tokenizers care about whitespace far more than humans do.

| Input | Characters | Tokens | Characters per token |
|---|---|---|---|
| English sentence | 44 | 10 | 4.40 |
| Python function | 32 | 12 | 2.67 |
| Small JSON object | 49 | 19 | 2.58 |
| The number 3.14159265358979 | 16 | 7 | 2.29 |
| The same English sentence in Hindi | 45 | 49 | 0.92 |
| Two emoji the vocabulary never learned (rocket, fire) | 2 | 6 | 0.33 |

The same meaning in Hindi used **about 4.9x more tokens** than English with this vocabulary: 49 versus 10. At the same per-token price, that is 4.9x the input-token charge, plus more prefill work, more KV cache, and a context window that fills about 4.9x faster. Tokenizers trained mostly on English text quietly tax every other language. Newer vocabularies are larger and more multilingual partly for this reason. Emoji vary too: ones the vocabulary learned as a single token are cheap; ones it never learned cost roughly a token per byte.

### Why inference engineers care

- **Everything is billed and budgeted in tokens**: prefill compute, KV memory, context limits, and price.
- **Decoding has edge cases.** The rocket emoji encodes as three tokens, each holding one to two raw bytes of a four-byte character. A streaming server cannot print a third of an emoji, so detokenizers buffer incomplete byte sequences until they form valid text.
- **Special tokens** mark structure: beginning and end of sequence, chat roles, tool calls. Generation stops when the model emits an end token, so a wrong end-token ID produces models that never stop talking.
- **Chat templates** turn a list of messages into one token sequence with role markers. Use the model's own template. A mismatched template is one of the most common causes of "the model got dumber after we migrated" (Chapter 20).
- **Tokenizer speed** is usually negligible, but for very long documents it is worth measuring, and it runs on the CPU, not the GPU.

> **Try it**
> Count tokens for the same paragraph in English and one other language you speak. Then count tokens for your system prompt. Multiply by your daily request volume. That number is how many tokens per day you spend before the user has said anything.

## The latency budget

A useful exercise is to split a 1-second TTFT goal into a design budget per hop:

| Hop | Design budget | What eats it |
|---|---|---|
| Client to gateway | 60 ms | Network, TLS handshake on cold connections |
| Gateway + auth | 10 ms | Token validation, quota lookup |
| Router | 5 ms | Health and load lookups |
| Tokenize | 5 ms | Very long inputs |
| Queue wait | 300 ms | Bursts, insufficient capacity, bad batching |
| Prefill | 400 ms | Prompt length, model size, contention |
| First token to client | 60 ms | Network, proxy buffering |
| Slack | 160 ms | Reality |

![Figure 2.3  Where a 1-second TTFT budget goes. Spoiler: the queue and prefill.](fig/f02_latency_budget.png)

Notice that queue wait gets a large share. On a healthy system it is near zero; under load it is the first thing to explode. One honest caveat: percentiles don't add up. The p95 of each hop does not sum to the p95 of the whole request, so measure end-to-end p95 on whole requests and use per-hop numbers for diagnosis. Also notice "proxy buffering": a reverse proxy that buffers responses will hold your beautifully streamed tokens until it has a full buffer, turning streaming into a very slow download. Many teams have "optimized TTFT" for weeks before discovering an nginx setting.

![Figure 2.4  Same server, same tokens. One of them has a buffering proxy.](fig/f02_proxy_buffering.png)

## Measuring TTFT and TPOT from the client

Most serving engines expose an OpenAI-compatible HTTP API, so one small client works against many of them. This script measures what the user actually experiences. It asks the server for real token counts, because a streamed text chunk is not always one token: servers may group tokens, and speculative decoding (Chapter 12) can deliver several at once.

```python
import time
from openai import OpenAI

# Works with any OpenAI-compatible server (vLLM, SGLang, llama.cpp server, ...)
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed", max_retries=0)

def measure(prompt, model="meta-llama/Llama-3.1-8B-Instruct", max_tokens=256):
    start = time.perf_counter()
    first = last = None
    max_gap = 0.0
    usage = None
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},   # final event carries token counts
    )
    for chunk in stream:
        if chunk.usage is not None:               # the usage event has no choices
            usage = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content:
            now = time.perf_counter()
            if last is not None:
                max_gap = max(max_gap, now - last)  # the longest freeze the user saw
            first = first or now                  # first VISIBLE text
            last = now
    end = time.perf_counter()
    if first is None:
        raise RuntimeError("no text received; check the server logs")
    n = usage.completion_tokens if usage else None   # reasoning models: includes hidden tokens, so TPOT reads too low
    tpot = (last - first) / (n - 1) * 1000 if n and n > 1 else None
    return {
        "ttft_ms": round((first - start) * 1000, 1),
        "tpot_ms": round(tpot, 1) if tpot is not None else None,   # mean time per token after the first
        "max_gap_ms": round(max_gap * 1000, 1),        # stalls hide in means; they show up here
        "e2e_ms": round((end - start) * 1000, 1),
        "output_tokens": n,
    }

print(measure("Explain the KV cache to a sleepy SRE in three sentences."))
```

> **Reality check**
> If your server ignores `stream_options`, `output_tokens` comes back empty; count tokens with the model's tokenizer instead. And this is a **mean** TPOT. For per-token percentiles you need per-token timestamps, which some servers expose in their own metrics.

## The trace card

Every request should be able to produce a trace card like this one. If you cannot fill it in for a slow request, that is your first project.

```text
request_id        : 7f3c-91aa
model / version   : chat-8b / 2026-12-01
tokens in / out   : 3,412 / 618
arrived           : 14:02:07.120
queue wait        : 412 ms
prefill           : 171 ms      (chunked: no, prefix cache hit: 1,536 tokens)
first token       : 14:02:07.709   -> TTFT 589 ms
decode            : 617 more tokens in 15.2 s -> TPOT 24.7 ms   (prefill produced token 1)
finished          : 14:02:22.930   reason: stop
retries / fallback: 0 / none
kv blocks peak    : 252 (16 tokens/block; ceil(4,030 / 16))
```

## Common mistakes

- Measuring latency on the server only. The user's latency includes the network, the proxy, and the client.
- Forgetting cancellation. When a user closes the tab, the server should stop generating. Otherwise you pay to write essays nobody reads.
- Unbounded queues. Every request eventually gets served, long after anyone cares.
- No request ID propagation. Without a shared ID across hops, every incident becomes archaeology.

> **Try it**
> Run the measure() script against any local server with prompts of 100, 1,000, and 4,000 tokens. Plot TTFT against prompt length. You should see TTFT grow with prompt length (that is prefill) while TPOT rises only gently (decode reads a bit more KV cache per step as context grows). Keep concurrency fixed while you do this; if TPOT jumps sharply, compare against a loaded run to see whether contention, not context, is the cause.

