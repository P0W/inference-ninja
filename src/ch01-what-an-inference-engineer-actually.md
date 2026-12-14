# Chapter 1: What an Inference Engineer Actually Does




> **The 10-second version**
> Training builds a model once; inference serves it forever, to everyone, at the worst possible moment. Your job: make serving fast, cheap, reliable, and correct, and figure out which of four villains is slowing it down this week.

It is Monday. NovaChat's new assistant launched on Friday. Over the weekend, three things happened: usage tripled, the average response time went from 1.8 seconds to 7.4 seconds, and Morgan discovered that the GPU bill had grown faster than revenue, which Morgan describes as "a business model, technically."

Dave opens the meeting. "The model team says the model is fine. The platform team says the servers are fine. So why is everything not fine?"

Everyone looks at Priya. This is the job.

## Training versus inference, in one paragraph

Training adjusts a model's weights by showing it enormous amounts of data, usually once, at great expense, on a schedule. Inference uses those frozen weights to answer new requests, continuously, forever, for every user, at whatever moment they choose to show up. Training is a wedding: huge, expensive, planned for months. Inference is the marriage: every single day, at scale, and nobody gives you a gift for showing up on a Tuesday.

That asymmetry explains the job. A model is trained a handful of times, but it is served billions of times. A 10 percent improvement in serving efficiency is not a rounding error; for a busy product it is a line item the size of a team.

![Figure 1.1  Training is the wedding; serving is the marriage. Guess which one gets expensive.](fig/f01_train_vs_serve.png)

## The real job description

Formal job titles vary wildly. Some companies call this role "inference engineer," others "ML systems engineer," "AI infrastructure engineer," or "performance engineer, model serving." The work, however, clusters into the same handful of responsibilities:

- **Make it fast.** Reduce the time to the first token (so users see something) and the time between tokens (so the answer streams smoothly).
- **Make it cheap.** Serve more useful tokens per GPU-hour. Find the waste: idle slots, oversized precision, repeated work, retry storms.
- **Make it fit.** Get the model, its cache, and enough concurrent users into the memory you actually have.
- **Make it reliable.** Handle overload, partial failure, cancellation, timeouts, model updates, and the eternal mystery of "it was fine in staging."
- **Make it measurable.** Build the benchmarks and telemetry that turn arguments into graphs.
- **Make it correct.** Every optimization (quantization, caching, speculative tricks) must keep output quality inside an agreed budget. Fast wrong answers are still wrong.

## The four bottlenecks you will meet forever

Almost every inference problem is one of four bottlenecks wearing a disguise:

| Bottleneck | What it looks like | Typical fix |
|---|---|---|
| Compute | Long prompts are slow; GPU arithmetic units are busy | Better kernels, lower precision, more GPUs, chunking |
| Memory bandwidth | Token generation is slow even when the GPU looks "idle" | Batching, quantization, smaller KV cache, faster memory |
| Memory capacity | Out-of-memory errors; can only serve a few users at once | Paged KV cache, quantization, shorter context, more GPUs |
| Scheduling and queueing | Latency explodes under load while hardware is underused | Continuous batching, admission control, routing, autoscaling |

![Figure 1.2  The four villains. Most incidents are a queue wearing a bandwidth costume.](fig/f01_bottlenecks.png)

The skill is recognizing which one you are actually looking at. Teams waste months optimizing compute when their problem is a queue.

## Why this field exploded

Three trends collided. First, models got big enough that serving them requires real systems engineering, not a Flask app and optimism. Second, usage became interactive: humans watch tokens appear, so latency is product quality. Third, the economics flipped. For a successful product, the cumulative cost of serving dwarfs the one-time cost of training, so the people who make serving efficient become very popular with people like Morgan.

> **Reality check**
> You will see videos claiming specific salaries and growth figures for this role. Treat them as marketing, not data. The durable truth is simpler: anyone who can reliably cut serving cost or latency in half, and prove it with measurements, is valuable everywhere models are deployed.

## What you will be able to do by the end

- Draw the full path of a request from client to streamed token, and name what can go wrong at each hop.
- Estimate memory, latency, and throughput on a napkin before running anything.
- Explain prefill, decode, KV cache, PagedAttention, continuous batching, quantization, speculative decoding, and parallelism in plain language and in math.
- Build a benchmark that does not lie, and read a profile without crying.
- Make trade-off decisions with numbers instead of vibes.

## Common mistakes on day one

- Assuming the model is the product. The model is a component; the product is the whole serving system.
- Looking at average latency. Users experience the tail. Averages are where bad news goes to hide.
- Buying hardware before measuring. Bigger GPUs fix some problems and fund others.
- Optimizing in isolation. A 2x faster kernel is irrelevant if requests spend 80 percent of their time in a queue.

> **Try it**
> Write down, from memory, every component a chat request passes through between "user presses Enter" and "first word appears." Keep the list. You will compare it with the request-flow figure in the next chapter and discover at least three boxes you forgot. Everyone does.

