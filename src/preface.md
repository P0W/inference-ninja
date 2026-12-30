<div class="book-cover">

![The Inference Engineer's Field Guide cover](assets/cover.png)

</div>

# Preface: Read This Before Your GPU Does Something Embarrassing

Somewhere right now, a team is celebrating because their model scored three points higher on a benchmark. Somewhere else, a different team is in a war room because that same model takes nine seconds to say "Hello," costs more per conversation than a human support agent, and runs out of memory every time a customer pastes a PDF into the chat box.

The first team does machine learning. The second team needs an inference engineer.

This book is about the second team. It is about the unglamorous, deeply satisfying craft of taking a trained model and turning it into a service that answers quickly, scales gracefully, fails politely, and does not set fire to the cloud budget. It is the job that turns "we have a model" into "we have a product."

## Who this book is for

- Software engineers who can write solid code and want to understand what actually happens when a model generates text.
- Systems, platform, and SRE folks who keep hearing "KV cache" in meetings and nodding with the quiet confidence of someone who has no idea.
- ML engineers who are tired of their beautiful models being called "slow" by people who have never profiled anything.
- Anyone preparing for an inference or AI-infrastructure interview who would like to sound like they have done the work, ideally because they have.

You do not need a PhD. You need curiosity, comfort with Python, a tolerance for arithmetic, and a willingness to measure things instead of guessing.

## How this book works

Every chapter follows the same rhythm:

1. **A story** from the life of NovaChat, a fictional startup that makes every mistake so you do not have to.
2. **The concept**, explained in plain language and then made precise.
3. **The numbers**: worked examples with real formulas, so you can estimate before you benchmark.
4. **A diagram** or chart, hand-sketched, because arrows are cheaper than outages and pictures stick in your brain longer than paragraphs.
5. **Code** you can run or adapt. Some snippets run as they are; others expect the model, client, or server introduced nearby.
6. **Common mistakes** and **Try it** exercises.

Every chapter opens with a **10-second version** box. Read only those boxes and you get the whole book in about four minutes, which is roughly how long Dave's attention lasts. If you have never touched PyTorch, read Chapter 18 first; it is a crash course with a tiny GPT you can run on a laptop.

> **About the numbers**
> Hardware figures use an H100-class GPU (about 989 dense BF16 TFLOP/s and 3.35 TB/s of HBM bandwidth) and a Llama-3.1-8B-shaped model (32 layers, 8 KV heads, head dimension 128). Prices are illustrative. Every calculation in this book was actually run; the outputs you see are real outputs. Your hardware will disagree with some of them, which is exactly why Chapter 9 teaches you to measure.

## The cast

- **Priya**, inference engineer at NovaChat. Calm, curious, owns a laminated roofline chart. Our hero.
- **Dave**, product manager. Has one setting: "Can we just make it faster?" Means well. Owns no profiler.
- **Morgan**, CFO. Reads the cloud bill the way other people read horror novels.
- **Kenji**, SRE on call. Has seen things. Sleeps with one eye on the p99 dashboard.
- **The GPU**, an extremely fast, extremely expensive coworker who spends a shocking amount of its day waiting for memory.

Let us begin, before Dave schedules another sync.

