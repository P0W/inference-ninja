# Chapter 10: A Field Guide to Serving Engines




> **The 10-second version**
> vLLM, SGLang, TensorRT-LLM, llama.cpp, and ONNX Runtime each shine somewhere different. Choose by benchmarking your workload on your hardware, not by reading leaderboards made on someone else's.

Dave has read that one engine is "the fastest." Priya asks: fastest at what? For which model, which hardware, which prompt lengths, which concurrency, which latency objective? Dave says he will get back to her. He does not.

A serving engine owns the hard parts: scheduling, KV memory management, batching, kernels, parallelism, and an API. Choosing one is a real engineering decision. Here is the landscape, as of this writing; engines evolve quickly, so verify current features in each project's documentation. (The Llama checkpoint in the commands below is gated: request access and run `hf auth login` first, or swap in an open model everywhere, client included.)

## vLLM

An open-source engine that introduced PagedAttention and popularized continuous batching for LLMs. It supports a very wide range of models and hardware, tensor and pipeline parallelism, prefix caching, chunked prefill, many quantization formats, speculative decoding, and an OpenAI-compatible server.

```bash
pip install vllm
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --max-model-len 8192
```

Recent versions size the KV cache from the memory they find free, so set `--gpu-memory-utilization` only when you need a cap, for example because something else shares the GPU. Prefix caching and chunked prefill are on by default in recent vLLM versions; if yours is older, `--help` will show options to enable them. Either way, confirm prefix caching with the cache-hit metric, not with the flag. Good default when you want broad model support, an active community, and a solid baseline.

## SGLang

An open-source engine and frontend language focused on fast serving and complex generation programs. Known for RadixAttention (efficient automatic prefix reuse across requests), strong structured-output support, and good performance on multi-turn and agent-style workloads with heavy prefix sharing.

```bash
pip install sglang        # see the SGLang quick start for the right extras for your platform
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --port 30000
```

Worth evaluating when your traffic has lots of shared prefixes, tool calls, or constrained output formats.

## TensorRT-LLM

NVIDIA's library for highly optimized inference on NVIDIA GPUs, with fused kernels, in-flight batching, FP8 and other low-precision paths, and multi-GPU support. Recent versions can serve a supported Hugging Face checkpoint directly:

```bash
trtllm-serve meta-llama/Llama-3.1-8B-Instruct
```

Older tutorials will tell you to build an engine first with `trtllm-build`. That path has been removed: current versions run on a PyTorch backend, and the squeezing happens in runtime settings such as batch limits, KV memory, and quantization. Worth evaluating when you run NVIDIA hardware at scale and want to squeeze out every last token per second.

## llama.cpp

A C/C++ inference library that runs quantized models (in the GGUF format) on CPUs, Apple silicon, and a variety of GPUs. Famous for making large models usable on laptops and edge devices. Ships a simple server.

```bash
llama-server -m ./models/llama-3.1-8b-instruct-Q4_K_M.gguf -c 8192 -ngl 99 --port 8080
```

Here `-c` sets the context length and `-ngl 99` asks for 99 layers on the GPU, which for this 32-layer model means all of them. It does **not** mean "as many as fit": on a small GPU, pick a lower number, or use the build's automatic fitting option (check `llama-server --help`). Ideal for local, offline, privacy-sensitive, or hardware-constrained deployments.

## ONNX Runtime

A cross-platform inference engine for models in the ONNX format, with pluggable **execution providers** for CPUs, GPUs, and NPUs from different vendors. It is common for on-device and Windows scenarios and for non-LLM models (vision, speech, embeddings) as well as LLMs. Chapter 15 covers it in depth.

## How to choose

| Question | Leans toward |
|---|---|
| Need the broadest model support and community? | vLLM |
| Heavy prefix sharing, agents, structured output? | SGLang |
| NVIDIA-only fleet, chasing maximum per-GPU performance? | TensorRT-LLM |
| Laptop, edge, CPU, or Apple silicon? | llama.cpp |
| Cross-vendor devices, NPUs, Windows apps, non-LLM models? | ONNX Runtime |

![Figure 10.1  An unscientific map of where each engine feels at home.](fig/f10_engine_map.png)

Then **benchmark your workload** on your hardware with Chapter 9's discipline. Engine comparisons from the internet were measured on someone else's prompts, someone else's GPUs, and someone else's patience.

## The hidden costs of switching

- Model support lags: a new architecture may work in one engine weeks before another.
- Quantization formats are not universal: a checkpoint quantized for one engine may not load in another.
- Operational features differ: metrics, health checks, graceful shutdown, LoRA adapter loading (Chapter 20), multi-model hosting.
- Defaults differ: two engines with different default memory fractions are not comparable until you align settings.

> **War story**
> A team migrated engines for a reported 30 percent throughput win, then lost two weeks because the new engine's tokenizer handling produced subtly different chat templates. Quality dropped, nobody noticed for days, and the "win" was rolled back. Pin the chat template, test quality, then celebrate.

> **Try it**
> Serve the same model in two engines on the same GPU. Align max context length and memory fraction. Run the Chapter 9 sweep on both. Write a one-paragraph recommendation that includes at least one reason not to pick the faster one.

