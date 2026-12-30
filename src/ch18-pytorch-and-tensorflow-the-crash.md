# Chapter 18: PyTorch and TensorFlow, the Crash Course Nobody Gave You




> **The 10-second version**
> You don't need to train models, but you need about fifteen PyTorch moves: tensors, eval(), inference_mode(), generation with a KV cache, ONNX export with a parity check, quantization, profiling, and enough TensorFlow to survive.

Priya's new teammate, Sam, joins from backend engineering. Day one, Sam opens a model repository, sees `x.view(B, T, h, dh).transpose(1, 2)`, and quietly closes the laptop. Priya reopens it. "You don't need to train models," she says. "You need to load them, poke them, measure them, convert them, and catch them lying. That's about fifteen functions. Let's go."

This chapter is those fifteen functions. Everything below was run on an ordinary laptop CPU with **CPU-only PyTorch** (about a 200 MB download and 0.5 GB on disk, a diet version of the multi-gigabyte GPU build). The outputs are real. TensorFlow snippets follow the official APIs but were not executed here, because installing TensorFlow to prove a point about TensorFlow felt like buying a boat to test a life jacket.

## Which framework, realistically?

| You will meet... | Where | What you actually do with it |
|---|---|---|
| **PyTorch** | Almost every new LLM, research code, Hugging Face Transformers, vLLM and SGLang internals | Load checkpoints, inspect shapes, debug numerics, profile, export to ONNX, quantize |
| **TensorFlow / Keras** | Older production systems, TF Serving, mobile (TFLite, now LiteRT) | Keep existing models alive, export SavedModels, convert to TFLite |
| **ONNX** | The neutral handoff format between them and runtimes | Run with ONNX Runtime; verify parity with the original |

If you only learn one, learn PyTorch. If your company has a TF model from 2019 that still pays everyone's salary, learn enough TensorFlow to keep it alive and treat it gently.

![Figure 18.1  How models travel from frameworks to runtimes](fig/f18_frameworks.png)

## Tensors: fancy arrays with opinions

A tensor is an n-dimensional array that knows its **shape**, **dtype**, and **device**. Ninety percent of inference bugs are one of those three being something you did not expect.

```python
import torch

x = torch.randn(2, 3)                          # 2 rows, 3 columns of random numbers
print("shape", tuple(x.shape), "| dtype", x.dtype, "| device", x.device)
print("bytes fp32:", x.element_size() * x.nelement(),
      "| bytes bf16:", x.to(torch.bfloat16).element_size() * x.nelement())

w = torch.randn(3, 4)
print("matmul shape:", tuple((x @ w).shape))   # [2,3] @ [3,4] -> [2,4]
print("broadcast add:", tuple((x + torch.ones(3)).shape))

device = "cuda" if torch.cuda.is_available() else "cpu"
x = x.to(device)                               # move it; a model and its inputs must live together
```

```text
shape (2, 3) | dtype torch.float32 | device cpu
bytes fp32: 24 | bytes bf16: 12
matmul shape: (2, 4)
broadcast add: (2, 3)
```

Three habits that prevent most suffering: print `shape` before you assume it, know your `dtype` (bf16 halves memory versus fp32), and keep the model and its inputs on the same `device`. The error "expected all tensors to be on the same device" is PyTorch's way of saying you forgot habit three.

![Figure 18.2  Reading attention tensor shapes without panic](fig/f18_tensor_shapes.png)

## A tiny GPT you can actually read

To make everything concrete, here is a complete four-layer, GPT-style model with a real KV cache in about 40 lines. It is untrained (its predictions are nonsense) but its **mechanics** are exactly what big models do.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)               # queries, keys, values in one matmul
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(0.1)

    def forward(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            if "k" in cache:                           # append new keys/values to the cache
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]                                 # keys = cached + new
        i = torch.arange(T, device=x.device).unsqueeze(1)
        j = torch.arange(S, device=x.device).unsqueeze(0)
        mask = j <= (S - T) + i                        # causal mask as a TENSOR (export-friendly)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        a = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.mlp(self.ln2(x)))

class TinyLM(nn.Module):
    def __init__(self, vocab=1000, d=256, heads=4, layers=4, max_len=1024):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids, caches=None, start=0):
        T = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(start, start + T, device=ids.device))
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if caches is None else caches[i])
        return self.head(self.ln(x))                   # logits: [batch, tokens, vocab]

model = TinyLM()
n = sum(p.numel() for p in model.parameters())
print(f"parameters: {n:,} | fp32 {n*4/1e6:.1f} MB | bf16 {n*2/1e6:.1f} MB | int8 {n/1e6:.1f} MB")
```

```text
parameters: 3,933,696 | fp32 15.7 MB | bf16 7.9 MB | int8 3.9 MB
```

That last line is Chapter 3's Formula 1 in code: parameters times bytes. It works the same for 4 million parameters and 400 billion; only your mood changes.

## The two lines everyone forgets: eval() and inference_mode()

```python
ids = torch.randint(0, 1000, (1, 16))

model.train()                                   # training mode: dropout is ON
with torch.no_grad():
    a, b = model(ids), model(ids)
print("train mode, same input twice, identical?", torch.equal(a, b))

model.eval()                                    # inference mode for layers: dropout OFF
with torch.inference_mode():                    # and no autograd bookkeeping at all
    a, b = model(ids), model(ids)
    y = model(ids)
print("eval mode,  same input twice, identical?", torch.equal(a, b))
print("inference_mode output requires_grad:", y.requires_grad)
```

```text
train mode, same input twice, identical? False
eval mode,  same input twice, identical? True
inference_mode output requires_grad: False
```

Forgetting `model.eval()` means dropout randomly zeroes activations at serving time. Your model becomes a slot machine, and every bug report says "it's flaky." Forgetting `inference_mode()` makes PyTorch track gradients you will never use, wasting memory and time. Hugging Face's `from_pretrained` returns models already in eval mode, which is lovely, right up until someone calls `.train()` in a notebook cell and forgets.

## Generation with and without a KV cache

```python
import time

model.eval()        # FIRST: with dropout on, cached and uncached runs disagree and you'll blame the cache

@torch.inference_mode()
def generate(model, prompt, steps, use_cache=True):
    if steps < 0:
        raise ValueError("steps must be >= 0")
    if steps == 0:
        return prompt
    if not use_cache:
        ids = prompt
        for _ in range(steps):
            nxt = model(ids)[:, -1].argmax(-1, keepdim=True)   # re-run the WHOLE sequence
            ids = torch.cat([ids, nxt], dim=1)
        return ids
    caches = [{} for _ in model.blocks]
    logits = model(prompt, caches)                             # prefill: the whole prompt, once
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    out, pos = [prompt, nxt], prompt.shape[1]
    for _ in range(steps - 1):
        logits = model(nxt, caches, start=pos)                 # decode: ONE new token
        pos += 1
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out.append(nxt)
    return torch.cat(out, dim=1)

prompt = torch.randint(0, 1000, (1, 64))
generate(model, prompt, 5)                                     # warm-up
outs = {}
for use_cache in (False, True):
    t0 = time.perf_counter()
    outs[use_cache] = generate(model, prompt, 300, use_cache)
    dt = time.perf_counter() - t0
    print(f"use_cache={use_cache!s:5}: 300 tokens in {dt:5.2f} s -> {300 / dt:6.0f} tok/s")
print("identical 300 tokens with and without cache:", torch.equal(outs[False], outs[True]))
```

```text
use_cache=False: 300 tokens in  3.16 s ->     95 tok/s
use_cache=True : 300 tokens in  0.77 s ->    388 tok/s
identical 300 tokens with and without cache: True
```

The KV cache after the 64-token prompt is 512 KiB: 2 (K and V) × 4 layers × 4 heads × 64 head dim × 64 tokens × 4 bytes. Same tokens, about 4x faster, on a model so small that Python overhead dominates. On real models with thousands of tokens, the gap is far larger. Notice the shape of the two phases: one **prefill** call with the whole prompt, then many **decode** calls with exactly one token each. That is Chapter 4, in about a dozen lines.

![Figure 18.3  Measured results from this chapter](fig/f18_torch_results.png)

## Batching in one experiment

```python
with torch.inference_mode():
    for bs in (1, 8, 32):
        batch = torch.randint(0, 1000, (bs, 128))
        # time 5 forward passes after a warm-up ...
```

```text
batch  1:    6.2 ms per forward |    20481 tokens/s
batch  8:   29.3 ms per forward |    34946 tokens/s
batch 32:  113.6 ms per forward |    36051 tokens/s
```

On a CPU, throughput saturates quickly: CPUs do not have thousands of idle arithmetic units waiting for work. On a GPU, the same experiment keeps climbing much further, which is exactly why Chapter 5's batching math matters there.

## Timing on a GPU: the trap

GPU work is **asynchronous**. Python launches kernels and moves on immediately. If you stop the timer without waiting, you measured how fast Python can *ask* for work, not how fast the GPU *did* it. (This cell needs a CUDA GPU; on the CPU-only setup it politely does nothing.)

```python
import time

if torch.cuda.is_available():
    gpu_model = TinyLM().cuda().eval()
    gpu_batch = torch.randint(0, 1000, (32, 128), device="cuda")
    with torch.inference_mode():
        gpu_model(gpu_batch)                     # warm-up: first call pays for setup
        torch.cuda.synchronize()                 # wait for pending work BEFORE starting the clock
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        gpu_model(gpu_batch)
        torch.cuda.synchronize()                 # and wait for it to FINISH before stopping it
    print(f"{(time.perf_counter() - t0) * 1e3:.1f} ms")
    print(f"peak memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
```

Benchmarks without `synchronize()` report numbers that are both very impressive and completely fictional. Fun at demos; terrible at capacity planning.

## Exporting to ONNX (and the bug it found)

The first export attempt of this model failed, and the failure is educational. The original attention line was `is_causal=T > 1`, a Python boolean computed from the sequence length. With dynamic shapes, `T` is a symbol, not a number, so the exporter cannot turn the comparison into a plain `True` or `False`:

```text
TypeError: scaled_dot_product_attention(): argument 'is_causal' must be bool, not SymBool
```

The fix was building the causal mask as a tensor (the version shown above). It exports cleanly, and it is more correct, because one code path now handles prefill, decode, and chunked prefill. Exporters are strict code reviewers with no sense of humor; listen to them.

```python
import numpy as np
import onnxruntime as ort

model.eval()
example = torch.randint(0, 1000, (2, 32))
torch.onnx.export(
    model, (example,), "tiny_lm.onnx",
    input_names=["ids"], output_names=["logits"],
    dynamic_shapes=({0: torch.export.Dim("batch"), 1: torch.export.Dim("seq", max=1024)},),
    dynamo=True,
)

sess = ort.InferenceSession("tiny_lm.onnx", providers=["CPUExecutionProvider"])
test = torch.randint(0, 1000, (3, 20))              # a DIFFERENT shape than the export example
with torch.inference_mode():
    ref = model(test).numpy()
got = sess.run(None, {"ids": test.numpy()})[0]
print("ORT output shape:", got.shape, "| max abs diff: %.2e" % np.abs(ref - got).max())
print("same argmax tokens:", bool((ref.argmax(-1) == got.argmax(-1)).all()))
```

```text
ORT output shape: (3, 20, 1000) | max abs diff: 2.62e-06
same argmax tokens: True
```

That parity check is non-negotiable. Test with a shape you did not export with, compare numerically, and compare the decisions (argmax tokens). An export that runs but disagrees is a brand-new model you have never evaluated.

One catch: this graph takes only `ids`, so it has no KV cache. It's fine for a parity check, but generating with it recomputes the whole sequence for every token. A production export also passes the past K and V in and gets the updated ones back.

## Quick int8 quantization on CPU

```python
from torch.ao.quantization import quantize_dynamic   # deprecated in favor of torchao; still works, with a warning
qmodel = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)   # Linear layers -> int8 weights
# then compare state_dict size, forward time, and top-1 tokens against the fp32 model
```

```text
state_dict size: fp32 15.8 MB -> int8 5.6 MB
forward time: fp32 30.5 ms -> int8 22.6 ms
top-1 token agreement with fp32: 95.7%
```

Smaller and faster, and 4.3 percent of next-token decisions changed. On this untrained toy, the logits are nearly tied, so small errors flip choices easily; trained models usually agree more, but "usually" is not a test plan (Chapter 11). Newer PyTorch quantization work lives in the separate `torchao` library; check its docs for current recommendations.

## Profiling: where did the time go?

```python
from torch.profiler import profile, ProfilerActivity

caches = [{} for _ in model.blocks]
with torch.inference_mode():
    model(prompt, caches)                               # prefill once
    nxt = torch.randint(0, 1000, (1, 1))
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for i in range(20):
            model(nxt, caches, start=prompt.shape[1] + i)   # 20 decode steps

# prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=6) prints the full
# many-column table; here is the short version: top six operators by self CPU time
events = prof.key_averages()
total = sum(e.self_cpu_time_total for e in events)
for e in sorted(events, key=lambda e: e.self_cpu_time_total, reverse=True)[:6]:
    print(f"{e.key:38s} {e.count:5d} calls  {100 * e.self_cpu_time_total / total:5.1f}% self CPU time")
```

```text
aten::addmm                              320 calls   37.8% self CPU time
aten::gelu                                80 calls    8.1% self CPU time
aten::_scaled_dot_product_flash_attention_for_cpu    80 calls    4.9% self CPU time
aten::linear                             340 calls    4.9% self CPU time
aten::native_layer_norm                  180 calls    3.7% self CPU time
aten::cat                                160 calls    3.4% self CPU time
```

`addmm` (matrix multiply plus bias, the `nn.Linear` layers) dominates, as Chapter 3 predicted: decode is mostly reading weights through matrix multiplies. Also notice `aten::cat` at 3.4 percent: that is our naive KV cache growing by concatenation, which reallocates and copies the whole cache every step. Real engines preallocate or page the cache (Chapter 7) precisely to avoid this. The profiler just showed you why PagedAttention exists.

## torch.compile: a lesson in prerequisites

```python
cmodel = torch.compile(model)    # fuse and optimize; nothing is compiled yet
cmodel(ids)                      # the first call compiles; later calls are fast
```

```text
torch.compile unavailable here: InductorError InvalidCxxCompiler: Compiler: cl is not found.
```

On a Windows CPU, `torch.compile`'s default backend needs a C++ compiler installed. On Linux GPU boxes it usually works out of the box. Two takeaways: the first call to a compiled model is slow (it is compiling, so warm up before benchmarking), and "works on my machine" applies to compilers, too.

## Hugging Face Transformers: the 90 percent path

Most real models arrive through Hugging Face. This is the shape of almost every script you will read (not executed here; it downloads gigabytes):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "meta-llama/Llama-3.1-8B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name, dtype=torch.bfloat16, device_map="auto")   # older versions: torch_dtype=

messages = [{"role": "user", "content": "Explain the KV cache in one sentence."}]
inputs = tok.apply_chat_template(
    messages, add_generation_prompt=True,
    return_tensors="pt", return_dict=True,          # a dict: input_ids AND attention_mask
).to(model.device)
out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
new_tokens = out[0][inputs["input_ids"].shape[-1]:]
print(tok.decode(new_tokens, skip_special_tokens=True))
```

Older tutorials got a bare tensor back from `apply_chat_template`. Current versions return a dictionary; unpack it with `**inputs` so the attention mask comes along for the ride.

Batching with Hugging Face has one classic gotcha: decoder-only models must be **left-padded** for generation, so that every sequence's real tokens end right where generation begins.

```python
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
batch = tok(["Hi", "Write a haiku about GPUs"], return_tensors="pt", padding=True).to(model.device)
out = model.generate(**batch, max_new_tokens=40)     # attention_mask tells the model to ignore pads
```

Right-padding a decoder-only model produces outputs that are subtly, creatively wrong, and the library will warn you, once, in a log nobody reads.

## TensorFlow and Keras: the survival kit

Not executed here; these are the documented APIs you will meet in older stacks.

```python
import tensorflow as tf

print(tf.config.list_physical_devices("GPU"))        # is TF seeing your GPU at all?

model = tf.keras.models.load_model("model.keras")

@tf.function(jit_compile=True)                         # trace to a graph, compile with XLA
def predict(x):
    return model(x, training=False)                    # training=False: the TF version of eval()

# Export for TF Serving (versioned directories: export/1, export/2, ...)
tf.saved_model.save(model, "export/1")                 # Keras 3 also offers model.export("export/1")
```

Serving it with TF Serving, then calling the REST API:

```bash
docker run -p 8501:8501 -v "$PWD/export:/models/mymodel" -e MODEL_NAME=mymodel tensorflow/serving
curl -X POST http://localhost:8501/v1/models/mymodel:predict -d '{"instances": [[1.0, 2.0, 3.0]]}'
```

Converting for phones and edge devices (TFLite, now branded LiteRT):

```python
import numpy as np
from ai_edge_litert.interpreter import Interpreter     # pip install ai-edge-litert; tf.lite.Interpreter is deprecated

converter = tf.lite.TFLiteConverter.from_saved_model("export/1")
converter.optimizations = [tf.lite.Optimize.DEFAULT]   # dynamic-range quantization
open("model.tflite", "wb").write(converter.convert())

interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]
x = np.zeros(inp["shape"], dtype=inp["dtype"])        # smoke test: right shape and dtype, dummy values
interpreter.set_tensor(inp["index"], x)
interpreter.invoke()
y = interpreter.get_tensor(out["index"])
```

For real predictions, feed real preprocessed inputs (and, for fully integer-quantized models, apply the input scale and zero point listed in `inp["quantization"]`). If the input has a dynamic dimension, call `interpreter.resize_tensor_input(...)` before `allocate_tensors()`.

## PyTorch to TensorFlow phrasebook

| Idea | PyTorch | TensorFlow / Keras |
|---|---|---|
| Inference mode for layers | `model.eval()` | `model(x, training=False)` |
| No gradient tracking | `with torch.inference_mode():` | default outside `GradientTape` |
| Compile for speed | `torch.compile(model)` | `@tf.function(jit_compile=True)` |
| Move to GPU | `x.to("cuda")` | placement is mostly automatic |
| Save for serving | safetensors / ONNX export | `tf.saved_model.save` |
| Mobile / edge | ONNX Runtime, ExecuTorch | TFLite / LiteRT |
| Profile | `torch.profiler` | TensorBoard profiler |

## Common mistakes

- Forgetting `model.eval()`: your model becomes nondeterministic, and you blame the GPU.
- Timing GPU code without `synchronize()`.
- Right-padding a decoder-only model for batched generation.
- Exporting without a parity test on a different input shape.
- Branching on tensor shapes in Python (`if T > 1:`) in code you intend to export or compile.

> **Try it**
> Run the TinyLM on your machine. Then break it on purpose: call `model.train()` before generating and watch the output change between runs (then put `model.eval()` back); replace the tensor mask with `is_causal=T > 1` and watch the export fail. Breaking things deliberately is the fastest way to recognize them when they break accidentally.

