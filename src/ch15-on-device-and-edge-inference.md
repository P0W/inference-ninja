# Chapter 15: On-Device and Edge Inference, Where the GPU Is a Laptop




> **The 10-second version**
> On devices you don't control, runtimes split a model across NPU, GPU, and CPU. Verify what actually ran, cache compiled models carefully, and always keep a fallback that works.

NovaChat launches a desktop app with an offline mode. Now the inference engine runs on customers' machines: some with a discrete GPU, some with only integrated graphics, some with a neural processing unit (NPU), and at least one with fourteen browser tabs and a video call. Welcome to inference where you do not control the hardware.

## What changes on device

| Concern | Data center | On device |
|---|---|---|
| Hardware | You choose it | The customer chose it, years ago |
| Memory | 80 GB per GPU | Shared with the OS and every open app |
| Power | Budgeted per rack | Battery life and fan noise |
| Concurrency | Hundreds of users | Usually one user, many features |
| Updates | Deploy any time | Download size and install friction |
| Privacy | Data travels to you | Data can stay on the device |
| Failure | Retry on another server | Fall back to another processor, or degrade |

## Execution providers and graph partitioning

Cross-platform runtimes such as ONNX Runtime (and, for LLMs, its generation layer `onnxruntime-genai`, which handles the decode loop and KV cache) use **execution providers (EPs)**: plug-ins that run parts of a model on specific hardware (CPU, a GPU API, a vendor NPU, and so on). When a session is created, the runtime asks each provider, in priority order, which parts of the graph it can run. Supported nodes or subgraphs go to the preferred provider; the rest fall back to the next one, often the CPU.

![Figure 15.1  On-device execution with provider fallback](fig/f15_ondevice.png)

This is powerful and dangerous. If 95 percent of the model runs on the NPU but a handful of unsupported operators run on the CPU, data must shuttle back and forth, and those transfers can wipe out the NPU's advantage.

```python
import onnxruntime as ort

available = ort.get_available_providers()
print("available:", available)

# Preferred order; keep only those present in this build and on this machine.
preferred = ["QNNExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
providers = [p for p in preferred if p in available]

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.enable_profiling = True            # per-node timing, including which provider ran it
if "DmlExecutionProvider" in providers:
    so.enable_mem_pattern = False     # DirectML requirements, per its documentation
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

sess = ort.InferenceSession("model.onnx", sess_options=so, providers=providers)
print("session providers:", sess.get_providers())

# Run ONE real inference so the profile actually contains node placements.
import numpy as np
types = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
         "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_}
feeds = {}
for inp in sess.get_inputs():                                        # every input, not just the first
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]      # symbolic dims -> 1
    feeds[inp.name] = np.zeros(shape, dtype=types[inp.type])         # picky models need real inputs here
sess.run(None, feeds)
print("profile written to:", sess.end_profiling())
```

DirectML still works, but it is in maintenance mode. For a new Windows app, start with Windows ML, which keeps the ONNX Runtime APIs and can pick the execution provider for you. Then verify what it picked, because trust is not a profiling tool.

> **Reality check**
> `get_available_providers()` lists what this build of the runtime **supports**, not what will actually work on this machine, and `sess.get_providers()` lists the providers registered for the session, not where each node ran. To know what really happened, inspect the profiling output or verbose logs for per-node placement. NPU providers usually need provider-specific options as well (for example, which backend library to load); check the provider's documentation.

## Compiled model caches

NPUs and some GPU paths compile the model into a hardware-specific form. Compilation can take seconds to minutes: unacceptable on every app launch. Production apps therefore cache compiled artifacts (or ship precompiled ones), keyed by model version, runtime version, driver version, and hardware. Invalidation matters: a driver update can make a cached artifact incompatible. Treat the cache as an optimization with a reliable fallback path, never as a requirement.

![Figure 15.2  Compiled caches: fast launches, if the key captures everything that matters.](fig/f15_compile_cache.png)

## Model readiness

On device, the model may not even be present yet. It may still be downloading, halfway through an update, or deleted last week by a disk-cleanup tool with strong opinions. Before your app shows the shiny button, it should be able to answer a few boring questions:

- **Is it here?** Are the model files present, intact, and the version this app expects?
- **Can it load?** Is there enough free memory, and does the runtime accept the files on this hardware?
- **If not, can we fix it?** Fetch or prepare the model in the background, and show honest progress, not a spinner that lies.
- **If we can't fix it?** This machine is simply too small or too old: use a cloud fallback or hide the feature gracefully.

Answer these before promising a feature to the user, not halfway through their first request. Nobody enjoys a "Summarize" button whose real output is "please wait while I download 3 GB."

## Memory and power on device

- Prefer quantized models (INT4 or INT8 weights) to fit in shared memory.
- Keep context windows modest; the KV cache math from Chapter 6 still applies, with a much smaller budget.
- Load lazily and release aggressively: an idle model holding 4 GB of RAM makes the whole machine slower, and users blame your app.
- Measure energy per task, not only latency. An NPU that is 20 percent slower but uses a third of the power may be the right choice for a background feature.

## Common mistakes

- Assuming NPU execution because an NPU exists.
- Recompiling on every launch.
- Not testing on low-end hardware, where most of your users actually live.
- Treating the CPU fallback as a failure rather than as the safety net that keeps the feature working.

> **Try it**
> Take a small ONNX model that tolerates dummy inputs (a vision classifier is a safe first date), run it with profiling enabled on two different providers, and open the profile JSON. Find the per-node provider assignment. Count how many nodes fell back to the CPU and how much time those nodes took. That count is the first thing to check in any "why is the NPU slow?" investigation.

