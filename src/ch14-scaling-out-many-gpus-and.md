# Chapter 14: Scaling Out, Many GPUs and Many Ways to Blame the Network




> **The 10-second version**
> Tensor parallel splits every layer across GPUs and needs fast cables. Pipeline parallel splits layers into stages. Replicas copy the whole model. Disaggregation gives prefill and decode separate homes.

NovaChat signs an enterprise customer that requires a 70B model. In BF16, its weights are 140 GB. The biggest GPU in the fleet has 80 GB. Dave asks if they can "compress it a little." Priya says yes (Chapter 11), and also: it is time to learn parallelism.

## Why split a model

- **It does not fit.** Weights plus KV cache exceed one GPU's memory.
- **It is too slow.** Splitting each layer across GPUs combines their memory bandwidth, cutting per-token latency.
- **There is too much traffic.** More copies of the model serve more users.

Each reason points to a different kind of parallelism.

![Figure 14.1  Tensor, pipeline, and data parallelism](fig/f14_parallelism.png)

## Tensor parallelism (TP)

Split each weight matrix across GPUs, so every GPU holds a slice of **every** layer. Each GPU computes its part of each matrix multiplication, and the GPUs combine partial results with collective communication. In the widely used Megatron-style layout, each transformer layer needs two all-reduce operations in the forward pass: one after attention and one after the MLP.

- **Pros:** combines memory bandwidth and capacity across GPUs; lowers per-token latency.
- **Cons:** communication every layer, every step. Needs very fast interconnects (NVLink-class links within a server). Across slower networks, TP stalls.
- **Typical use:** TP within one server, sized just large enough to fit the model and meet latency goals.

## Pipeline parallelism (PP)

Split the layers into stages, with each GPU (or group) owning a contiguous range of layers. Activations flow from stage to stage.

- **Pros:** less communication than TP (only activations at stage boundaries); works across slower links.
- **Cons:** pipeline bubbles: a stage idles while waiting for work from the previous stage. Needs multiple requests or micro-batches in flight to stay busy. Adds latency per hop.
- **Typical use:** very large models across servers, often combined with TP inside each server.

## Data parallelism (DP), also known as replicas

Run complete copies of the model on separate GPUs or groups, and spread requests across them with a load balancer.

- **Pros:** simplest, no communication between replicas, scales throughput linearly.
- **Cons:** every replica needs the full model in memory.
- **Typical use:** always, as the outer layer of scaling, once a single replica works.

## Expert parallelism (EP)

Mixture-of-experts (MoE) models have many expert MLPs, and each token is routed to only a few. Expert parallelism places different experts on different GPUs and sends tokens to wherever their chosen experts live. This uses all-to-all communication and introduces load-balancing problems: popular experts become hot spots.

## Communication math: why TP needs fast links

For each all-reduce, the logical payload is roughly the activation size: tokens × hidden size × bytes. In decode with a batch of 64 and hidden size 8,192 in BF16: 64 × 8,192 × 2 bytes = 1 MiB per all-reduce. A 70B-class model with 80 layers does 160 all-reduces per step: 160 MiB of collective payload per decode step (one new token for each of the 64 sequences), every step. Over a link with hundreds of GB/s, that is fine. Over a 25 GB/s link, it is over 6 ms of pure communication per step, before any computation. (That is gigabytes, not gigabits: "ordinary" 25 Gbps Ethernet moves about 3 GB/s, which turns the same step into more than 50 ms.) And that is the optimistic version: a ring all-reduce across n GPUs actually sends about 2(n − 1)/n times the payload per GPU (1.5x for four GPUs), plus startup latency for every collective. Topology is not a detail.

![Figure 14.2  The same all-reduce traffic over three interconnects.](fig/f14_link_cost.png)

## Prefill/decode disaggregation

Chapter 4 showed prefill and decode fighting over one GPU. At scale, some systems separate them entirely: a **prefill pool** processes prompts and builds KV caches, which are transferred to a **decode pool** that streams tokens. Research systems such as DistServe and Splitwise explored this design, and production engines increasingly support variants of it.

![Figure 14.3  Prefill/decode disaggregation](fig/f14_disagg.png)

- **Pros:** no prefill interference; each pool is sized and tuned for its own bottleneck; TTFT and TPOT can be controlled independently.
- **Cons:** KV transfer cost (large for long prompts), more moving parts, harder failure handling.

## A sizing walkthrough

Goal: serve a 70B model at about 40 concurrent 8K-context users with good per-token latency.

1. Weights in FP8: about 70 GB. KV in FP16 at 8K: 2.5 GiB per user, 40 users is 100 GiB (about 107 GB).
2. Total: about 177 GB plus overhead. Two 80 GB GPUs are not enough; four are (320 GB).
3. Use TP = 4 within one server: each GPU holds a quarter of the weights (about 17.5 GB) and a quarter of the cache.
4. Per-token latency benefits from four GPUs' combined bandwidth.
5. Need more users? Add a second 4-GPU replica (DP = 2) behind the load balancer, rather than TP = 8 across servers.

## Common mistakes

- Using TP across machines connected by ordinary networking.
- Scaling TP beyond what is needed to fit; communication overhead grows while gains shrink.
- Ignoring PP bubbles at low traffic.
- Forgetting that every replica needs warm caches; a new replica starts with zero prefix hits.

> **Try it**
> Redo the communication math for hidden size 8,192, 80 layers, and batch 256. How much all-reduce traffic per step? Over a link with 400 GB/s of effective bandwidth, how many milliseconds is that? Compare it with a 25 GB/s link, then explain to an imaginary Dave why the expensive cables matter.

