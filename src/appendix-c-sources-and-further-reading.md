# Appendix C: Sources and Further Reading

Primary papers and documentation behind the concepts in this book:

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023). https://arxiv.org/abs/2309.06180
- Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models" (OSDI 2022), iteration-level scheduling. https://www.usenix.org/conference/osdi22/presentation/yu
- Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (2022). https://arxiv.org/abs/2205.14135
- Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding" (2023). https://arxiv.org/abs/2211.17192
- Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (2023). https://arxiv.org/abs/2302.01318
- Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (2023). https://arxiv.org/abs/2305.13245
- Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers" (2022). https://arxiv.org/abs/2210.17323
- Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration" (2023). https://arxiv.org/abs/2306.00978
- Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" (2019). https://arxiv.org/abs/1909.08053
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (2023), RadixAttention. https://arxiv.org/abs/2312.07104
- Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve" (OSDI 2024), chunked prefill. https://arxiv.org/abs/2403.02310
- Patel et al., "Splitwise: Efficient Generative LLM Inference Using Phase Splitting" (ISCA 2024). https://arxiv.org/abs/2311.18677
- DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" (2024), multi-head latent attention. https://arxiv.org/abs/2405.04434
- Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving" (2024). https://arxiv.org/abs/2401.09670
- Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (CACM 2009). https://doi.org/10.1145/1498765.1498785
- vLLM documentation. https://docs.vllm.ai
- SGLang project. https://github.com/sgl-project/sglang
- TensorRT-LLM documentation. https://nvidia.github.io/TensorRT-LLM/
- llama.cpp project. https://github.com/ggml-org/llama.cpp
- Triton tutorials. https://triton-lang.org/main/getting-started/tutorials/index.html
- ONNX Runtime execution providers. https://onnxruntime.ai/docs/execution-providers/
- PyTorch profiler. https://docs.pytorch.org/docs/stable/profiler.html
- Sennrich, Haddow, Birch, "Neural Machine Translation of Rare Words with Subword Units" (ACL 2016), the BPE tokenizer paper. https://arxiv.org/abs/1508.07909
- Holtzman et al., "The Curious Case of Neural Text Degeneration" (ICLR 2020), nucleus (top-p) sampling. https://arxiv.org/abs/1904.09751
- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020). https://arxiv.org/abs/2005.11401
- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021). https://arxiv.org/abs/2106.09685
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021). https://arxiv.org/abs/2104.09864
- Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (2019), multi-query attention. https://arxiv.org/abs/1911.02150
- Jiang et al., "Mixtral of Experts" (2024). https://arxiv.org/abs/2401.04088
- Ji et al., "Survey of Hallucination in Natural Language Generation" (ACM Computing Surveys, 2023). https://arxiv.org/abs/2202.03629
- tiktoken (BPE tokenizer library). https://github.com/openai/tiktoken
- Hugging Face chat templates. https://huggingface.co/docs/transformers/chat_templating
- PyTorch ONNX export. https://docs.pytorch.org/docs/stable/onnx.html
- safetensors format. https://github.com/huggingface/safetensors
- TensorFlow Serving. https://www.tensorflow.org/tfx/guide/serving
- LiteRT (formerly TensorFlow Lite). https://ai.google.dev/edge/litert

Engines and APIs evolve quickly. When a flag or feature in this book disagrees with the current documentation, believe the documentation, then send the book a strongly worded letter.
