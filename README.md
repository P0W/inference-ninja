# The Inference Engineer's Field Guide

> Making AI fast, cheap, and slightly less dramatic. Real math, runnable code, hand-drawn pictures, and a healthy amount of sarcasm.

[![Read online](https://img.shields.io/badge/read-online-2E75B6?style=flat-square)](https://p0w.github.io/inference-ninja/)
[![PDF](https://img.shields.io/badge/download-PDF-C96442?style=flat-square)](src/downloads/The-Inference-Engineers-Field-Guide.pdf)
[![License: Prose CC BY 4.0](https://img.shields.io/badge/Prose-CC%20BY%204.0-lightgrey?style=flat-square)](LICENSE-CC-BY-4.0)
[![License: Code MIT](https://img.shields.io/badge/Code-MIT-blue?style=flat-square)](LICENSE-MIT)
[![Made with mdBook](https://img.shields.io/badge/made%20with-mdBook-orange?style=flat-square)](https://rust-lang.github.io/mdBook/)

<p align="center">
  <img src="src/assets/cover.png" alt="The Inference Engineer's Field Guide cover" width="320">
</p>

## What this is

Twenty-three chapters and three appendices on serving large language models in production, from "what happens when you hit Enter" to "why the GPU bill doubled overnight". Every chapter opens with a 10-second version, uses napkin math you can check, and ships code you can run.

- **The request and the math** - the life of a request, tokenizers, the six formulas you actually need, prefill versus decode
- **Memory and batching** - the roofline, the KV cache, PagedAttention, prefix caching, continuous batching, queueing physics
- **Measuring and speeding up** - honest benchmarking, serving engines, quantization, speculative decoding
- **Kernels, scale, edge, reliability, cost** - FlashAttention and Triton, tensor/pipeline/expert parallelism, on-device inference, retries without storms, cost engineering
- **Frameworks and friends** - a realistic PyTorch/TensorFlow crash course, hallucinations, embeddings, RAG, LoRA, MoE, RoPE, reasoning models
- **Case study, labs, and career** - an incident replay, six hands-on labs, a 30/60/90-day roadmap, and interview questions with model answers

## Read it

- **Online:** [p0w.github.io/inference-ninja](https://p0w.github.io/inference-ninja/) - search, dark mode, deep links, copyable code
- **PDF:** [The-Inference-Engineers-Field-Guide.pdf](src/downloads/The-Inference-Engineers-Field-Guide.pdf)

## Build locally

```sh
# Install mdBook 0.4.x: https://rust-lang.github.io/mdBook/guide/installation.html
mdbook serve --open
```

To rebuild the PDF after editing chapters (Windows with Microsoft Edge; it is not built by CI):

```sh
pip install markdown-it-py pymupdf
python tools/build_pdf.py
```

The Contents page numbers and the index are generated too. To add or remove index terms, edit `tools/index_terms.txt`.

## Contributing

Errata, sharper jokes, missing edge cases, better numbers - all welcome.

1. Open an issue describing what's wrong or missing.
2. PR against `main`. CI builds and deploys the book on merge to `main`.
3. By submitting, you agree your contribution is licensed under the same dual license as the rest of the book.

## License

Dual-licensed:

- **Prose** (chapters, explanations, figures) - [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-CC-BY-4.0)
- **Code samples** (snippets) - [MIT](LICENSE-MIT)
- **Cover and figures** (`src/assets/`, `src/fig/`) - CC BY 4.0, same as the prose

## Acknowledgements

Built on [mdBook](https://rust-lang.github.io/mdBook/). Sources and further reading are listed in Appendix C.
