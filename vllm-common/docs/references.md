# Glossary

Terms of the vLLM benchmarks, alphabetized: the options and environment
variables of vLLM, and the LLM serving terms that the manual and the images'
pages use. Common terms
(e.g. GuideLLM, TTFT, tensor parallelism) are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary).

- **AWQ** (Activation-aware Weight Quantization): A 4-bit weight quantization
  method that scales the weights that matter most for the activations before
  rounding, so the model loses little quality. vLLM serves AWQ models with its
  Marlin kernels. A 4-bit model needs about a quarter of the memory of its BF16
  version.
  [vLLM docs](https://docs.vllm.ai/en/latest/features/quantization/auto_awq.html)
- **BF16** (bfloat16): A 16-bit floating point format with the exponent range
  of 32-bit floats and fewer mantissa bits, so it keeps the range of the
  weights at half the memory. Most LLMs are published in it, and CPUs with
  `avx512_bf16` (AMD64) or `bf16` (Arm64) run it natively.
  [Wikipedia](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format)
- **data parallelism**, **Data parallelism**, **data-parallel**: A way to
  spread model training or inference across several devices by giving each a
  full copy of the model and splitting the data or requests among them. It adds
  throughput with each copy, but every device must hold all of the model's
  weights, unlike tensor and pipeline parallelism, which split one model across
  devices.
  [Hugging Face docs](https://huggingface.co/docs/transformers/perf_train_gpu_many)
- **`--dtype`**: The vLLM option that sets the data type of the model weights
  and activations, such as `bfloat16` or `float32`. With its default, `auto`,
  vLLM derives the data type from the model's configuration. A smaller data type
  needs less memory and bandwidth per weight, but only runs fast on hardware
  that supports it.
  [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)
- **E2EL** (End-to-End Request Latency): The time from sending a request to an
  LLM server until the last output token of its response arrives. It covers
  queuing, prompt processing, and the generation of every output token, so it
  is the time to first token plus the generation time of the further tokens,
  and it sets how long a full response takes.
  [NVIDIA NIM docs](https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html)
- **FP8** (8-bit floating point): A floating point format of 8 bits per
  value, such as E4M3. An FP8 checkpoint stores the weights in it, with scale
  factors, which halves the memory of the weights compared with BF16; in the
  W8A8 variant that the Gemma 4 FP8 models use, the activations are quantized
  to FP8 too, dynamically for each token.
  [vLLM docs](https://docs.vllm.ai/en/latest/features/quantization/fp8.html)
- **Gated DeltaNet**: A linear-attention layer type that keeps a fixed-size
  state for the whole sequence instead of a key-value cache that grows with
  each token. Qwen3.5 uses it in three of every four layers, and full attention
  in the rest.
  [Paper](https://arxiv.org/abs/2412.06464)
- **`--gpu-memory-utilization`**: The vLLM option that sets the fraction of
  device memory, from 0 to 1, that a vLLM worker may use for the model weights,
  intermediate results, and key-value cache. On GPUs, it applies to the memory
  of each GPU; on the CPU backend of vLLM, each worker applies it to the total
  memory of its NUMA node, despite the option's name. The memory left after the
  weights and intermediate results goes to the key-value cache, so a higher
  value lets the server hold more concurrent sequences.
  [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)
- **GuideLLM sweep**: A GuideLLM benchmark profile that measures a server
  across a range of loads. It first runs a synchronous stage, which sends one
  request at a time, and a throughput stage, which sends as many concurrent
  requests as allowed. It then runs the remaining stages, if any, at constant
  request rates between the rates of those two stages. The sweep size is the
  total number of stages.
  [GuideLLM on GitHub](https://github.com/vllm-project/guidellm)
- **Hugging Face model ID**, **Hugging Face model IDs**: The name of a model
  repository on the Hugging Face Hub, in the form `<owner>/<model>`, such as
  `Qwen/Qwen3.5-9B`. Programs and libraries use it to download the
  model's files, and it appears as the title of the model's page on the Hub.
  [Hugging Face Hub docs](https://huggingface.co/docs/hub/models-the-hub)
- **ITL** (Inter-Token Latency): The time between two consecutive output tokens
  of a response that an LLM server streams. It shows how smoothly text appears
  while it is generated, and is usually reported as percentiles or the mean
  over all gaps between tokens.
  [NVIDIA NIM docs](https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html)
- **`--kv-cache-memory-bytes`**: The vLLM option that sets the size of the
  key-value cache of each worker in bytes. Without it, vLLM derives the cache
  size from `--gpu-memory-utilization`; this option gives finer control over how
  much memory the cache takes.
  [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)
- **`--language-model-only`**: The vLLM option that turns off all multimodal
  inputs of a model, as if `--limit-mm-per-prompt` were 0 for every modality.
  The server then loads and profiles no vision or audio encoder, which leaves
  more memory for the key-value cache.
  [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)
- **`--max-model-len`**: The vLLM option that sets the context length of a
  model, the maximum number of tokens, prompt and output together, in one
  sequence. The key-value cache must have room for at least one sequence of this
  length, so a shorter context length needs less memory. Without the option,
  vLLM uses the length from the model's configuration.
  [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)
- **`--max-num-batched-tokens`**: The vLLM option that sets the maximum number
  of tokens that a vLLM engine processes in one scheduling step, summed over all
  sequences in the batch. Prompt tokens and generated tokens both count toward
  it, so a lower value limits the work and memory of each step, and a higher
  value lets more prompt tokens be processed at once.
  [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)
- **`--max-num-seqs`**: The vLLM option that sets the maximum number of
  sequences, or requests, that a vLLM engine processes together in one
  scheduling step. Further requests wait in a queue until a running sequence
  finishes. With data parallelism, each replica applies the limit on its own.
  [vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)
- **MoE** (mixture-of-experts): A model architecture whose feed-forward
  layers hold many expert sub-networks, of which a router picks a few for each
  token. A MoE model has the memory footprint of all its parameters, but each
  token uses only the active ones, so it generates tokens faster than a dense
  model of the same size.
  [Hugging Face blog](https://huggingface.co/blog/moe)
- **MTP** (multi-token prediction): An extra head that some models ship, which
  predicts several next tokens at once. Servers use it as the draft model of
  speculative decoding, which speeds up generation depending on the content.
  The benchmarks leave it off.
  [vLLM docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
- **pipeline parallelism**, **Pipeline parallelism**, **pipeline-parallel**: A
  way to split a model across several devices by assigning consecutive groups
  of its layers to each, so that each device holds only part of the weights.
  The output of one stage passes to the next, and the stages work on different
  requests or micro-batches at the same time to keep all devices busy. It needs
  less communication between devices than tensor parallelism.
  [Hugging Face docs](https://huggingface.co/docs/transformers/perf_train_gpu_many)
- **speculative decoding**: A way to speed up LLM generation in which a
  cheap draft step proposes several tokens, and the model verifies them in one
  pass, so it can emit more than one token per step. The speedup depends on
  how well the draft matches the content, which is why the benchmarks turn it
  off.
  [vLLM docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
- **TPOT** (Time per Output Token): The average time an LLM server takes to
  generate each output token of a response after the first one, that is, the
  generation time after the first token divided by the number of further
  tokens. Together with the time to first token, it sets how long a full
  response takes.
  [NVIDIA NIM docs](https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html)
- **TPS** (Tokens per Second): The number of tokens an LLM server processes or
  generates per second. Benchmarks count it in different ways, over output
  tokens only or over prompt and output tokens, per request or summed over all
  concurrent requests, so a TPS figure is compared only with one counted the
  same way.
  [NVIDIA NIM docs](https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html)
- **`VLLM_CPU_OMP_THREADS_BIND`**: The environment variable of vLLM's CPU
  backend that sets which CPU cores the OpenMP threads of each worker run on. It
  takes CPU lists such as `0-31`, one per worker, separated by vertical bars, so
  `0-31|32-63` binds two workers to 32 cores each. The value `auto` binds each
  worker to the cores of one NUMA node, and `nobind` turns the binding off.
  [vLLM CPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html)
