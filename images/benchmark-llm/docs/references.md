# Glossary

Terms specific to this image, alphabetized. Common terms, such as CUDA (Compute
Unified Device Architecture) and GGUF (GGML Universal File), are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary), which also lists
the terms each image uses.

- **`-b`**: The llama.cpp option that sets the logical batch size: the maximum
  number of prompt tokens passed to the model in one call. Each logical batch
  is split into physical batches of the size set by `-ub`, so a larger logical
  batch can process long prompts in fewer calls, at the cost of more memory.
  [llama-bench README](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
- **`-ngl`**: The llama.cpp option that sets how many layers of a model are
  offloaded to the GPUs. The remaining layers run on the CPU, so a model that
  does not fit in GPU memory can still use the GPU in part, and a value higher
  than the model's number of layers, such as 999, offloads all of them.
  [llama-bench README](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
- **`-sm`**: The llama.cpp option that sets the split mode: how a model is
  distributed across several GPUs. The `layer` mode assigns whole layers to
  each GPU, `row` splits the weight tensors of each layer across the GPUs, and
  `none` uses a single GPU.
  [llama-bench README](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
- **`-ub`**: The llama.cpp option that sets the physical batch size: the number
  of tokens computed at once within a logical batch (`-b`). It trades memory
  use against the speed of prompt processing.
  [llama-bench README](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
- **BF16**: Brain Floating Point 16, a 16-bit number format with the range of
  a 32-bit float and less precision. Model publishers release their weights in
  it, and a GGUF file in BF16 is the lossless starting point for quantization.
  [Wikipedia](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format)
- **imatrix**: The importance matrix, a table that llama.cpp's `llama-imatrix`
  builds from sample text to show which weights matter most, so that
  `llama-quantize` can keep those at higher precision. A quantization with an
  imatrix depends on the sample text, and a plain one does not.
  [llama.cpp imatrix README](https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix)
- **`llama-quantize`**: The llama.cpp tool that converts a GGUF file to a
  lower-precision quantization type, such as `Q4_K_M`.
  [llama.cpp quantize README](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize)
- **`Q4_K_M`**: A llama.cpp quantization type of the k-quant family. It stores
  most weights with about 4 bits each, in blocks that share scale factors, and
  keeps some tensors at higher precision. The M (medium) variant is a common
  compromise between file size and output quality.
  [Hugging Face GGUF docs](https://huggingface.co/docs/hub/gguf)
- **UD**: Unsloth Dynamic, a family of GGUF quantizations from Unsloth that
  choose the precision per layer and tensor instead of one type for the whole
  model, and usually give more bits to the tensors that every token reads.
  [Unsloth docs](https://docs.unsloth.ai/basics/unsloth-dynamic-2.0-ggufs)
