# Glossary

Terms specific to this image, alphabetized. Common terms, such as CUDA (Compute
Unified Device Architecture) and GGUF (GGML Universal File), are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary), which also lists
the terms each image uses.

- **`-b`**: The llama.cpp option that sets the logical batch size: the maximum
  number of prompt tokens passed to the model in one call. Each logical batch
  is split into physical batches of the size set by `-ub`, so a larger logical
  batch can process long prompts in fewer calls, at the cost of more memory.
  [llama-bench documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
- **`-ngl`**: The llama.cpp option that sets how many layers of a model are
  offloaded to the GPUs. The remaining layers run on the CPU, so a model that
  does not fit in GPU memory can still use the GPU in part, and a value higher
  than the model's number of layers, such as 999, offloads all of them.
  [llama-bench documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
- **`-sm`**: The llama.cpp option that sets the split mode: how a model is
  distributed across several GPUs. The `layer` mode assigns whole layers to
  each GPU, `row` splits the weight tensors of each layer across the GPUs, and
  `none` uses a single GPU.
  [llama-bench documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
- **`-ub`**: The llama.cpp option that sets the physical batch size: the number
  of tokens computed at once within a logical batch (`-b`). It trades memory
  use against the speed of prompt processing.
  [llama-bench documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
- **`Q4_K_M`**: A llama.cpp quantization type of the k-quant family. It stores
  most weights with about 4 bits each, in blocks that share scale factors, and
  keeps some tensors at higher precision. The M (medium) variant is a common
  compromise between file size and output quality.
  [Hugging Face GGUF docs](https://huggingface.co/docs/hub/gguf)
