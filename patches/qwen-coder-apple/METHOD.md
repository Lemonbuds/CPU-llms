# Inside the CPU backend

The runtime loads all Qwen weights, evaluates every transformer block and projects to all 151,936 logits for each new token. The temperature is zero. We reset KV for every request. There are no source templates, output constraints, verifier, early exits other than model EOS and token limits, or shared prefix hits. Both CPU paths use llama.cpp b13550 and Apple's Accelerate framework. Log messages confirm zero GPU layers. This experiment concerns application-visible inference speed. It cannot distinguish work the OS schedules inside a BLAS call from CPU core instructions.

## Prompt processing

For one projection with activations X of shape T×K and a quantized weight matrix W of shape N×K, the [release BLAS code](https://github.com/ggml-org/llama.cpp/blob/b13550/ggml/src/ggml-blas/ggml-blas.cpp) allocates space for the entire FP32 expansion and multiplies X by the transpose. A Qwen 3B feed-forward matrix here can occupy 90,177,536 bytes after expansion. The largest required buffer in the new path is 22,544,384 bytes.

The [modified backend](hook.inc) divides the output axis into strips of 128 rows. Four workers take strips in a fixed round robin. A worker expands one block into its own reusable buffer, calls SGEMM with the full K, and writes directly to the corresponding columns of the final output using the actual leading dimension. No partial output sum crosses workers. Each worker can refill its buffer as soon as the call returns. The final barrier is at the matrix boundary. [Unpacking](unpack.inc) widens 16 codes at a time with NEON. For Q4_K the scalar scale and minimum are derived from packed six-bit fields. A fused multiply-add performs the same subtraction as the release binary. For Q6_K the two high bits are joined to the low nibble before centering and applying the scale.

The scratch formula is 4 × K × min(N, workers × rows) bytes for full strips. The final partial strip may leave some space unused. The module records eligible operations, peak full expansion size, peak requested scratch, and total bytes of logical FP32 expansion. These figures describe allocations needed for the computation. The process retains a high-water allocation if a larger request ran first. A 75% reduction in peak scratch requirement does not establish a reduction in resident memory or DRAM traffic. Both paths still expand the same number of weights. Last microbatches below the BLAS threshold can use the ordinary CPU path.

## Generation

The [dot kernels](dots.inc) are selected for single-column Q4_K and Q6_K products with the original Q8_K activations. Both use signed integer dot instructions. Four independent lane sums are combined pairwise and kept as a vector. Scaling those lanes before reducing to a single integer avoids serial extraction of individual group sums.

* For Q4_K, in each 256-value block compute the exact integer products Σᵢ sᵢ Σⱼ qᵢⱼ aᵢⱼ and Σᵢ mᵢ Σⱼ aᵢⱼ. Each group spans 32 values. Subtract the scaled minimum contribution first, then add the scaled product as in the reference. The absolute product sum is bounded by 256 × 63 × 15 × 128, below the signed 32-bit limit.
* For Q6_K, center each code by subtracting 32 in the signed byte lane. This folds the separate zero-point correction into the dot operation. The scaled integer sum is bounded by 256 × 128 × 32 × 128, also below the signed 32-bit limit. Apply each superblock's FP32 scale in reference order.

These operations do not skip any dense layer or quantize the model again. The kernels still stream essentially all active matrix weights once per single-token step. For a 4× improvement, eliminating scratch traffic alone is unlikely to suffice. Future work could amortize projection loads across several positions **verified by Qwen**. Earlier 3B experiments found that verification and rejected drafts could erase any savings.

## Validation

[Direct tests](test.cc) exercise both unpackers and both dot kernels on deterministic nontrivial packed bytes, including subnormals, signed zeros and extreme finite FP16 scales. Widths are 256, 2,048 and 11,008. The test compares FP32 memory bitwise to the reference. The full-model runs independently save all greedy IDs and an order-sensitive 64-bit rolling fingerprint of the bit patterns in each vocabulary row. A matching fingerprint is evidence, with collision risk. It does not prove that intermediate hidden states are identical or that all possible requests will agree. Outputs can diverge under different quantized kernels even when token IDs match on short pilots.

Metrics use synchronous wall time from the client sending the encoded prompt through receipt of the native response. The native timer starts before tokenization and KV clearing. First-token time includes selection and fingerprinting. Subsequent rate divides the number of tokens after the first by the remaining native time. Process creation, disk verification, model load and warmup are excluded from the warm metric. A separate model-load timer includes initialization of the context and thread pool. All timing comparisons charge the same output fingerprinting. The operating system may schedule additional tasks inside Accelerate, and other processes were active.

## Where the bytes go

The [GGUF inventory](results/weights.csv) uses a [header-only reader](weights.cc). For a single generated token, the dense projection tensors span 1,922,979,840 bytes, excluding embedding lookup, vector parameters, activations and KV. Of this, 1,474,191,360 bytes (76.66%) are in feed-forward matrices, 193,536,000 in attention projections and 255,252,480 in the output head. A 4× increase over the paired 20.06 tokens/s decode control would imply about 154.3 GB/s of **logical** weight consumption if each generated token still needs its own complete sweep. This is a conditional accounting identity. It supplies neither a DRAM counter reading nor a physical impossibility result. The largest opportunity is reducing the number of feed-forward matrix loads per accepted model token.

The [GGML source archive](https://github.com/ggml-org/llama.cpp/tree/b13550) provides the existing CPU dispatch and Apple BLAS implementation. The new [dot path](dots.inc), [unpack path](unpack.inc) and [strip implementation](tile.inc) are built into local libraries. The original release files remain intact.
