# Could a 96 GiB Mac fine-tune a 70B model overnight?

It takes 34.73 training tokens per second to process a million tokens in eight hours. That’s the number I would put at the top of a Mac training dashboard. It gives a claim like “overnight fine-tuning” a deadline, a workload and a way to prove it wrong.

I work on [NeuralForge](https://github.com/Khaeldur/NeuralForge), an open-source macOS project exploring direct access to Apple’s Neural Engine. Our latest experiment used **Stories110M on an M3 Ultra**. I used that experiment to build a sizing exercise for 18 larger configurations. **We haven’t trained a 70B model in this experiment.** Here’s what the small model taught us and where the extrapolation gets risky.

## We removed two thirds of an output tensor and saved about five milliseconds across 256 steps

A first-layer attention block can hand three tensors to the GPU — queries, keys and values — or finish attention on the Neural Engine and hand back a single result. With 256 positions, 768 channels and two bytes per value, our three FP16 outputs took 1,152 KiB. One output takes 384 KiB.

Metal prepares the input. One compiled ANE program holds fixed QKV projections, rotates queries and keys using RoPE, and computes causal scaled dot-product attention. The GPU reads the result through a shared IOSurface and applies the output projection. We tried moving that projection too. Its end-to-end benefit was too small to justify keeping it on the ANE.

The other eleven layers, backpropagation and Adam use MLX on the GPU. Only the 56,623,104 feed-forward weights across all twelve layers change. Freezing the first attention block lets us reuse the same ANE program while the feed-forward weights change. The direct ANE path relies on private Apple interfaces. This is a separate research benchmark.

## Why the comparison was close

We used a compiled, asynchronous MLX baseline with fused QKV and paired feed-forward projections. Each run processed the same 256 consecutive updates on distinct 256-token TinyStories windows. Each update inherited the previous weights and Adam moments. We measured eight paired runs across two orders, on macOS 26.2 with MLX 0.32.3.

| Training path | Mean seconds per 256 updates | Energy per run | Warm tokens/s |
|---|---:|---:|---:|
| Optimized MLX | 4.5625 | 490.27 J | 14,364 |
| ANE + MLX, warm | 4.5572 | 487.48 J | 14,381 |
| ANE + MLX, adding incremental setup | 4.8390 | 492.10 J | — |

The hybrid won four of eight timing pairs. Its mean time saving was 0.12%, with a paired bootstrap interval from −0.023% to +0.263%. I wouldn’t claim a speed win.

The energy result was more consistent. Seven pairs favored the hybrid, averaging 0.57% lower energy, with a bootstrap interval from +0.237% to +0.956% saved. These are CPU, GPU, ANE and DRAM counters including other processes. We didn’t measure wall power. The extra setup cost erased both small warm-run advantages for one short job. Common model loading, MLX compilation, warm-up and diagnostics are outside these numbers.

## The most useful finding was a pair of gradient errors

At a learning rate of 3 × 10⁻⁶ the two trained models picked the same next token at all 9,216 evaluation positions. They got 7,236 right. The original model had 7,237 right. At 10⁻⁵ we had dropped to 7,218.

Those nearly identical totals hide movement. Against the starting checkpoint, 25 errors were fixed, 26 new errors appeared and 31 incorrect predictions changed to other incorrect predictions. All four short greedy completions returned to the original text at the end. Both Lithuanian multiple-choice items remained wrong. The change in negative log likelihood was too small to establish an improvement on 36 held-out windows.

In a separate check we compared 36 gradient matrices at each of 256 steps using identical weights. Two crossed our 0.5% relative L2 target. Both were in layer one at step 168. The worst reached 0.583%. A separate probe also exceeded the threshold before training began. Matching final tokens can hide numerical differences that deserve investigation.

## A 70B model has several very different price tags

For [Llama 3.1 70B](https://huggingface.co/unsloth/Llama-3.1-70B/blob/main/config.json), I get about 1,051 GiB to store FP32 weights, gradients and two Adam moments if we train every weight. Updating only feed-forward matrices still takes about 893 GiB with that representation.

Now freeze the base and fit [low-rank adapters](https://arxiv.org/abs/2106.09685) to all three feed-forward projections in each block. Rank 16 gives about 142 million trainable parameters, roughly 0.2% of the base parameter count. State drops to 133.5 GiB with a 16-bit base, or **41.9 GiB with the 4-bit layout below**. The activations, workspaces, compiled programs, temporary copies and operating system still need memory.

These are planning estimates for adapting an existing model. They say nothing about the amount of data required to pretrain one.

| Configuration | Rank-16 adapters + 4-bit base, state only | Illustrative hours per 1M tokens at 1× | Possible reduction in attention output size |
|---|---:|---:|---:|
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) | 0.60 GiB | 0.09 | 50% |
| [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json) | 2.94 GiB | 0.56 | 33% |
| [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) | 6.38 GiB | 1.04 | 33% |
| [Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json) | 10.46 GiB | 1.92 | 29% |
| [Mistral Small 24B](https://huggingface.co/mistralai/Mistral-Small-24B-Base-2501/blob/main/config.json) | 15.23 GiB | 3.13 | 33% |
| [Qwen3 32B](https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json) | 20.65 GiB | 4.40 | 20% |
| [Llama 3.1 70B](https://huggingface.co/unsloth/Llama-3.1-70B/blob/main/config.json) | 41.89 GiB | 9.51 | 20% |
| [Mistral Large 2411](https://huggingface.co/mistralai/Mistral-Large-Instruct-2411/blob/main/config.json) | 67.89 GiB | 16.69 | 14% |
| [Llama 3.1 405B](https://huggingface.co/mlx-community/Meta-Llama-3.1-405B-Instruct-8bit/blob/main/config.json) | 224.52 GiB | 55.02 | 11% |

I reserved 25% of 96 GiB, leaving 72 GiB for persistent training state. That puts 405B out of range immediately. The 123B-class model leaves only about 4 GiB inside that allowance. The last row’s time assumes a machine with sufficient memory. Every row still needs a working implementation.

There’s another reason to be cautious. Grouped-query attention shares keys and values across query heads. With Q query heads and K key/value heads, sending only the attention result reduces the compact output by 2K / (Q + 2K) at equal precision. The 67% reduction measured on Stories110M shrinks to 20% on paper for the 70B configuration. A larger model can give us a smaller opportunity at this particular handoff.

## How to read an overnight probability

Suppose a job is equally likely to require one, two, three or any other whole number of millions of tokens up to ten. Assume the runtime works, memory is sufficient and the work model below holds.

At the reference efficiency, seven out of ten Qwen3 8B jobs finish in eight hours. At half the efficiency, three do. At double the efficiency, all ten do. For Qwen3 32B the same three cases give one, zero and three jobs respectively. For Llama 70B the reference case misses even the smallest overnight job, but two fit in 24 hours.

Those percentages describe the **chosen distribution of job sizes**. There is no measured probability here that a particular Mac will run the model, preserve quality or accelerate training. For a known job, I would simply divide its token count by the available seconds and test against that rate.

## Reproducing the arithmetic

For model width D, FFN width H, depth L, head width A, vocabulary V and sequence S = 256, use F = 3DHL feed-forward weights and B = 2D(Q + K)AL attention projection weights. E contains embeddings, an output matrix if untied and the normalization weights. P = F + B + E. The adapter count R = 3 × 16 × L × (D + H).

The four state estimates in bytes are 16P for full FP32 Adam, 4P + 12F for FFN-only FP32 Adam, 2P + 16R for a frozen FP16 base with adapters, and 0.5625(F + B) + 2E + 16R with quantized projections. The latter assumes two FP16 metadata values per 64 weights. It is an illustrative layout inspired by [quantized adapter training](https://arxiv.org/abs/2305.14314). [MLX-LM provides a practical baseline for a future comparison](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md).

For time, set C = B + 2SQAL + DV. Approximate relative matrix work with 3(F + C) for full training, 3F + 2C for FFN training or 2(F + C) + 3R for adapters. Divide by the Stories110M FFN work estimate of 285,081,600 and multiply by the measured optimized MLX step of 17.82243 ms. Multiply by the number of 256-token steps rounded up. This is the 1× scenario. The model credits no extra speed to the Neural Engine or quantization. It can miss memory pressure, dequantization, recomputation, synchronization and shape-specific performance by a wide margin.

## The first larger experiment I would run

I’d replay step 168 against FP32 and isolate input rounding, projection, rotation and attention one stage at a time. Then I’d try Qwen3 0.6B. It already has a [direct ANE reference implementation upstream](https://github.com/maderix/ANE), and its query width differs from its hidden width. That’s a useful test before scaling up.

For the next dataset, would you prefer a multilingual 8B adapter run or a 32B comparison of 16-bit and 4-bit bases? I’m especially interested in paired measurements that include setup time, peak memory, energy per token and an evaluation set that can catch regressions.
