# NeuralForge · Apple Neural Engine training study

16 December 2026 · [Project](https://github.com/Khaeldur/NeuralForge) · [Earlier Show HN](https://news.ycombinator.com/item?id=47357991)

**Measured** on Stories110M, M3 Ultra, macOS 26.2, MLX 0.32.3. **Modeled** for 18 larger configurations. The large-model tables do not establish device support, expected peak memory, speedups or answer quality.

| Language | Study | 18 configurations, 4 training modes, 11 memory budgets |
|---|---|---|
| English | [Could a 96 GiB Mac fine-tune a 70B model overnight?](article-en.md) | [Tables and model sources](tables-en.md) |
| Lietuvių | [Ar 96 GiB „Mac“ galėtų per naktį pritaikyti 70 mlrd. parametrų modelį?](modeliai-lt.md) | [Lentelės ir modelių šaltiniai](tables-lt.md) |

## Check the measurements offline

Run `python3 -B benchmarks/verify_archive.py` from the repository root with Python 3.11 or newer. This read-only check uses the standard library. It rebuilds the two learning-rate comparisons from the four recorded logs and compares the results with the archived CSVs. It checks consistency against the stored window manifest. It cannot verify the original corpus bytes or run the hardware again.

For a new hardware run, see the [256-step protocol](../../benchmarks/ffn-stream-lr3.md), [training script](../../benchmarks/ffn_stream.py) and [Makefile](../../benchmarks/Makefile). The original setup used MLX 0.32.3, Apple development tools, Metal, private ANE interfaces and system energy counters. Input files are excluded from Git. The benchmark reads `models/stories110M.bin`, `models/tokenizer.bin` and `vendor/ANE/training/tinystories_data00.bin`. The [data checks](../../benchmarks/ffn_apple.py) and [weight checks](../../benchmarks/ffn_sizes.py) identify the expected files. Verify the corpus path separately from the CLI download directory.

## Follow the experiments

| Question | Report and measurement files |
|---|---|
| Can we update FFN weights without compiling each new set? | [Dynamic weights](../../benchmarks/ffn-weights.md), [backward pass](../../benchmarks/ffn-backward.md), [stability](../../benchmarks/ffn-stability.md) |
| Which optimizations helped across models? | [Three Stories sizes](../../benchmarks/ffn-reuse.md), [comparison with March](../../benchmarks/ffn-days.md), [MLX and Accelerate](../../benchmarks/ffn-standard.md) |
| What moved to ANE? | [Metal input](../../benchmarks/ffn-input.md), [fixed QKV](../../benchmarks/ffn-qkv.md), [RoPE](../../benchmarks/ffn-rope.md), [SDPA](../../benchmarks/ffn-sdpa.md), [output projection](../../benchmarks/ffn-wo.md) |
| How did quality and energy change? | [MLX-LM and PyTorch MPS](../../benchmarks/ffn-tools.md), [256 steps at 1e-5](../../benchmarks/ffn-stream.md), [repeat at 3e-6](../../benchmarks/ffn-stream-lr3.md) |

The [complete index](../../benchmarks/README.md) includes the earlier microbenchmarks. Different experiments use different scopes and baselines.

## Recalculate the theoretical scenarios

Run `python3 -B calculate.py` from this directory. The script uses the Python standard library and [model dimensions](models.csv). It regenerates both tables and [792 scenarios](scenarios.csv) locally. Its only measured timing input is the optimized MLX mean of 4.5625414635 seconds for 256 steps. The source configurations supply matrix dimensions only. Models, training data and hardware runners are outside this package.

- `full32` trains all parameters with FP32 Adam. `ffn32` updates FFN parameters only. `lora16` and `lora4` use rank-16 adapters on every FFN projection with a frozen 16-bit or selectively quantized 4-bit base.
- Time columns are hypothetical compute estimates even when state exceeds the memory budget. The same timing formula is used at every RAM tier. Varying memory here does not simulate different chips.
- Percentage columns assume a working runtime and ten equally likely jobs from one to ten million tokens. A blank indicates that state alone exceeds the assumed budget. A zero means no selected job met the deadline under the stated assumptions.
- The 0.5×, 1× and 2× factors change effective work per second. They describe sensitivity to an assumption. They carry no probability weights.

## Measurement files

[First order](../../benchmarks/ffn-stream-lr3-2026-12-16.csv) and [reverse order](../../benchmarks/ffn-stream-lr3-2026-12-16-repeat.csv) contain one row per 256-step training run. For each mode, average `ms` and divide by 1,000 for seconds. Sum `cpu_mj`, `gpu_mj`, `ane_mj` and `dram_mj` per row, then average and divide by 1,000 for joules. Match pairs by file and pair number.

- [Summary](../../benchmarks/ffn-stream-lr3-2026-12-16-summary.csv) and [paired differences](../../benchmarks/ffn-stream-lr3-2026-12-16-pairs.csv) include two run orders and their aggregate, labeled `both`. The control is `fused`. The direct ANE prefix is `sdpa_table`. The setup columns add incremental hybrid preparation only.
- [Learning rates](../../benchmarks/ffn-stream-lr3-2026-12-16-rates.csv), [quality](../../benchmarks/ffn-stream-lr3-2026-12-16-quality.csv), [window-level comparison summary](../../benchmarks/ffn-stream-lr3-2026-12-16-quality_deltas.csv) and [gradients](../../benchmarks/ffn-stream-lr3-2026-12-16-errors.csv) capture numerical checks. Relative L2 values in the gradient file are fractions. Layer index 0 is the first layer.
- Earlier, separate experiments document [FFN gradient fusion](../../benchmarks/ffn-dw13-2026-12-15.csv), [QKV input buffer sizes](../../benchmarks/ffn-qkv-2026-12-16-summary.csv) and [attention output size](../../benchmarks/ffn-sdpa-2026-12-16-summary.csv). Compare `separate` and `direct` mean `total_ms`, `metal_table` and `fixed_table` in `bank_bytes`, and `rope_table` and `sdpa_table` in `output_bytes_step`, respectively. Their timing changes cannot be added to the final result.
