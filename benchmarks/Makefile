.PHONY: run run-ane run-ane-stacked run-ane-weights run-ane-weights-reuse run-ane-weights-original
CFLAGS = -O2 -Wall -Wextra -Werror -fobjc-arc -DACCELERATE_NEW_LAPACK
FRAMEWORKS = -framework Foundation -framework Accelerate -framework Metal -framework MetalPerformanceShaders

run: build/ffn_gradients
	./build/ffn_gradients

build/ffn_gradients: ffn_gradients.m Makefile
	mkdir -p build
	xcrun clang $(CFLAGS) $(FRAMEWORKS) $< -o $@

run-ane: build/ffn_gradients_ane
	./build/ffn_gradients_ane

run-ane-stacked: build/ffn_gradients_ane
	./build/ffn_gradients_ane --stack

build/ffn_gradients_ane: ffn_gradients.m ffn_ane.h Makefile ../vendor/ANE/training/ane_runtime.h
	mkdir -p build
	xcrun clang $(CFLAGS) $(FRAMEWORKS) -framework IOSurface -DWITH_ANE \
		-isystem ../vendor/ANE/training $< -o $@

run-ane-weights: build/ffn_weights
	./build/ffn_weights --tanh --vdsp

run-ane-weights-reuse: build/ffn_weights
	./build/ffn_weights --tanh --vdsp --reuse

run-ane-weights-original: build/ffn_weights
	./build/ffn_weights

ANE = ../vendor/ANE/training
FFN_HEADERS = ffn_bench.h Makefile \
		$(ANE)/stories_mil.h $(ANE)/stories_io.h $(ANE)/stories_config.h \
		$(ANE)/training_dynamic/mil_dynamic.h $(ANE)/training_dynamic/io.h \
		$(ANE)/training_dynamic/config.h $(ANE)/training_dynamic/cpu_ops.h
build/ffn_weights: ffn_weights.m ffn_static.m $(FFN_HEADERS)
	mkdir -p build
	xcrun clang $(CFLAGS) -framework Foundation -framework Accelerate -framework IOSurface \
		-isystem $(ANE) ffn_weights.m ffn_static.m -o $@

.PHONY: run-ane-backward run-ane-backward-reuse run-ane-chain run-ane-chain-auto
run-ane-backward: build/ffn_backward
	./build/ffn_backward

run-ane-backward-reuse: build/ffn_backward
	./build/ffn_backward --reuse

run-ane-chain: build/ffn_backward
	./build/ffn_backward --chain

run-ane-chain-auto: build/ffn_backward
	./build/ffn_backward --chain varied auto

.PHONY: run-ane-stability run-ane-stability-time run-ane-dw13 run-ane-dw13-direct
run-ane-stability: build/ffn_backward
	./build/ffn_backward --stability bands

run-ane-stability-time: build/ffn_backward
	@./build/ffn_backward --time-stability

run-ane-dw13: build/ffn_backward
	@./build/ffn_backward --time-dw13

run-ane-dw13-direct: build/ffn_backward
	@./build/ffn_backward --stability direct

.PHONY: run-ane-dw2 run-ane-dw2-direct run-ane-dw2-gate16
run-ane-dw2: build/ffn_backward
	@./build/ffn_backward --time-dw2

run-ane-dw2-direct: build/ffn_backward
	@./build/ffn_backward --stability direct2

run-ane-dw2-gate16: build/ffn_backward
	@./build/ffn_backward --stability gate16

.PHONY: run-ane-dh run-ane-dh-copy run-ane-dh-shared
run-ane-dh: build/ffn_backward
	@./build/ffn_backward --time-dh

run-ane-dh-copy: build/ffn_backward
	@./build/ffn_backward --stability copy16

run-ane-dh-shared: build/ffn_backward
	@./build/ffn_backward --stability shared16

.PHONY: run-ane-h run-ane-h-copy run-ane-h-shared
run-ane-h: build/ffn_backward
	@./build/ffn_backward --time-h

run-ane-h-copy: build/ffn_backward
	@./build/ffn_backward --stability hcopy16

run-ane-h-shared: build/ffn_backward
	@./build/ffn_backward --stability hshared16

.PHONY: run-ane-gate run-ane-gate-shared run-ane-gate-split run-ane-gate-split-check
run-ane-gate: build/ffn_backward
	@./build/ffn_backward --time-gate

run-ane-gate-shared: build/ffn_backward
	@./build/ffn_backward --stability gshared16

run-ane-gate-split: build/ffn_backward
	@./build/ffn_backward --time-gate-split

run-ane-gate-split-check: build/ffn_backward
	@./build/ffn_backward --stability gsplit16

.PHONY: run-ane-gate-packed run-ane-gate-packed-check
run-ane-gate-packed: build/ffn_backward
	@./build/ffn_backward --time-gate-packed

run-ane-gate-packed-check: build/ffn_backward
	@./build/ffn_backward --stability gpacked16

.PHONY: run-ane-sum run-ane-sum-direct run-ane-sum-first
run-ane-sum: build/ffn_backward
	@./build/ffn_backward --time-sum

run-ane-sum-direct: build/ffn_backward
	@./build/ffn_backward --stability sum16

run-ane-sum-first: build/ffn_backward
	@./build/ffn_backward --stability first16

.PHONY: run-ane-dx run-ane-dx-direct run-ane-dx-first
run-ane-dx: build/ffn_backward
	@./build/ffn_backward --time-dx

run-ane-dx-direct: build/ffn_backward
	@./build/ffn_backward --stability dx16

run-ane-dx-first: build/ffn_backward
	@./build/ffn_backward --stability dxfirst16

.PHONY: run-ane-dy run-ane-dy-copy run-ane-dy-dual run-ane-dy-shared run-ane-dy-shared-check
run-ane-dy: build/ffn_backward
	@./build/ffn_backward --time-dy

run-ane-dy-copy: build/ffn_backward
	@./build/ffn_backward --stability dycopy16

run-ane-dy-dual: build/ffn_backward
	@./build/ffn_backward --stability dydual16

run-ane-dy-shared: build/ffn_backward
	@./build/ffn_backward --time-dy-shared

run-ane-dy-shared-check: build/ffn_backward
	@./build/ffn_backward --stability dyshared16

.PHONY: run-ane-dy-scale run-ane-dy-scale-check
run-ane-dy-scale: build/ffn_backward
	@./build/ffn_backward --time-dy-scale

run-ane-dy-scale-check: build/ffn_backward
	@./build/ffn_backward --stability dyscale16

.PHONY: run-ane-dy-peak run-ane-dy-peak-check
run-ane-dy-peak: build/ffn_backward
	@./build/ffn_backward --time-dy-peak

run-ane-dy-peak-check: build/ffn_backward
	@./build/ffn_backward --stability dypeak16

.PHONY: run-ane-dy-read run-ane-dy-read-check
run-ane-dy-read: build/ffn_backward
	@./build/ffn_backward --time-dy-read

run-ane-dy-read-check: build/ffn_backward
	@./build/ffn_backward --stability dyread16

.PHONY: run-ane-dy-band run-ane-dy-band-check
run-ane-dy-band: build/ffn_backward
	@./build/ffn_backward --time-dy-band

run-ane-dy-band-check: build/ffn_backward
	@./build/ffn_backward --stability dyband16

.PHONY: run-ane-days run-ane-stories-days
run-ane-days: build/ffn_backward
	@./build/ffn_backward --time-days

run-ane-stories-days: build/ffn_backward
	@./build/ffn_backward --train-stories-days ../models/stories110M.bin \
		$(ANE)/tinystories_data00.bin ../models/tokenizer.bin

.PHONY: run-ane-stories
run-ane-stories: build/ffn_backward
	@./build/ffn_backward --train-stories ../models/stories110M.bin \
		$(ANE)/tinystories_data00.bin ../models/tokenizer.bin

build/ffn_backward: ffn_backward.m ffn_stories.h ../cli/tokenizer.h ffn_backward_mil.h ffn_chain.h ffn_dw13.h ffn_stability.h ffn_stability_time.h ffn_static.m $(FFN_HEADERS)
	mkdir -p build
	xcrun clang $(CFLAGS) -framework Foundation -framework Accelerate -framework IOSurface \
		-isystem $(ANE) ffn_backward.m ffn_static.m -o $@

build/github_ffn.inc: ffn_github_source.py ../cli/main.m $(ANE)/stories_cpu_ops.h $(FFN_HEADERS)
	mkdir -p build
	python3 ffn_github_source.py > $@.tmp && mv $@.tmp $@

build/ffn_github: ffn_github.m ffn_github_cli.m build/github_ffn.inc build/ffn_backward
	xcrun clang $(CFLAGS) -framework Foundation -framework Accelerate -framework IOSurface \
		-isystem $(ANE) ffn_github.m ffn_github_cli.m ffn_static.m -o $@

.PHONY: attention
attention: build/ffn_attention.dylib
	python3 -B ffn_attention_mil.py

build/ffn_attention.dylib: ffn_attention.m ffn_prefix.h ffn_standard.m ffn_reuse.m build/ffn_backward
	xcrun clang $(CFLAGS) -dynamiclib -framework Foundation -framework Accelerate -framework IOSurface \
		-isystem $(ANE) ffn_attention.m ffn_static.m -o $@

.PHONY: apple
apple: build/ffn_apple.dylib

build/ffn_apple.dylib: ffn_apple.m ffn_input.h ffn_energy.h ffn_prefix.h ffn_standard.m ffn_reuse.m build/ffn_backward
	xcrun clang $(CFLAGS) -dynamiclib -undefined dynamic_lookup \
		-framework Foundation -framework Accelerate -framework IOSurface -framework Metal \
		-isystem $(ANE) -isystem "$$(python3 -B -c 'import sysconfig;print(sysconfig.get_path("include"))')" \
		ffn_apple.m ffn_static.m -o $@
