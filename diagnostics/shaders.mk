include ext/citron/shaders.mk

.PHONY: diagnostics
DIAGNOSTIC_SHADERS = decode f32_matvec iq4_xs_matvec moe \
    q8_matvec qwen4_control_down qwen4_control_gate qwen4_expert_down \
    qwen4_expert_down_packed qwen4_expert_fused qwen4_expert_gate qwen4_expert_merge \
    qwen4_expert_serial qwen4_expert_tile8 qwen4_ffn_down_grouped qwen4_ffn_gate_expert_major \
    qwen4_ffn_gate_grouped qwen4_ffn_gate_rows4 qwen4_ffn_gate_stream qwen4_routed_prompt \
    read_bandwidth
# These experimental scalar kernels may be recorded into a wide prefill graph.
EXPERIMENTAL_GRAPH_SHADERS = $(filter qwen4_control_% qwen4_expert_% qwen4_ffn_%,$(filter-out qwen4_expert_tile8,$(DIAGNOSTIC_SHADERS)))
diagnostics: $(addprefix build/workspace/,$(addsuffix .spv,$(EXPERIMENTAL_GRAPH_SHADERS)))
diagnostics: all $(addprefix build/,$(addsuffix .spv,$(DIAGNOSTIC_SHADERS)))

build/q8_matvec.spv: diagnostics/shaders/matvec.comp | build
	$(GLSLC) -Ishaders -O $< -o $@

build/iq4_xs_matvec.spv: diagnostics/shaders/matvec.comp | build
	$(GLSLC) -Ishaders -O -DIQ4_XS $< -o $@

build/decode.spv: shaders/decode.comp | build
	$(GLSLC) -Ishaders -O $< -o $@

build/f32_matvec.spv: diagnostics/shaders/matvec.comp | build
	$(GLSLC) -Ishaders -O -DF32_WEIGHT $< -o $@

build/moe.spv: diagnostics/shaders/moe.comp | build
	$(GLSLC) -Ishaders -O $< -o $@

build/decode.spv: shaders/token_dispatch.glsl

build/read_bandwidth.spv: diagnostics/shaders/read_bandwidth.comp | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O $< -o $@

build/qwen4_ffn_gate_stream.spv: shaders/qwen4_ffn_gate.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DSTREAM_GATE $< -o $@

build/qwen4_ffn_gate_rows4.spv: shaders/qwen4_ffn_gate.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DEXPERT_GROUP -DFOUR_ROWS $< -o $@

build/qwen4_ffn_gate_expert_major.spv: shaders/qwen4_ffn_gate.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DEXPERT_MAJOR $< -o $@

build/qwen4_ffn_%_grouped.spv: shaders/qwen4_ffn_%.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DEXPERT_GROUP $< -o $@

build/qwen4_control_gate.spv: diagnostics/shaders/qwen4_dispatch_control.comp | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DGROUP_THREADS=128 $< -o $@
build/qwen4_control_down.spv: diagnostics/shaders/qwen4_dispatch_control.comp | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DGROUP_THREADS=256 $< -o $@

build/qwen4_expert_gate.spv: shaders/qwen4_ffn_gate.comp shaders/qwen4_gate_row.glsl shaders/qwen4_gate_select.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DSINGLE_GATE $< -o $@
build/qwen4_expert_down.spv: diagnostics/shaders/qwen4_expert_down.comp diagnostics/shaders/qwen4_local_dot.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O $< -o $@
build/qwen4_expert_down_packed.spv: diagnostics/shaders/qwen4_expert_down.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DPACKED_HIDDEN $< -o $@

build/qwen4_expert_serial.spv: diagnostics/shaders/qwen4_expert_fused.comp diagnostics/shaders/qwen4_local_dot.glsl shaders/qwen4_gate_row.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O -DORDERED_EXPERTS $< -o $@
build/qwen4_expert_fused.spv: diagnostics/shaders/qwen4_expert_fused.comp diagnostics/shaders/qwen4_local_dot.glsl shaders/qwen4_gate_row.glsl shaders/qwen4_gate_select.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O $< -o $@
build/qwen4_expert_merge.spv: diagnostics/shaders/qwen4_expert_merge.comp | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O $< -o $@

build/qwen4_ffn_gate_rows4.spv build/qwen4_ffn_gate_grouped.spv build/qwen4_ffn_gate_expert_major.spv build/qwen4_ffn_gate_stream.spv: shaders/qwen4_gate_row.glsl shaders/qwen4_gate_select.glsl

build/decode.spv: shaders/wave_sum64.glsl

build/qwen4_routed_prompt.spv: shaders/qwen4_routed_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	$(GLSLC) -Ishaders --target-env=vulkan1.3 -O $< -o $@

HIPCC ?= hipcc
build/bench-cu-split: diagnostics/bench_cu_split.hip | build
	$(HIPCC) -O3 --offload-arch=gfx1100 $< -o $@
