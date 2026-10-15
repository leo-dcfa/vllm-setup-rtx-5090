# vLLM model lifecycle — rtx-5090-linux (single RTX 5090, 32 GB), Docker (cu130)
#
# Runs vLLM in Docker using the Blackwell cu130 NIGHTLY image, which ships
# PREBUILT sm_120 (RTX 5090) NVFP4 kernels AND — unlike the older frozen
# gemma4-0505-cu130 tag — recognizes sm_120 in the FP4 backend-selection logic,
# so NVFP4 runs on the NATIVE FlashInfer-CUTLASS FP4 path instead of the Marlin
# weight-only fallback (which forfeits FP4 tensor-core FLOPS and has a
# negative-scale gibberish bug on sm_12x). No runtime JIT compilation.
# ONE model at a time (single 32 GB GPU): every `up-*` target stops whatever is
# running, then launches a container serving an OpenAI-compatible API on
# 127.0.0.1:8000.
#
#   make up-qwen3.8-27b        # 27B hybrid Mamba, AWQ-INT4 (vision), 160K ctx
#   make up-gemma-4-26b-a4b    # Gemma 4 26B-A4B NVFP4, 256K ctx (Forcebench)
#   make up-gemma-4-31b-qat    # Gemma 4 31B QAT W4A16, 128K ctx (Forcebench)
#   make up-minicpm-v-4.7      # MiniCPM-V 4.7 35B-A3B int4 (vision MoE), 64K ctx, pinned image
#   make up-muse-glimmer-30b   # Muse Glimmer 30B dense, NVFP4/FP8 mixed, 128K ctx (Forcebench)
#   (qwen3.6-27b retired 2026-08-24 — see the commented block below to restore)
#   (35B MoE target is dropped — see the commented block below for why/how to restore)
#   make down                  # stop + free the GPU
#   make logs / status / health
#
# Image is pinned via VLLM_IMAGE in .env (default below). Native sm_120 NVFP4
# needs a current build. BEWARE: the cu130-nightly tag upstream is DEAD (frozen
# 2026-04-23) — the rolling tag is now plain "nightly", and `docker pull` must be
# run explicitly (a locally cached tag is never re-pulled, so "nightly" rots
# silently; symptom: brand-new quants fail weight loading, e.g. missing
# lm_head.weight_scale). Run `make pull` to refresh. HF weights are shared from
# the host cache (~/.cache/huggingface); the torch.compile cache is shared from
# ~/.cache/vllm so cold starts don't recompile every launch.
# Prereq: Docker + NVIDIA Container Toolkit (already set up on this box).

#
# Image refreshed 2026-09-07 -> the 2026-09-06 nightly (vllm 0.28.1rc1, FlashInfer
# 0.6.18, torch 2.13): FlashInfer XQA decode is now selected on sm_120 (boot log
# says `decode_backend=xqa`, was flashinfer-native) and MTP spec decode captures
# FULL CUDA graphs (was forced PIECEWISE). Measured on qwen3.8-27b, count-to-300
# via the proxy: decode 153 -> 162 tok/s short prompt, 146 -> 157 tok/s at 31K
# ctx, uncached prefill 2.9K -> 3.4K tok/s. Modest because the model is hybrid
# Mamba (XQA only touches the full-attention layers). The previous image is kept
# as vllm/vllm-openai:nightly-20260711; boot it WITHOUT editing .env with
#   VLLM_IMAGE=vllm/vllm-openai:nightly-20260711 make up-qwen3.8-27b ENV_FILE=/dev/null
# (ENV_FILE=/dev/null skips sourcing .env, whose VLLM_IMAGE would otherwise win).

SHELL      := /usr/bin/env bash
PORT       := 8000
NAME       := vllm-local
IMAGE      := vllm/vllm-openai:nightly   # override with VLLM_IMAGE in .env
HF_CACHE   := $(HOME)/.cache/huggingface
VLLM_CACHE := $(HOME)/.cache/vllm
ENV_FILE   := $(CURDIR)/.env

# Common flags every model shares. --host 0.0.0.0 inside the container; the port
# is published to 127.0.0.1 on the host, so it stays local-only.
# --kv-cache-dtype fp8 ~doubles KV headroom (=> more context); prefix caching
# reuses shared prompt prefixes across requests.
SERVE_COMMON = --host 0.0.0.0 --port $(PORT) --kv-cache-dtype fp8 --enable-prefix-caching

# MTP self-speculative decoding (draft head baked into the checkpoint).
# Kept in a variable because the JSON commas would split $(call ...) arguments.
MTP_SPEC := --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'
MINICPM_MM := --limit-mm-per-prompt '{"image": 4, "video": 0}'

# $(call serve,<model>,<served-name>,<extra flags>[,<image>])
# <image>, when given, wins over VLLM_IMAGE (for a model that needs its own pinned build).
define serve
	@$(MAKE) --no-print-directory down
	@set -a; [ -f $(ENV_FILE) ] && . $(ENV_FILE); set +a; \
	IMG=$(if $(4),$(4),$${VLLM_IMAGE:-$(IMAGE)}); \
	echo "→ $(2) starting in Docker ($$IMG). Weights load from host HF cache — follow: make logs"; \
	docker run -d --name $(NAME) --gpus all --ipc=host --restart unless-stopped \
	  -p 127.0.0.1:$(PORT):$(PORT) \
	  -v $(HF_CACHE):/root/.cache/huggingface \
	  -v $(VLLM_CACHE):/root/.cache/vllm \
	  -e PYTORCH_CUDA_ALLOC_CONF=$${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} \
	  $${HF_TOKEN:+-e HF_TOKEN=$$HF_TOKEN} \
	  $$IMG \
	  $(1) --served-model-name $(2) $(SERVE_COMMON) $(3) >/dev/null \
	  && echo "→ container $(NAME) started (pid inside docker)" \
	  || echo "→ docker run failed"
endef

.DEFAULT_GOAL := help

## ----------------------------------------------------------------------------
## Model targets (each replaces whatever is currently loaded)
## ----------------------------------------------------------------------------

# --max-model-len is set to the checkpoints' NATIVE max (262144). The full-
# attention Qwen models may not fit 256K of KV on 32 GB — if startup fails with
# "max seq len (262144) is larger than the maximum number of tokens that can be
# stored in KV cache (N)", set --max-model-len to N (measured ceilings below).

# RETIRED 2026-08-24 — qwen3.6-27b, superseded by up-qwen3.8-27b below.
# Was unsloth/Qwen3.6-27B-NVFP4 (~23GB mixed FP8-attn + NVFP4-MLP, MTP spec
# decode, --language-model-only). Measured facts if it ever comes back: ctx
# ceiling 131072 @ util 0.94 (137,600 per-request; 163840 does NOT fit; at util
# 0.90 only ~99K), needs the current "nightly" image (older builds miss
# quantized lm_head support), hybrid-Mamba caps (--max-num-seqs 2,
# --max-num-batched-tokens 2048) — constraints carried forward in the qwen3.8
# target and README. To restore:
# .PHONY: up-qwen3.6-27b
# up-qwen3.6-27b: ## 27B hybrid Mamba — unsloth/Qwen3.6-27B-NVFP4 (~23GB, FP8 attn + NVFP4 MLP, MTP spec decode)
# 	$(call serve,unsloth/Qwen3.6-27B-NVFP4,qwen3.6-27b,--max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.94 --reasoning-parser qwen3 --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_xml $(MTP_SPEC))

.PHONY: up-qwen3.8-27b
up-qwen3.8-27b: ## 27B hybrid Mamba — cyankiwi/Qwen3.8-27B-AWQ-INT4 (~21GB, W4A16 G32, MTP spec decode)
	# Swapped from gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090 (2026-08-23, Leo):
	# AWQ-INT4 W4A16 group-32 in compressed-tensors format — auto-detected, so no
	# --quantization flag and no --trust-remote-code (in-tree arch). Weights ~21GB
	# on disk vs NVFP4 18.8GB loaded: ~2GB less KV room, so the NVFP4 ceiling
	# (225280) does NOT fit — 163840 is the conservative first setting, ceiling
	# NOT yet measured; raise toward ~180K if the fit-check allows, or restore
	# --language-model-only (~1.1GiB back) for more. Vision stays ENABLED for
	# parity with the NVFP4 target. MTP head is retained by this quant
	# (mtp_num_hidden_layers in config) so $(MTP_SPEC) stays. W4A16 runs int4
	# weight-only kernels (marlin/machete auto-pick) — the sm_12x FP4-Marlin
	# gibberish bug does not apply to int4.
	# Kept: util 0.94, --max-num-seqs 2, --max-num-batched-tokens 2048 (hybrid
	# Mamba constraints, see README + retired-qwen3.6 notes above). First-boot profiling flake
	# (stale memory right after teardown) applies here too: let the restart
	# policy retry before chasing fit-check failures in the logs.
	$(call serve,cyankiwi/Qwen3.8-27B-AWQ-INT4,qwen3.8-27b,--max-model-len 163840 --max-num-seqs 2 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.94 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml $(MTP_SPEC))

# DROPPED — 35B hybrid attn+SSM MoE. The nvidia/Qwen3.6-35B-A3B-NVFP4 checkpoint
# OOMs at ~30GB during init on this 32GB card, and is redundant next to the
# dense 27B-NVFP4 (better quality + longer context) and gemma4-26b. It CAN run on
# a single 5090 (~96K ctx, ~117 tok/s) — but only via the RedHatAI checkpoint plus
# the experimental Mamba-prefix-caching path. To restore, uncomment and use:
#   nvidia repo -> RedHatAI/Qwen3.6-35B-A3B-NVFP4 (needs ~18GB download)
#   flags: --max-model-len 98304 --max-num-seqs 2 --max-num-batched-tokens 8192 \
#          --gpu-memory-utilization 0.94 --enable-expert-parallel \
#          --reasoning-parser qwen3 --language-model-only \
#          --enable-auto-tool-choice --tool-call-parser qwen3_xml
# .PHONY: up-qwen3.6-35b-a3b
# up-qwen3.6-35b-a3b: ## 35B hybrid attn+SSM MoE — RedHatAI/Qwen3.6-35B-A3B-NVFP4 (~96K ctx)
# 	$(call serve,RedHatAI/Qwen3.6-35B-A3B-NVFP4,qwen3.6-35b-a3b,--max-model-len 98304 --max-num-seqs 2 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.94 --enable-expert-parallel --reasoning-parser qwen3 --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_xml)

# Gemma 4 for Forcebench (2026-10-06, Leo): served under the names the Forcebench model configs
# call (gemma-4-26b-a4b, gemma-4-31b-qat), with the gemma4 reasoning parser — without it the
# thinking lands in the answer text and breaks answer extraction. Not in LiteLLM or the
# dashboard catalog (the old gemma4-26b entry retired 2026-08-29 stays retired); Forcebench
# calls the backend directly. Sliding-window attention gives cheap KV, so the 26B MoE holds
# its full native 256K ctx on 32 GB.
.PHONY: up-gemma-4-26b-a4b
up-gemma-4-26b-a4b: ## 26B MoE — nvidia/Gemma-4-26B-A4B-NVFP4 (Forcebench)
	$(call serve,nvidia/Gemma-4-26B-A4B-NVFP4,gemma-4-26b-a4b,--max-model-len 262144 --gpu-memory-utilization 0.92 --language-model-only --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4)

.PHONY: up-gemma-4-31b-qat
up-gemma-4-31b-qat: ## 31B dense — google/gemma-4-31B-it-qat-w4a16-ct (QAT W4A16, Forcebench)
	$(call serve,google/gemma-4-31B-it-qat-w4a16-ct,gemma-4-31b-qat,--max-model-len 131072 --gpu-memory-utilization 0.92 --language-model-only --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4)

# MiniCPM-V 4.7 35B-A3B (2026-10-13, Leo): OpenBMB's vision MoE on the Qwen3.5 MoE backbone, for
# Forcebench and as a homelab vision model. Recipe: tonyd2wild/MiniCPM-V-4.7-35B-A3B-2x-RTX-3090
# (reviewed 2026-10-13, @35be357), adapted from TP2 on 2x 3090 to one 5090. Needs three things the
# other targets do not, all prepared by minicpm47/fetch.sh:
#   - vLLM support landed after v0.31.0 (PR #58674), so it runs its own image: the pinned cu129
#     nightly minus torchcodec (CUDA-13-linked, kills startup), local/vllm-minicpm47:fe4df3d.
#   - the official int4 repo's configs point at remote code it does not ship; fix_configs.py strips
#     the auto_map entries and maps the 4.7 processor classes to 4.6, so no --trust-remote-code.
#     Weights live in a plain local dir inside the HF cache mount (the edits would otherwise
#     write through the hub cache's blob links).
#   - the qwen3_coder tool parser and qwen3 reasoning parser (thinking on by default;
#     chat_template_kwargs enable_thinking false turns it off).
# KV stays bf16 (--kv-cache-dtype auto overrides SERVE_COMMON's fp8) so int4 here and the bf16
# lane on a Spark differ only in the weights. Memory is tight: at 131072 ctx / util 0.92 / 8 seqs /
# 8 images + 1 video only 1.99 GiB was left for KV (2.56 GiB needed, ~20 KB a token), so 64K ctx
# (Forcebench needs <= ~42K), util 0.94, 4 seqs, 4 images and no video.
.PHONY: up-minicpm-v-4.7
up-minicpm-v-4.7: ## 35B-A3B vision MoE — openbmb/MiniCPM-V-4.7-35B-A3B-int4 (Forcebench, pinned nightly)
	$(call serve,/root/.cache/huggingface/local/MiniCPM-V-4.7-35B-A3B-int4,minicpm-v-4.7,--max-model-len 65536 --max-num-seqs 4 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.94 --kv-cache-dtype auto $(MINICPM_MM) --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3,local/vllm-minicpm47:fe4df3d)

# Muse Glimmer 30B (2026-10-16, Leo): Meta's open-weight dense agentic model (Apache-2.0), for Forcebench.
# NVIDIA's ModelOpt AutoQuant checkpoint: mixed NVFP4 W4A16 / FP8 / BF16, ~6.6 bits a weight, 24.7 GB
# with the BF16 vision tower; pinned to the revision the Forcebench config was run on. vLLM 0.30 has the
# arch and both muse_glimmer parsers. KV stays bf16 (--kv-cache-dtype auto, as NVIDIA evaluated it); it
# is cheap anyway, 2 KV heads and only 13 of 52 layers global (the rest a 2048-token window). Text-only,
# like the other Forcebench targets. Meta's DFlash drafter (Muse-Glimmer-30B-assistant, 5 GB BF16) does
# not fit beside it on 32 GB. Effort = chat_template_kwargs reasoning_strength low/medium/high/xhigh
# (template default high); there is no thinking-off switch. Not in LiteLLM: Forcebench calls it directly.
.PHONY: up-muse-glimmer-30b
up-muse-glimmer-30b: ## 30B dense — nvidia/Muse-Glimmer-30B-NVFP4 (mixed NVFP4/FP8, Forcebench)
	$(call serve,nvidia/Muse-Glimmer-30B-NVFP4,muse-glimmer-30b,--revision 47818374517751c48c55cde2621594926b1888b6 --max-model-len 131072 --max-num-seqs 8 --gpu-memory-utilization 0.92 --kv-cache-dtype auto --language-model-only --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer)

## ----------------------------------------------------------------------------
## Lifecycle / observability
## ----------------------------------------------------------------------------

.PHONY: pull
pull: ## Refresh the vLLM image (docker never re-pulls a cached tag on its own)
	@set -a; [ -f $(ENV_FILE) ] && . $(ENV_FILE); set +a; \
	IMG=$${VLLM_IMAGE:-$(IMAGE)}; \
	docker pull $$IMG && docker inspect $$IMG --format 'image built: {{.Created}}'

.PHONY: down
down: ## Stop + remove the running vLLM container (frees the GPU)
	@docker rm -f $(NAME) >/dev/null 2>&1 && echo "→ stopped $(NAME)" || echo "→ nothing running"

.PHONY: logs
logs: ## Follow the container log
	@docker logs -f $(NAME)

.PHONY: status
status: ## Show running container + served model + GPU usage
	@docker ps --filter name=$(NAME) --format '  container: {{.Names}}  {{.Status}}' | grep . || echo "  container: not running"
	@echo "served model:"; curl -s -m 5 http://127.0.0.1:$(PORT)/v1/models | (command -v jq >/dev/null && jq -r '.data[].id' || cat) 2>/dev/null || echo "  (endpoint not up)"
	@echo "gpu:"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

.PHONY: health
health: ## One-shot health check (HTTP code)
	@curl -s -m 5 -o /dev/null -w "health: %{http_code}\n" http://127.0.0.1:$(PORT)/health

.PHONY: help
help: ## List targets
	@grep -hE '^[a-zA-Z0-9._-]+:.*?## ' $(MAKEFILE_LIST) \
	  | sort | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'
