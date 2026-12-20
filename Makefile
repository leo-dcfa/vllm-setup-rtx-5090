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
# http://NET_IP:8000 (172.31.89.2 by default; see NET_NAME below).
#
#   make up-qwen3.8-27b        # 27B hybrid Mamba, NVIDIA's NVFP4 (vision), 160K ctx — the daily lane
#   make up-inkling-2-mini     # Inkling 2 Mini, official NVFP4/MXFP8 (vision), via Leo's recipe (2026-11-30)
#   make up-qwen3.8-27b-awq    # the same model, cyankiwi's community AWQ-INT4 (Forcebench only)
#   make up-gemma-4-26b-a4b    # Gemma 4 26B-A4B NVFP4, 256K ctx (Forcebench)
#   make up-gemma-4-31b-qat    # Gemma 4 31B QAT W4A16, 128K ctx (Forcebench)
#   make up-muse-glimmer-30b   # Muse Glimmer 30B dense, NVFP4/FP8 mixed, 128K ctx (Forcebench)
#   (minicpm-v-4.7 retired 2026-10-18)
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
# Every lane sits on one Docker network with no route out, at one fixed address (made on first use). Docker
# cannot publish a port from such a network: this machine reaches the lane at URL, nothing else can.
NET_NAME   ?= vllm-lane
NET_SUBNET ?= 172.31.89.0/24
NET_IP     ?= 172.31.89.2
URL        := http://$(NET_IP):$(PORT)
NAME       := vllm-local
IMAGE      := vllm/vllm-openai:nightly   # override with VLLM_IMAGE in .env
HF_HUB     := $(HOME)/.cache/huggingface/hub
SHM_SIZE   ?= 8g
DOCKER_EXTRA ?=
comma := ,
# Persist Triton + CUDA JIT caches per image (2026-11-24 hill-climb, inference-optimisation skill): without them every
# container start recompiled ~200 MB of Triton kernels. Inkling: boot 106 -> 19 s, first short reply 1.45 s -> 31 ms,
# 4K prefill on a fresh boot 675 -> ~15.8k tok/s, 32K 6.3k -> 14.9k, c4 ~250 -> ~320; c1 decode unchanged (same tokens).
# One dir per image tag so two vLLM builds never share compiled kernels. VLLM_JIT=0 turns it off.
# 2026-12-08: the caches now live in the container's one writable folder, STATE_DIR/<image>, mounted at /cache with
# HOME=/cache/home (Triton in ~/.triton, CUDA in ~/.nv, vLLM's own in ~/.cache). VLLM_JIT=0 makes /cache a tmpfs.
STATE_DIR  ?= $(HOME)/.cache/vllm-local
VLLM_JIT   ?= 1
ENV_FILE   := $(CURDIR)/.env

# Common flags every model shares. --host 0.0.0.0 inside the container; no port is
# published, the lane is reached at its own address on NET_NAME from this machine only.
# --kv-cache-dtype fp8 ~doubles KV headroom (=> more context); prefix caching
# reuses shared prompt prefixes across requests.
SERVE_COMMON = --host 0.0.0.0 --port $(PORT) --kv-cache-dtype fp8 --enable-prefix-caching

# MTP self-speculative decoding (draft head baked into the checkpoint).
# Kept in a variable because the JSON commas would split $(call ...) arguments.
MTP_K    ?= 2
QWEN38_CTX ?= 163840
MTP_SPEC  = --speculative-config '{"method": "mtp", "num_speculative_tokens": $(MTP_K)}'

# $(call serve,<model>,<served-name>,<extra flags>[,<image>[,<more HF repos to mount>]])
# <image>, when given, wins over VLLM_IMAGE (for a model that needs its own pinned build).
#
# The container is locked down (Leo 2026-12-08: an engine gets its own folder and nothing else; same pattern as
# the Inkling recipe and the Studio's ComfyUI):
#   --user <caller>                  not root; files it writes belong to the caller
#   --cap-drop ALL + no-new-privileges   no capabilities, and no way to gain any
#   --read-only + tmpfs /tmp         the image cannot be changed from inside
#   --pids-limit                     a runaway cannot fork-bomb the box
#   private /dev/shm (SHM_SIZE)      was --ipc=host, which shared the host's IPC
#   mounts                           ONLY this model's Hub folder (and <more HF repos>), read-only, under a tmpfs
#                                    /hf, plus STATE_DIR/<image> at /cache. Not the whole Hugging Face cache: other
#                                    models and any login token stay outside.
#   no HF_TOKEN, Hub offline         weights must already be on disk: fetch on the host first (hf download <repo>).
#                                    .env's HF_TOKEN is for that fetch and never reaches the container.
#   --network NET_NAME (internal)    no route out: not to the internet, not to the LAN. No published port.
define serve
	@$(MAKE) --no-print-directory down
	@set -a; [ -f $(ENV_FILE) ] && . $(ENV_FILE); set +a; \
	IMG=$(if $(4),$(4),$${VLLM_IMAGE:-$(IMAGE)}); \
	STATE=$(STATE_DIR)/$$(printf %s "$$IMG" | tr '/:@' '___'); \
	mounts=(); for r in $(firstword $(1)) $(5); do d=models--$${r//\//--}; \
	  [ -d "$(HF_HUB)/$$d/snapshots" ] || { echo "→ $$r is not in $(HF_HUB). The container runs offline: fetch it on the host first (hf download $$r)"; exit 1; }; \
	  mounts+=(-v "$(HF_HUB)/$$d:/hf/hub/$$d:ro"); done; \
	$(if $(filter 1,$(VLLM_JIT)),mkdir -p "$$STATE/home"; cache=(-v "$$STATE:/cache");,cache=(--tmpfs "/cache:exec$(comma)size=8g$(comma)uid=$$(id -u)$(comma)gid=$$(id -g)");) \
	docker network inspect $(NET_NAME) >/dev/null 2>&1 || docker network create --internal --subnet $(NET_SUBNET) $(NET_NAME) >/dev/null; \
	echo "→ $(2) starting in Docker ($$IMG), as uid $$(id -u), offline, weights read-only — follow: make logs"; \
	docker run -d --name $(NAME) --gpus all --restart unless-stopped \
	  --user "$$(id -u):$$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
	  --read-only --pids-limit 4096 --shm-size $(SHM_SIZE) --tmpfs /tmp:exec,size=8g \
	  --tmpfs "/hf:size=64m,uid=$$(id -u),gid=$$(id -g),mode=755" \
	  --network $(NET_NAME) --ip $(NET_IP) \
	  "$${mounts[@]}" "$${cache[@]}" \
	  -e HOME=/cache/home -e USER=vllm -e HF_HOME=/hf \
	  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
	  $(DOCKER_EXTRA) \
	  -e PYTORCH_CUDA_ALLOC_CONF=$${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} \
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
# harness-hub LoRA adapters on the daily lane (Leo 2026-11-19: "add this to my homelab", plus "they also
# have an opencode adapted"). RL-trained (AsyncGRPO, rank 32) on BF16 Qwen/Qwen3.8-27B for the pi and
# opencode agent harnesses; applied here on NVIDIA's NVFP4 base, so not the exact weights they were trained
# against. Pinned local snapshots (safetensors only, no code). The repos' tokenizer/template are NOT used:
# their template differs from the base only by TRL {% generation %} markers. Served as extra model ids beside
# qwen3.8-27b, so the daily lane is unchanged for every other client. The cards say: keep thinking OFF.
# Memory: LoRA buffers cost ~1 GiB of KV. --max-loras 1 (one adapter on the GPU at a time, both cached on
# CPU) + no LoRA-specialised CUDA graphs + util 0.94 -> 0.955 keep the full 163840 ctx (at 0.94: 137600 max).
HH_SNAP := /hf/hub/models--harness-hub--Qwen3.8-27B
# The adapters' Hub folders are mounted read-only beside the base model (the serve macro's 5th argument).
QWEN38_LORA_REPOS := harness-hub/Qwen3.8-27B-pi-adapted harness-hub/Qwen3.8-27B-opencode-adapted
QWEN38_LORA := --enable-lora --max-lora-rank 32 --max-loras 1 --max-cpu-loras 2 --compilation-config '{"cudagraph_specialize_lora": false}' --lora-modules qwen3.8-27b-pi=$(HH_SNAP)-pi-adapted/snapshots/78eacecca691deb59f703fc270120e2e5b2e0194 qwen3.8-27b-opencode=$(HH_SNAP)-opencode-adapted/snapshots/b4171c0069685320026d76eac96ccf716ca7e476

up-qwen3.8-27b: ## 27B hybrid Mamba — nvidia/Qwen3.8-27B-NVFP4 (~22GB, ModelOpt mixed NVFP4, MTP spec decode) — daily lane
	# Swapped from cyankiwi's community AWQ (now up-qwen3.8-27b-awq) on 2026-10-22: Leo's rule is the
	# lab's own weights, then NVIDIA or Red Hat; community quants are Forcebench-only and never answer
	# the clients' name. Served as qwen3.8-27b-nvfp4 (Forcebench's exact name) AND qwen3.8-27b (the
	# name LiteLLM and the clients use), so nothing else changes. Pinned revision; safetensors, no
	# remote code. The MTP head is kept unquantised, so $(MTP_SPEC) stays; same limits as the AWQ.
	$(call serve,nvidia/Qwen3.8-27B-NVFP4,qwen3.8-27b-nvfp4 qwen3.8-27b,--revision 482ca0f3832238542f8f5295dde86b5f22711d80 --max-model-len $(QWEN38_CTX) --max-num-seqs 2 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.955 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml $(MTP_SPEC) $(QWEN38_LORA),,$(if $(QWEN38_LORA),$(QWEN38_LORA_REPOS)))

.PHONY: up-qwen3.8-27b-awq
up-qwen3.8-27b-awq: ## 27B hybrid Mamba — cyankiwi/Qwen3.8-27B-AWQ-INT4 (community, Forcebench only; served qwen3.8-27b-awq)
	# Was the daily lane until 2026-10-22. Served only as qwen3.8-27b-awq, so the clients (LiteLLM's
	# qwen3.8-27b) get an error while it is loaded, never this quant.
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
	$(call serve,cyankiwi/Qwen3.8-27B-AWQ-INT4,qwen3.8-27b-awq,--max-model-len 163840 --max-num-seqs 2 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.94 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml $(MTP_SPEC))

# Inkling 2 Mini (2026-11-23, Leo: "set it up there please, lets try it out"). Thinking Machines' own checkpoint
# (Apache-2.0), revision b85c3cfa, fetched one file at a time into a local dir and sha256-checked against the HF
# tree (hf download's parallel streams knocked this box off Wi-Fi the same day); safetensors + config only, no
# remote code. 26.4B looped MoE, 3.4B active, routed experts NVFP4 (layers 0-19) + MXFP8 (20-23), ~20 GB incl. the
# 0.6 GB DSpark drafter; text + image in. Needs vLLM main (> 0.34.0): the 2026-11-22 nightly, commit 647a768,
# pinned as its own tag so .env's VLLM_IMAGE (the daily lane's v0.32.0) is not touched. Flags from vLLM's recipe
# at that commit (recipes/models/thinkingmachines/Inkling-2-Mini.yaml): inkling reasoning + tool parsers, DSpark
# 7 draft tokens. Effort = the template's reasoning_effort word in chat_template_kwargs: none/minimal/low/medium/
# high/xhigh/max -> 0.0..0.99, unset = high (0.9), any other word is a template error. ~69 KB of KV a token (bf16).
# 2026-11-30: image moved to the 2026-11-29 nightly, commit 87d2ad0, for #69297, #69452 and #70246 (A/B in
# ~/hillclimb/inkling-vllm-nightly-20261130: same decode, 4 streams 513 vs 494 tok/s, startup ~30 vs ~54 s).
# 2026-11-30, later: this lane now runs Leo's own recipe, github.com/leo-dcfa/inkling2-mini-vllm-rtx5090, cloned at
# INKLING_RECIPE. Same image, weights and vLLM flags, plus a checked image and weights, the caller's uid, no
# capabilities, private /dev/shm, read-only weights, capped logs. Its container is inkling2-mini-vllm (not $(NAME)),
# so `down`, `logs` and `status` below handle both. Settings live in the recipe's recipe.env and .env; for a one-off
# A/B, set them for one start instead of the old INKLING_* knobs, e.g. `cd $(INKLING_RECIPE) && DRAFT_SAMPLE=greedy
# ./start.sh` (MAX_SEQS, CONTEXT, KV_DTYPE, GPU_UTIL likewise). Measured through the recipe: c1 228.5 tok/s, 4
# streams 496 (median of 8), prefill 15.7K/14.7K at 4K/32K, warm start 20 s (~/hillclimb/inkling-recipe-20261130).
INKLING_RECIPE := $(HOME)/src/inkling2-mini-vllm-rtx5090
INKLING_LABEL  := io.github.leo-dcfa.recipe=inkling2-mini-vllm-rtx5090
# --adapter also serves the pi-tuned LoRA as inkling-pi (LiteLLM routes it); INKLING_FLAGS= for the plain model only.
INKLING_FLAGS  ?= --adapter

.PHONY: up-inkling-2-mini
up-inkling-2-mini: ## 26B looped MoE — thinkingmachines/Inkling-2-Mini via Leo's recipe (~/src/inkling2-mini-vllm-rtx5090), + the pi adapter (inkling-pi)
	@$(MAKE) --no-print-directory down
	@cd $(INKLING_RECIPE) && ./start.sh $(INKLING_FLAGS)

# Qwen4-35B-A3B runs from its own recipe too (leo-dcfa/qwen4-35b-a3b-vllm-rtx5090): same lock-down, same network.
QWEN4_RECIPE := $(HOME)/src/qwen4-35b-a3b-vllm-rtx5090
QWEN4_LABEL  := io.github.leo-dcfa.recipe=qwen4-35b-a3b-vllm-rtx5090

up-qwen4-35b-a3b: ## 35B MoE (3B active) — Qwen/Qwen4-35B-A3B-FP8 via Leo's recipe (~/src/qwen4-35b-a3b-vllm-rtx5090), experts re-quantized to MXFP4 at load — daily lane
	@$(MAKE) --no-print-directory down
	@cd $(QWEN4_RECIPE) && ./start.sh

# Muse Glimmer 1.5 (2026-12-19, Leo: "set up muse glimmer 1.5 on my rtx 5090"): its own recipe
# (leo-dcfa/muse-glimmer-1.5-vllm-rtx5090): Meta NVFP4 weights + DFlash2 drafter, vLLM nightly bbeefbde with
# vLLM PR #75696 (Glimmer 1.5 vision, a draft) built in by the recipe's build-image.sh. Same lock-down, same network.
GLIMMER15_RECIPE := $(HOME)/src/muse-glimmer-1.5-vllm-rtx5090
GLIMMER15_LABEL  := io.github.leo-dcfa.recipe=muse-glimmer-1.5-vllm-rtx5090

.PHONY: up-muse-glimmer-1.5
up-muse-glimmer-1.5: ## 30B dense — meta-models/Muse-Glimmer-1.5-30B-NVFP4 + DFlash2 via Leo's recipe (~/src/muse-glimmer-1.5-vllm-rtx5090)
	@$(MAKE) --no-print-directory down
	@cd $(GLIMMER15_RECIPE) && ./start.sh

# Nemotron-Labs Cascade-3 30B-A3B (2026-12-20, Leo: "i want a recipe for ... Cascade-3-30B-A3B for the rtx 5090"):
# its own recipe (leo-dcfa/nemotron-cascade-3-vllm-rtx5090): NVIDIA BF16 weights quantized to NVFP4 with ModelOpt
# (quantize/ in the recipe, made on a Spark), stock vLLM v0.35.0. Same lock-down, same network.
CASCADE3_RECIPE := $(HOME)/src/nemotron-cascade-3-vllm-rtx5090
CASCADE3_LABEL  := io.github.leo-dcfa.recipe=nemotron-cascade-3-vllm-rtx5090

.PHONY: up-nemotron-cascade-3
up-nemotron-cascade-3: ## 30B-A3B Mamba+MoE — nvidia/Nemotron-Labs-Cascade-3-30B-A3B as own NVFP4 via Leo's recipe (~/src/nemotron-cascade-3-vllm-rtx5090)
	@$(MAKE) --no-print-directory down
	@cd $(CASCADE3_RECIPE) && ./start.sh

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
down: ## Stop + remove the running vLLM container (frees the GPU), including the Inkling, Qwen4, Glimmer 1.5 and Cascade-3 recipes'
	@docker rm -f $(NAME) >/dev/null 2>&1 && echo "→ stopped $(NAME)" || true
	@if docker ps -aq --filter label=$(INKLING_LABEL) | grep -q .; then $(INKLING_RECIPE)/stop.sh; fi
	@if docker ps -aq --filter label=$(QWEN4_LABEL) | grep -q .; then $(QWEN4_RECIPE)/stop.sh; fi
	@if docker ps -aq --filter label=$(GLIMMER15_LABEL) | grep -q .; then $(GLIMMER15_RECIPE)/stop.sh; fi
	@if docker ps -aq --filter label=$(CASCADE3_LABEL) | grep -q .; then $(CASCADE3_RECIPE)/stop.sh; fi

.PHONY: logs
logs: ## Follow the container log
	@c=$$(docker ps -q --filter name=^$(NAME)$$); [ -n "$$c" ] || c=$$(docker ps -q --filter label=io.github.leo-dcfa.recipe | head -n1); \
	[ -n "$$c" ] && docker logs -f $$c || echo "→ nothing running"

.PHONY: status
status: ## Show running container + served model + GPU usage
	@( docker ps --filter name=^$(NAME)$$ --format '  container: {{.Names}}  {{.Status}}'; \
	   docker ps --filter label=io.github.leo-dcfa.recipe --format '  container: {{.Names}}  {{.Status}} (recipe)' ) \
	  | grep . || echo "  container: not running"
	@echo "served model:"; curl -s -m 5 $(URL)/v1/models | (command -v jq >/dev/null && jq -r '.data[].id' || cat) 2>/dev/null || echo "  (endpoint not up)"
	@echo "gpu:"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

.PHONY: health
health: ## One-shot health check (HTTP code)
	@curl -s -m 5 -o /dev/null -w "health: %{http_code}\n" $(URL)/health

.PHONY: help
help: ## List targets
	@grep -hE '^[a-zA-Z0-9._-]+:.*?## ' $(MAKEFILE_LIST) \
	  | sort | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'
