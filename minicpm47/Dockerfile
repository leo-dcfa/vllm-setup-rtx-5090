# MiniCPM-V 4.7 needs vLLM PR #58674 (merged 2026-10-11, after v0.31.0): this is the cu129 nightly
# tonyd2wild/MiniCPM-V-4.7-35B-A3B-2x-RTX-3090 pins (fe4df3d), pinned here by manifest-list digest.
FROM vllm/vllm-openai@sha256:287bbd8f610a0e31c05a03fc2d9400f56943dcec7be8160a9b8ff08d0cdfc80a
# torchcodec 0.17 in this image links CUDA 13 libs; the import raises OSError, which vLLM does not
# catch, and the server dies at startup. Without it vLLM falls back cleanly (images unaffected).
RUN pip uninstall -y torchcodec
