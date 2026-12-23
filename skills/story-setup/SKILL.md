---
name: story-setup
description: Inspect the writer's local workstation (8 GB GPU, 32 GB RAM, NVMe), verify native C11/CUDA tools, and guide local model setup without Ollama/vLLM/llama.cpp.
---

# Skill: `story-setup`

Use this skill when setting up a writer's machine for `softspace-story-foundry` or diagnosing VRAM/RAM/NVMe readiness before training or drafting.

## Procedure

1. Call the MCP tool `story_detect_hardware` (or run `python3 -B -O story_foundry/setup_writer_env.py`).
2. Confirm the workstation hardware envelope:
   - GPU VRAM (`>= 7.5 GiB` recommended for the 3-engine hybrid profile; portable `sm_75` Turing and `sm_86` Ampere).
   - System RAM (`>= 24 GiB`, `32 GiB` target for `io_uring` low-RAM streaming with `0 B` swap).
   - Solid-state NVMe storage for `deepseek-v4.1-flash` and `qwen4-35b-a3b` local shards.
3. Build and self-test the native pure-softspace kernels:
   ```bash
   make cpu
   make cuda   # when nvcc is installed
   make starter-e2e
   ```
4. If the user has not downloaded base weights yet, print the exact pure-softspace download plan:
   ```bash
   python3 -B -O story_foundry/setup_writer_env.py --print-download-plan --models-dir ./models
   ```
   Never install or fall back to Ollama, vLLM, or llama.cpp.
5. Verify that `deepseek-v4.1-flash` (`1.66 GB` VRAM) and `qwen4-35b-a3b` (`6.36 GiB` VRAM) are never loaded simultaneously on an 8 GB GPU. Only `StoryStyle-Judge-Sp4` (`<= 160 MiB` VRAM) stays always-resident.
