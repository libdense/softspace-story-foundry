---
name: story-setup
description: Inspect the writer's local workstation (8 gb gpu, 32 gb ram, nvme), verify native c11/cuda tools, and guide local model setup without ollama, vllm, or llama.cpp.
---

# skill: `story-setup`

Use this skill when setting up a writer's machine for `softspace-story-foundry` or diagnosing vram/ram/nvme readiness before training or drafting.

## procedure

1. Call `mcp` tool `story_detect_hardware` (or run `python3 -B -O story_foundry/setup_writer_env.py`).
2. Confirm the workstation hardware envelope:
   - gpu vram (`>= 7.5 gib` recommended for the 3-engine hybrid profile; portable `sm_75` turing and `sm_86` ampere).
   - system ram (`>= 24 gib`, `32 gib` target for `io_uring` low-ram streaming with `0 b` swap).
   - solid-state nvme storage for `deepseek-v4.1-flash` and `qwen4-35b-a3b` local shards.
3. Build and self-test the native pure-softspace kernels:
   ```sh
   make cpu
   make cuda   # when nvcc is installed
   make starter-e2e
   ```
4. If the user has not downloaded base weights yet, print the exact pure-softspace download plan:
   ```sh
   python3 -B -O story_foundry/setup_writer_env.py --print-download-plan --models-dir ./models
   ```
   Never install or fall back to ollama, vllm, or llama.cpp.
5. Verify that `deepseek-v4.1-flash` (`1.66 gb` vram) and `qwen4-35b-a3b` (`6.36 gib` vram) are never loaded simultaneously on an 8 gb gpu. Only `StoryStyle-Judge-Sp4` / `story_revact_neural_sm75_sm86` (`18.8 mib`, `<= 160 mib` cap) stays always resident.
