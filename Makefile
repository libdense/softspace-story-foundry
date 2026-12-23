# softspace-story-foundry Makefile (Apache-2.0)
CC         ?= gcc
NVCC       ?= nvcc
NVCC_CCBIN ?= $(shell command -v clang-14 >/dev/null 2>&1 && echo "-ccbin clang-14")
LEAN       ?= lean
CFLAGS     := -O3 -std=c11 -Wall -Wextra -Werror -ffp-contract=off
CUDA_ARCH  ?= sm_86

.PHONY: all cpu cuda lean test starter-e2e clean

all: cpu cuda

cpu: bin/story_foundry_cpu_gcc bin/story_wave_s7_bench

bin/story_foundry_cpu_gcc: src/story_foundry_cpu_ref.c include/story_bible_sheaf.h include/story_style_oracle.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iinclude src/story_foundry_cpu_ref.c -o $@

bin/story_wave_s7_bench: src/story_wave_s7_bench.c include/story_prose_oracle.h include/story_ipr_branch_tree.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -Iinclude src/story_wave_s7_bench.c -o $@

cuda: bin/story_style_judge_sm75_sm86 bin/story_revact_neural_sm75_sm86

bin/story_style_judge_sm75_sm86: cuda/story_style_judge_sm75_sm86.cu include/story_style_oracle.h
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 --fmad=false \
	  -gencode arch=compute_75,code=sm_75 \
	  -gencode arch=compute_86,code=sm_86 \
	  -Iinclude cuda/story_style_judge_sm75_sm86.cu -o $@

bin/story_revact_neural_sm75_sm86: cuda/story_revact_neural_sm75_sm86.cu include/story_revact_neural.h
	@mkdir -p bin
	$(NVCC) $(NVCC_CCBIN) -O3 --fmad=false \
	  -gencode arch=compute_75,code=sm_75 \
	  -gencode arch=compute_86,code=sm_86 \
	  -Iinclude cuda/story_revact_neural_sm75_sm86.cu -o $@

lean:
	$(LEAN) -DwarningAsError=true lean/StoryFoundryProofs.lean

starter-e2e:
	python3 -B -O story_foundry/story_crystallizer.py \
	  --bible-dir examples/starter_novel/bible \
	  --out-dir examples/starter_novel/vault \
	  --test-scene examples/starter_novel/samples/author_prose_samples.txt --chapter 2
	python3 -B -O story_foundry/story_train_pipeline.py \
	  --bible-vault examples/starter_novel/vault/story_bible.hwm1 \
	  --author-samples examples/starter_novel/samples/author_prose_samples.txt \
	  --slop-samples examples/starter_novel/samples/ai_slop_contrastives.txt \
	  --out-dir examples/starter_novel/vault
	python3 -B -O story_foundry/story_hybrid_orchestrator.py \
	  --vault-dir examples/starter_novel/vault --selftest
	python3 -B -O story_foundry/story_ipr_engine.py \
	  --vault-dir examples/starter_novel/vault --selftest
	python3 -B -O story_foundry/story_foundry_mcp.py --selftest

test: cpu cuda starter-e2e
	./bin/story_foundry_cpu_gcc
	./bin/story_wave_s7_bench
	./bin/story_style_judge_sm75_sm86

clean:
	rm -rf bin examples/starter_novel/vault
