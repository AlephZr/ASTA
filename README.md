# ASTA — AAAI 2027

Answer and Step-Trajectory Alignment for Multimodal Reasoning Data Curation.

This repository contains the ASTA implementation. Download the paper's 20% selection from [ASTA-MMathCoT-20pct](https://huggingface.co/datasets/DF1024/ASTA-MMathCoT-20pct) and load the main-result LoRA adapter from [ASTA-Qwen3-VL-2B](https://huggingface.co/DF1024/ASTA-Qwen3-VL-2B).

## Load the model

Install the dependencies in requirements.txt. Run the example on a CUDA GPU with Transformers and PEFT:

```bash
python infer.py /path/to/example.png --adapter DF1024/ASTA-Qwen3-VL-2B
```

The example loads the pinned public base model and applies the adapter from the supplied model repository ID or local directory.

## Reproduce post-training

Obtain the source images as described in DATA.md. Copy workflow/config.example.env to workflow/config.env, set ASTA_SELECTION_JSONL to the downloaded selection file, and configure the image root and GPU options, then run:

```bash
bash workflow/run_stage.sh materialize
bash workflow/run_stage.sh train
bash workflow/run_stage.sh evaluate
```

For selection from scratch, run prepare, then proxy, score and select in order. Set SCORING_CHECKPOINT to a locally prepared warm-up scorer before running proxy. The optional warmup stage takes a local training JSONL through WARMUP_JSONL.

Verify the release with `python tools/verify_artifact.py .`.
