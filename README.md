# ASTA

**Answer and Step-Trajectory Alignment for Multimodal Reasoning Data Curation** · AAAI 2027

[**Paper**](https://arxiv.org/abs/2605.13130) · [**Model weights**](https://huggingface.co/DF1024/ASTA-Qwen3-VL-2B) · [**Training data**](https://huggingface.co/datasets/DF1024/ASTA-MMathCoT-20pct) · [**Reproduction guide**](PIPELINE.md)

ASTA estimates how each reasoning step supports the final answer and aligns with preceding steps. It uses these signals to rank complete multimodal reasoning traces for supervised fine-tuning.

[![ASTA motivation and results: sample-level scoring, ASTA step-level utility, and benchmark comparisons.](assets/motivation-full.png)](assets/motivation-full.png)

ASTA uses step utilities to select complete reasoning traces for training.

| Stage | What it does |
| --- | --- |
| Collect | Extract step and answer gradient proxies with a forward pass. |
| Score | Measure answer and trajectory alignment for each reasoning step. |
| Select | Aggregate step scores and retain the highest scoring traces. |

## Quick start

Install the dependencies in a CUDA environment, then run an image through the published LoRA adapter:

```bash
pip install -r requirements.txt
python infer.py /path/to/example.png --adapter DF1024/ASTA-Qwen3-VL-2B
```

The [training dataset](https://huggingface.co/datasets/DF1024/ASTA-MMathCoT-20pct) contains the 13,669 examples used in the main Qwen3-VL-2B experiment. The [reproduction guide](PIPELINE.md) covers how to use that selection for training or run the selection pipeline on a local candidate pool.

## License

The source code is available under the [MIT License](LICENSE). See [DATA.md](DATA.md) for the training data source and terms.
