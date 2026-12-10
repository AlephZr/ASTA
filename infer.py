"""Generate a sample response with the paper adapter."""
import argparse
from pathlib import Path

from peft import PeftConfig, PeftModel
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--adapter", required=True, help="Hugging Face model repo ID or local adapter directory")
    parser.add_argument("--question", default="Describe the diagram and explain what it shows.")
    parser.add_argument("--base-model", help="Optional local copy of the pinned base model")
    args = parser.parse_args()
    adapter = args.adapter
    config = PeftConfig.from_pretrained(adapter)
    base = args.base_model or config.base_model_name_or_path
    revision = None if args.base_model else config.revision
    processor = AutoProcessor.from_pretrained(base, revision=revision)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base, revision=revision, torch_dtype="auto"
    ).to("cuda")
    model = PeftModel.from_pretrained(model, adapter).eval()
    with Image.open(args.image) as image:
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "image", "image": image.convert("RGB")},
                {"type": "text", "text": args.question},
            ]}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to(model.device)
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    print(processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
