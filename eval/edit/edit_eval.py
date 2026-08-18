import json
from argparse import ArgumentParser
import os

from PIL import Image
import torch
from mobileo.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from mobileo.model.builder import load_pretrained_model
from mobileo.mm_utils import tokenizer_image_token, process_images
from mobileo.conversation import conv_templates

parser = ArgumentParser()
parser.add_argument("--model_path", type=str, required=True)
parser.add_argument("--basic_edit", type=str, required=True)
parser.add_argument("--prediction_path", default=None)
parser.add_argument("--gen_prompt", action="store_true")
parser.add_argument("--sys_prompt", action="store_true")
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--is_concat", action="store_true")
parser.add_argument("--with_cfg", action="store_true")
args = parser.parse_args()

tokenizer, model, _ = load_pretrained_model(args.model_path)
model.to("cuda:0")
image_processor = model.get_vision_tower().image_processor

EDITING_SYSTEM_PROMPT = (
    "Describe the key features of the input image (color, shape, size, texture, objects, background), "
    "then explain how the user's text instruction should alter or modify the image. "
    "Generate a new image that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate."
)


def build_single_inputs(prompt, img_path):
    filler = "Please edit the provided image according to the following description: "
    if args.gen_prompt:
        filler = "Please generate image based on the following caption: "
    qs = DEFAULT_IMAGE_TOKEN + "\n" + filler + prompt
    conv = conv_templates["qwen_2"].copy()
    if args.sys_prompt:
        conv.system = "<|im_start|>system\n" + EDITING_SYSTEM_PROMPT
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    full_prompt = conv.get_prompt()
    input_ids = tokenizer_image_token(
        full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    )  # 1-d tensor

    image = Image.open(img_path).convert("RGB")
    image_tensor = process_images([image], image_processor, model.config)[0]

    return input_ids, image_tensor


def collate_batch(items):
    """Pad input_ids to the same length and stack image tensors."""
    input_ids_list, image_tensors = zip(*items)

    max_len = max(ids.shape[0] for ids in input_ids_list)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    padded_ids = []
    attention_masks = []
    for ids in input_ids_list:
        pad_len = max_len - ids.shape[0]
        padded_ids.append(torch.cat([ids, torch.full((pad_len,), pad_id, dtype=ids.dtype)]))
        attention_masks.append(torch.cat([torch.ones_like(ids), torch.zeros(pad_len, dtype=ids.dtype)]))

    input_ids = torch.stack(padded_ids).to("cuda")
    attention_mask = torch.stack(attention_masks).to("cuda")
    pixel_values = torch.stack(image_tensors).to(device="cuda", dtype=torch.bfloat16)

    return input_ids, attention_mask, pixel_values


def infer_batch(batch_items):
    """Run generate_image on a collated batch and return list of PIL images."""
    input_ids, attention_mask, pixel_values = collate_batch(batch_items)
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    output_images = model.generate_image(
        input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        is_concat=args.is_concat,
        with_cfg=args.with_cfg,
    )
    return output_images


def main():
    dirname = os.path.dirname(args.basic_edit)
    root_path = os.path.dirname(dirname)
    model_name = os.path.basename(args.model_path)
    if not args.prediction_path:
        prediction_path = os.path.join(root_path, "predictions", model_name)
    else: prediction_path = args.prediction_path
    os.makedirs(prediction_path, exist_ok=True)
    with open(args.basic_edit, "r") as f:
        annots = json.load(f)

    # Collect all samples into a flat list
    samples = []
    for sample_id, sample in annots.items():
        img_path = os.path.join(dirname, sample["id"])
        samples.append((sample_id, sample["prompt"], img_path))

    # Process in batches
    bs = args.batch_size
    for start in range(0, len(samples), bs):
        batch = samples[start : start + bs]
        batch_items = [build_single_inputs(prompt, img_path) for _, prompt, img_path in batch]
        output_images = infer_batch(batch_items)

        for (sample_id, _, _), img in zip(batch, output_images):
            save_path = os.path.join(prediction_path, f"{sample_id}.jpg")
            img.save(save_path)
            print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()