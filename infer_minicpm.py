"""image + text -> text inference for the LLaVA-style MiniCPM-V-4.6 backbone.

Usage:
    python run_minicpm_vqa.py --image path/to/img.png --question "What causes this?"

Load from the original repo id (valid minicpmv4_6 config), or from a fine-tuned
Mobile-O checkpoint; in the latter case the diffusion-head weights in the checkpoint
are simply unused here (image+text->text needs only the VLM backbone).
"""

import argparse

import torch
from PIL import Image
from transformers import AutoProcessor

# importing the module registers the inference config + model
from mobileo.model import MobileOMiniCPMForInferenceLM
from mobileo.minicpm_image import process_und_image_minicpm
from mobileo.constants import IMAGE_TOKEN_INDEX

MODEL_PATH = "checkpoints/MiniCPM-V-4.6"
DOWNSAMPLE_MODE = "16x"   # keep identical to training / the value used elsewhere


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX):
    """Split on the literal '<image>' and replace each with the sentinel id.

    bos/special tokens are added only for the first chunk; one sentinel per image.
    """
    chunks = prompt.split("<image>")
    ids = list(tokenizer(chunks[0]).input_ids)
    for chunk in chunks[1:]:
        ids.append(image_token_index)
        ids += tokenizer(chunk, add_special_tokens=False).input_ids
    return torch.tensor(ids, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="data/ImgEdit/Benchmark/singleturn/human/000005103.jpg")
    ap.add_argument("--question", default="What's the profession of that person?")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    model = MobileOMiniCPMForInferenceLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16
    ).cuda().eval()
    # NOTE: no initialize_vision_modules() here; the diffusion head is not needed.

    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    image_processor = processor.image_processor

    # chat-formatted prompt carrying exactly one '<image>' placeholder
    image = Image.open(args.image).convert("RGB")
    messages = [{"role": "user", "content": "<image>\n" + args.question}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)

    input_ids = tokenizer_image_token(text, tokenizer).unsqueeze(0).to(model.device)

    und = process_und_image_minicpm(image, image_processor, downsample_mode=DOWNSAMPLE_MODE)
    und_pixel_values = und["und_pixel_values"].unsqueeze(0).to(model.device)   # [1, C, P, L]
    und_target_sizes = und["und_target_sizes"].to(model.device)               # [n, 2]
    und_num_patches = [und["und_num_patches"]]                                # list[int], one image

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out_ids = model.generate(
        input_ids=input_ids,
        und_pixel_values=und_pixel_values,
        und_target_sizes=und_target_sizes,
        und_num_patches=und_num_patches,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
    )

    answer = tokenizer.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
    print(answer)


if __name__ == "__main__":
    main()