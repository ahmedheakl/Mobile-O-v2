"""Text -> image generation with a trained Mobile-O (MiniCPM + SANA) checkpoint.

    python gen_image_minicpm.py \
        --model_path checkpoints/Mobile-O-0.5B-SFT-minicpm-512px-v2 \
        --prompt "a photo of a cute cat"
"""

import os
from argparse import ArgumentParser

import torch

from mobileo.constants import IMAGE_TOKEN_INDEX
from mobileo.mm_utils import tokenizer_image_token
from mobileo.conversation import conv_templates
from mobileo.model.language_model.mobileo_minicpm_gen import MobileOMiniCPMForGenLM

from transformers import AutoTokenizer


def parse_args():
    p = ArgumentParser()
    p.add_argument("--model_path", default="checkpoints/Mobile-O-0.5B-SFT-minicpm-512px-v2")
    p.add_argument("--conv", default="qwen_v3")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--cfg", type=float, default=4.5)
    p.add_argument("--out_dir", default="predictions")
    return p.parse_args()


GENERATION_SYSTEM_PROMPT = (
    "Describe the image by detailing the color, quantity, text, shape, size, texture, "
    "spatial relationships of the objects and background: "
)

def main():
    args = parse_args()
    model = MobileOMiniCPMForGenLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=False,
    ).to("cuda:0").eval()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    prompts = [
        "a photo of a cute cat",
        "a photo of a cute dog",
        "a photo of a cute rabbit",
        "a photo of a cute panda",
    ]
    os.makedirs(args.out_dir, exist_ok=True)
    for idx, prompt in enumerate(prompts):
        qs = "Please generate image based on the following caption: " + prompt
        conv = conv_templates[args.conv].copy()
        conv.system = "<|im_start|>system\n" + GENERATION_SYSTEM_PROMPT
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        print(prompt)

        # text -> image: prompt has no <image>, so tokenizer_image_token yields no sentinel
        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to("cuda:0")

        images = model.generate_image(
            input_ids,
            und_pixel_values=None,         # pure text -> image
            with_cfg=False,
            guidance_scale=args.cfg,
            num_inference_steps=args.steps,
        )

        out_path = os.path.join(args.out_dir, f"image_{idx}.png")
        images[0].save(out_path)
        print("Saved:", out_path)


if __name__ == "__main__":
    main()