"""
Inference script for Mobile-O image editing on ImgEdit-Bench.

Usage:
    python eval/imgedit_inference.py \
        --model_path checkpoints/Mobile-O-0.5B-SFT-Editing \
        --benchmark_dir data/ImgEdit/Benchmark \
        --output_dir eval_results/imgedit_editing \
        --num_inference_steps 20 \
        --suite basic
"""

import argparse
import json
import os
import sys
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mobileo.model import mobileoFastSFTForCausalLM
from mobileo.mm_utils import process_images, tokenizer_image_token
from mobileo.constants import IMAGE_TOKEN_INDEX


EDITING_SYSTEM_PROMPT = (
    "Describe the key features of the input image (color, shape, size, texture, objects, background), "
    "then explain how the user's text instruction should alter or modify the image. "
    "Generate a new image that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate."
)


def load_model(model_path, device="cuda"):
    """Load the Mobile-O SFT editing model."""
    print(f"Loading model from {model_path}...")
    model = mobileoFastSFTForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    )
    model.config.is_train = False  # Use DPMSolverMultistepScheduler for inference
    model.get_model().initialize_vision_modules(model_args=model.config, fsdp=[])
    model = model.to(device).eval()

    try:
        tokenizer = AutoProcessor.from_pretrained(model_path).tokenizer
    except Exception:
        tokenizer = AutoProcessor.from_pretrained(model_path)

    image_processor = model.get_model().get_vision_tower().image_processor
    return model, tokenizer, image_processor


def build_editing_input_ids(tokenizer, instruction):
    """Build input_ids for editing with <image> token for the input image."""
    user_prompt = f"Please edit the provided image according to the following description: {instruction}"
    text = (
        f"<|im_start|>system\n{EDITING_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<image>\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    input_ids = tokenizer_image_token(text, tokenizer)
    input_ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    return input_ids


@torch.no_grad()
def generate_edited_image(
    model, tokenizer, image_processor, input_image, instruction,
    num_inference_steps=20, device="cuda",
):
    """
    Generate an edited image:
    1. Encode text + input image through LLM -> hidden states
    2. hidden states -> diffusion_connector -> encoder_hidden_states
    3. Reverse diffusion (DPMSolver) with DiT -> latents
    4. VAE decode -> output image
    """
    # Process input image for vision tower
    und_pixel_values = process_images([input_image], image_processor, model.config)
    if isinstance(und_pixel_values, list):
        und_pixel_values = torch.stack(und_pixel_values, dim=0)
    und_pixel_values = und_pixel_values.to(device=device, dtype=torch.bfloat16)

    # Build input_ids
    input_ids = build_editing_input_ids(tokenizer, instruction).to(device)

    # Encode input image through vision tower
    image_features = model.visual(und_pixel_values)

    # Splice vision features at IMAGE_TOKEN_INDEX positions
    cur_input_ids = input_ids[0]
    image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0]

    if len(image_token_indices) > 0:
        cur_image_features = image_features[0] if image_features.dim() == 3 else image_features
        segments = []
        prev = 0
        for idx in image_token_indices.tolist():
            segments.append(cur_input_ids[prev:idx])
            prev = idx + 1
        segments.append(cur_input_ids[prev:])

        embeds_list = []
        for k, seg in enumerate(segments):
            if len(seg) > 0:
                embeds_list.append(model.get_model().embed_tokens(seg))
            if k < len(image_token_indices):
                embeds_list.append(cur_image_features)
        inputs_embeds = torch.cat(embeds_list, dim=0).unsqueeze(0)
    else:
        inputs_embeds = model.get_model().embed_tokens(input_ids)

    attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)

    # Forward through LLM
    outputs = model.model(
        input_ids=None,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        output_hidden_states=True,
        return_dict=True,
    )
    img_hidden_states = outputs.hidden_states

    # Diffusion connector
    encoder_hidden_states = model.get_model().diffusion_connector(img_hidden_states)

    # Reverse diffusion
    scheduler = model.get_model().noise_scheduler
    dit = model.get_model().get_sana()
    vae = model.get_model().get_sana_vae()

    latent_channels = dit.config.in_channels
    latent_size = 32  # 512px / 16
    latents = torch.randn(
        1, latent_channels, latent_size, latent_size,
        device=device, dtype=torch.float16,
    )

    scheduler.set_timesteps(num_inference_steps, device=device)
    for t in scheduler.timesteps:
        noise_pred = dit(
            hidden_states=latents,
            timestep=t.unsqueeze(0),
            encoder_hidden_states=encoder_hidden_states.to(latents.dtype),
            encoder_attention_mask=attention_mask,
        ).sample
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    # Decode
    latents = latents / vae.config.scaling_factor
    image_tensor = vae.decode(latents.to(vae.dtype)).sample
    image_tensor = (image_tensor / 2 + 0.5).clamp(0, 1)
    image_np = image_tensor[0].permute(1, 2, 0).float().cpu().numpy()
    image_np = (image_np * 255).astype(np.uint8)
    return Image.fromarray(image_np)


def load_benchmark(benchmark_dir, suite="basic"):
    """Load ImgEdit-Bench samples from the extracted Benchmark directory."""
    for candidate in [suite, suite.lower(), suite.capitalize(), suite.upper()]:
        suite_dir = os.path.join(benchmark_dir, candidate)
        if os.path.isdir(suite_dir):
            break
    else:
        raise FileNotFoundError(f"Suite directory not found for '{suite}' in {benchmark_dir}")

    samples = []
    for fname in sorted(os.listdir(suite_dir)):
        if fname.endswith(".json") or fname.endswith(".jsonl"):
            meta_path = os.path.join(suite_dir, fname)
            if fname.endswith(".jsonl"):
                with open(meta_path) as f:
                    for line in f:
                        if line.strip():
                            samples.append(json.loads(line.strip()))
            else:
                with open(meta_path) as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        samples.extend(data)
                    elif isinstance(data, dict) and "data" in data:
                        samples.extend(data["data"])
            break

    print(f"Loaded {len(samples)} samples from {suite} suite")
    return samples, suite_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--benchmark_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--suite", type=str, default="basic", choices=["basic", "UGE", "multiturn"])
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model, tokenizer, image_processor = load_model(args.model_path, args.device)
    samples, suite_dir = load_benchmark(args.benchmark_dir, args.suite)

    if args.max_samples:
        samples = samples[:args.max_samples]

    results = []
    for i, sample in enumerate(tqdm(samples, desc=f"Generating ({args.suite})")):
        try:
            instruction = sample.get("prompt") or sample.get("instruction") or sample.get("edit_prompt", "")
            input_imgs = sample.get("input_images", [sample.get("input_image", sample.get("original_image", ""))])
            input_image_rel = input_imgs[0] if isinstance(input_imgs, list) else input_imgs

            input_image_path = input_image_rel if os.path.isabs(input_image_rel) else os.path.join(suite_dir, input_image_rel)
            if not os.path.exists(input_image_path):
                input_image_path = os.path.join(args.benchmark_dir, input_image_rel)
            if not os.path.exists(input_image_path):
                print(f"[WARN] Not found: {input_image_rel}, skipping")
                continue

            input_image = Image.open(input_image_path).convert("RGB")
            edited_image = generate_edited_image(
                model, tokenizer, image_processor, input_image, instruction,
                num_inference_steps=args.num_inference_steps, device=args.device,
            )

            sample_id = sample.get("id", f"sample_{i:05d}")
            out_path = os.path.join(args.output_dir, f"{sample_id}.png")
            edited_image.save(out_path)

            entry = {"id": sample_id, "instruction": instruction, "input_image": input_image_path, "output_image": out_path}
            gt = sample.get("output_images", sample.get("output_image", sample.get("target_image")))
            if gt:
                gt = gt[0] if isinstance(gt, list) else gt
                entry["gt_image"] = gt if os.path.isabs(gt) else os.path.join(suite_dir, gt)
            if "task" in sample:
                entry["task"] = sample["task"]
            results.append(entry)
        except Exception as e:
            print(f"[ERROR] Sample {i}: {e}")
            import traceback; traceback.print_exc()

    manifest_path = os.path.join(args.output_dir, "results.json")
    with open(manifest_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone! {len(results)}/{len(samples)} images generated -> {manifest_path}")


if __name__ == "__main__":
    main()