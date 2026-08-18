import json
import os
import copy
import torch
import argparse
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from einops import rearrange
import numpy as np
import torch.multiprocessing as mp


class ImgEdit(Dataset):
    def __init__(self, data_path, width=512, height=512):
        self.data_path = data_path
        self.width = width
        self.height = height
        with open(os.path.join(data_path, 'singleturn.json'), "r") as f:
            data = json.load(f)
        self.data = []
        for key in data.keys():
            self.data.append(data[key])
        self.keys = list(data.keys())

    def __len__(self):
        return len(self.data)

    def _read_image(self, image_file):
        image = Image.open(os.path.join(self.data_path, image_file))
        return image.convert('RGB')

    def __getitem__(self, idx):
        data_dict = copy.deepcopy(self.data[idx])
        data_dict['key'] = self.keys[idx]
        data_dict['pil_image'] = self._read_image(data_dict['id'])
        data_dict['idx'] = idx
        return data_dict


def worker(rank, world_size, args):
    """Each worker loads the pipeline on its own GPU and processes its shard."""
    device = f"cuda:{rank}"
    torch.cuda.set_device(device)

    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(
        args.diffusers_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    pipe.to(device)

    dataset = ImgEdit(data_path=args.data, width=args.width, height=args.height)

    # Shard indices across workers
    all_indices = list(range(len(dataset)))
    worker_indices = all_indices[rank::world_size]

    os.makedirs(args.output, exist_ok=True)

    if rank == 0:
        print(f"Total samples: {len(dataset)}, per GPU: ~{len(worker_indices)}", flush=True)

    pbar = tqdm(worker_indices, desc=f"GPU {rank}", disable=(rank != 0))
    for idx in pbar:
        data_sample = dataset[idx]
        sample_id = data_sample['key']
        outpath = os.path.join(args.output, f"{sample_id}.jpg")

        # Skip already generated
        if os.path.exists(outpath):
            continue

        result = pipe(
            prompt=data_sample['prompt'].strip(),
            image=data_sample['pil_image'],
            negative_prompt=args.cfg_prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_steps,
            guidance_scale=args.cfg_scale,
            seed=args.seed,
        )
        result.images[0].save(outpath)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--diffusers_model', default='deepgenteam/DeepGen-1.0-diffusers', type=str)
    parser.add_argument('--num_gpus', default=8, type=int)
    parser.add_argument('--data', default='data/ImgEdit/Benchmark/singleturn', type=str)
    parser.add_argument('--output', default='result_imgedit', type=str)
    parser.add_argument("--cfg_prompt", type=str,
                        default="blurry, low quality, low resolution, distorted, deformed, broken content, "
                                "missing parts, damaged details, artifacts, glitch, noise, pixelated, grainy, "
                                "compression artifacts, bad composition, wrong proportion, incomplete editing, "
                                "unfinished, unedited areas.")
    parser.add_argument("--cfg_scale", type=float, default=4.0)
    parser.add_argument('--num_steps', type=int, default=50)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    world_size = min(args.num_gpus, torch.cuda.device_count())
    print(f"Launching {world_size} workers across {torch.cuda.device_count()} GPUs")

    mp.set_start_method('spawn', force=True)
    mp.spawn(worker, args=(world_size, args), nprocs=world_size, join=True)