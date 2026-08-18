import os, sys, json
from PIL import Image, ImageDraw
import random
from tqdm import tqdm
from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument("gen_imgs_path", type=str)
parser.add_argument("--picks_keys", "-k", type=str, default=None)
parser.add_argument("--n", "-n", type=int, default=5)
args = parser.parse_args()
gen_imgs_path = args.gen_imgs_path
model_name = os.path.basename(gen_imgs_path)
picks_keys = args.picks_keys
n = args.n
output_dir = "data/cherry_picks"
output_dir = os.path.join(output_dir, model_name)
inp_imgs_path = "data/ImgEdit/Benchmark/singleturn"
os.makedirs(output_dir, exist_ok=True)
scores_path = os.path.join(gen_imgs_path, "average_score.json")
with open(os.path.join(inp_imgs_path, "singleturn.json"), "r") as f:
    annots = json.load(f)

with open(scores_path, "r") as f:
    scores = json.load(f)


# pick n random images from the annots
if picks_keys is not None:
    picks_keys = picks_keys.split(",")
    picked_imgs = {k: v for k, v in annots.items() if k in picks_keys}
else:
    annots_list = [(k, v) for k, v in annots.items()]
    picked_imgs: dict = dict(random.sample(annots_list, n))
for key, img in tqdm(picked_imgs.items()):
    src_img = img["id"]
    src_img = os.path.join(inp_imgs_path, src_img)
    prompt = img["prompt"]
    gen_img = os.path.join(gen_imgs_path, f"{key}.jpg")
    try:
        score = scores[str(key)]
    except: continue
    output_image = Image.new("RGB", (512*2, 540))
    src_img = Image.open(src_img).convert("RGB").resize((512, 512))
    gen_img = Image.open(gen_img).convert("RGB").resize((512, 512))
    output_image.paste(src_img, (0, 0))
    output_image.paste(gen_img, (512, 0))
    draw = ImageDraw.Draw(output_image)
    # big font
    draw.text((10, 512+5), f"{prompt} ({score=})", fill="white")
    output_image.save(os.path.join(output_dir, f"{key}.jpg"))