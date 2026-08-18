import json
import os
import textwrap
from argparse import ArgumentParser

from PIL import Image, ImageDraw, ImageFont


def load_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_text_panel(text, width, height, font, padding=20, bg=(255, 255, 255), fg=(0, 0, 0)):
    panel = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(panel)

    avg_char_w = max(font.getlength("M"), 1)
    wrap_chars = max(int((width - 2 * padding) / avg_char_w), 10)
    lines = []
    for paragraph in text.split("\n"):
        wrapped = textwrap.wrap(paragraph, width=wrap_chars) or [""]
        lines.extend(wrapped)

    bbox = font.getbbox("Ay")
    line_h = (bbox[3] - bbox[1]) + 6
    total_h = line_h * len(lines)
    y = max((height - total_h) // 2, padding)
    for line in lines:
        line_w = font.getlength(line)
        x = max((width - line_w) // 2, padding)
        draw.text((x, y), line, font=font, fill=fg)
        y += line_h
    return panel


def make_triptych(original_path, edited_path, prompt, target_h=512, text_w=420, gap=10):
    original = Image.open(original_path).convert("RGB")
    edited = Image.open(edited_path).convert("RGB")

    def resize_h(img, h):
        w = max(int(img.width * h / img.height), 1)
        return img.resize((w, h), Image.LANCZOS)

    original = resize_h(original, target_h)
    edited = resize_h(edited, target_h)

    font = load_font(22)
    text_panel = render_text_panel(prompt, text_w, target_h, font)

    total_w = original.width + gap + text_panel.width + gap + edited.width
    canvas = Image.new("RGB", (total_w, target_h), (255, 255, 255))
    x = 0
    canvas.paste(original, (x, 0)); x += original.width + gap
    canvas.paste(text_panel, (x, 0)); x += text_panel.width + gap
    canvas.paste(edited, (x, 0))
    return canvas


def main():
    parser = ArgumentParser()
    parser.add_argument("--basic_edit", required=True, help="Path to singleturn.json")
    parser.add_argument("--prediction_path", required=True, help="Folder with {id}.jpg edited images")
    parser.add_argument("--output_path", required=True, help="Folder to write triptychs into")
    parser.add_argument("--origin_img_root", default=None,
                        help="Root for original images. Defaults to dirname(basic_edit).")
    parser.add_argument("--target_h", type=int, default=512)
    parser.add_argument("--text_w", type=int, default=420)
    args = parser.parse_args()

    origin_root = args.origin_img_root or os.path.dirname(args.basic_edit)
    os.makedirs(args.output_path, exist_ok=True)

    with open(args.basic_edit, "r") as f:
        annots = json.load(f)

    for sample_id, sample in annots.items():
        original_path = os.path.join(origin_root, sample["id"])
        edited_path = os.path.join(args.prediction_path, f"{sample_id}.jpg")
        if not os.path.exists(edited_path):
            print(f"Skip {sample_id}: missing edited image {edited_path}")
            continue
        if not os.path.exists(original_path):
            print(f"Skip {sample_id}: missing original image {original_path}")
            continue

        try:
            tri = make_triptych(
                original_path, edited_path, sample["prompt"],
                target_h=args.target_h, text_w=args.text_w,
            )
        except Exception as e:
            print(f"Skip {sample_id}: {e}")
            continue

        save_path = os.path.join(args.output_path, f"{sample_id}.jpg")
        tri.save(save_path, quality=92)
        print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
