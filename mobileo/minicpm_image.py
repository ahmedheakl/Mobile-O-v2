"""Understanding-image preprocessing for the MiniCPM-V-4.6 backbone.

The editing branch of Mobile-O feeds an input ("understanding") image through the
MiniCPM vision tower. MiniCPM uses NaViT packing: one image becomes a *source*
patch plus optional high-res *slices*, each reshaped to ``[C, patch_size, h*w]``
and concatenated along the last dim. This helper runs the MiniCPM image processor
on a single PIL image and returns the per-instance pieces the collator will pack.

Returned dict (per dataset example, one input image):
    und_pixel_values : Tensor [C, patch_size, L]      # NaViT-packed, batch dim dropped
    und_target_sizes : Tensor [num_patches, 2]        # (h, w) in patches, per source/slice
    und_num_patches  : int                            # source + slices for this image

The collator concatenates ``und_pixel_values`` from every instance along dim -1,
concatenates ``und_target_sizes`` along dim 0, and gathers ``und_num_patches`` into
a flat list, reproducing exactly the format the MiniCPM vision tower expects.
"""

import torch


def process_und_image_minicpm(
    pil_image,
    image_processor,
    max_slice_nums: int = 9,
    downsample_mode: str = "16x",
):
    """Run the MiniCPM image processor on one PIL image.

    Args:
        pil_image: a single PIL.Image (RGB conversion is handled by the processor).
        image_processor: a ``MiniCPMV4_6ImageProcessor`` (or its Pil variant).
        max_slice_nums: cap on high-res slices; match what the *processor* used to
            build text placeholders so token counts stay aligned.
        downsample_mode: "16x" (default) or "4x". Must match the value passed to the
            model's ``encode_images`` / ``config.downsample_mode``.
    """
    out = image_processor(
        pil_image,
        return_tensors="pt",
        max_slice_nums=max_slice_nums,
        downsample_mode=downsample_mode,
    )

    pixel_values = out["pixel_values"]            # [1, C, patch_size, L]
    target_sizes = out["target_sizes"]            # [num_patches, 2]  (int32)
    num_patches = int(out["num_patches_per_image"][0])

    return {
        "und_pixel_values": pixel_values[0].contiguous(),   # [C, patch_size, L]
        "und_target_sizes": target_sizes,                   # [num_patches, 2]
        "und_num_patches": num_patches,                     # int
    }