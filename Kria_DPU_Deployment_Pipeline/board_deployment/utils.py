"""
Image pre/post-processing utilities for DPU runtime inference.
Used by app_dpu.py on the Kria KV260 board.
"""

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    from PIL import Image


def load_image(path, target_size=(256, 256)):
    """Read image, resize to target_size, normalize to [0, 1] float32."""
    if CV2_AVAILABLE:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        orig_shape = img.shape
        img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    else:
        img = Image.open(path).convert('RGB')
        orig_shape = (img.height, img.width, 3)
        img = img.resize(target_size, Image.BILINEAR)
        img_rgb = np.array(img)

    img_float = img_rgb.astype(np.float32) / 255.0
    return img_float, orig_shape


def save_image(img_float, path, orig_shape=None):
    """Save [H, W, C] float32 image in [0, 1] to disk."""
    img_clipped = np.clip(img_float, 0.0, 1.0)
    img_uint8 = (img_clipped * 255.0).astype(np.uint8)

    if CV2_AVAILABLE:
        img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
        if orig_shape is not None:
            img_bgr = cv2.resize(img_bgr, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(path, img_bgr)
    else:
        img_pil = Image.fromarray(img_uint8)
        if orig_shape is not None:
            img_pil = img_pil.resize((orig_shape[1], orig_shape[0]), Image.BICUBIC)
        img_pil.save(path)


def preprocess_for_dpu(img_float, input_fix_point):
    """Quantize float32 image to INT8 for DPU input tensor buffer."""
    scale = 2 ** input_fix_point
    img_scaled = img_float * scale
    img_int8 = np.clip(img_scaled, -128, 127).astype(np.int8)
    return np.expand_dims(img_int8, axis=0)  # Batch dimension [1, H, W, C]


def postprocess_from_dpu(output_data, output_fix_point):
    """Dequantize DPU INT8 output buffer back to float32 RGB."""
    scale = 2 ** (-output_fix_point)
    img_float = output_data[0].astype(np.float32) * scale
    return np.clip(img_float, 0.0, 1.0)
