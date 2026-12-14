"""Test images for vision parity, as encoded bytes: a JPEG of a photo-like gradient with noise, an RGBA PNG with
partial transparency, a palette PNG with a transparent index, a greyscale PNG, a large JPEG, and sizes that are not
multiples of 40 pixels."""
import io

import numpy as np
from PIL import Image


def _photo(w, h, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w]
    img = np.stack([(x * 255 // max(1, w - 1)), (y * 255 // max(1, h - 1)), ((x + y) * 3) % 256], -1).astype(np.int32)
    img = img + rng.integers(-20, 21, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def range_images() -> dict[str, bytes]:
    """The ends of the model card's range (D54, D57): the smallest image, one a pixel over a cell, the old profile's
    largest, the largest served, and the two thinnest."""
    out = {}

    def add(name, array, fmt, **kw):
        b = io.BytesIO()
        Image.fromarray(array).save(b, fmt, **kw)
        out[name] = b.getvalue()

    add("cell_40x40.png", _photo(40, 40, 11), "PNG")
    add("over_41x41.png", _photo(41, 41, 12), "PNG")
    add("photo_2048x2048.jpg", _photo(2048, 2048, 13), "JPEG", quality=90)
    add("strip_4096x40.png", _photo(4096, 40, 14), "PNG")
    add("strip_40x4096.png", _photo(40, 4096, 15), "PNG")
    add("photo_4096x4096.jpg", _photo(4096, 4096, 16), "JPEG", quality=90)
    return out


def images() -> dict[str, bytes]:
    import os

    if os.environ.get("VISION_SET") == "range":
        return range_images()
    out = {}
    b = io.BytesIO(); Image.fromarray(_photo(517, 391, 1)).save(b, "JPEG", quality=90); out["photo_517x391.jpg"] = b.getvalue()
    rgba = np.concatenate([_photo(300, 200, 2), np.tile(np.linspace(0, 255, 300, dtype=np.uint8), (200, 1))[..., None]], -1)
    b = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(b, "PNG"); out["alpha_300x200.png"] = b.getvalue()
    pal = Image.fromarray(_photo(120, 80, 3)).convert("P", palette=Image.ADAPTIVE, colors=16)
    b = io.BytesIO(); pal.save(b, "PNG", transparency=0); out["palette_120x80.png"] = b.getvalue()
    grey = Image.fromarray(_photo(160, 81, 4)[..., 0], "L")
    b = io.BytesIO(); grey.save(b, "PNG"); out["grey_160x81.png"] = b.getvalue()
    b = io.BytesIO(); Image.fromarray(_photo(1280, 960, 5)).save(b, "JPEG", quality=85); out["photo_1280x960.jpg"] = b.getvalue()
    return out
