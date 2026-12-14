"""What Thinking Machines' own renderer (`tml-renderers` 0.5.0) makes of a picture, format by format and for damaged
files (D49): a Messages body with one base64 image, read by `chat.MessageList.from_anthropic_messages` and rendered by
`renderers.Inkling2`; the image's span says the format it was read as and the width and height it was read at.

    PYTHONPATH=/root/.cache/tmlr python3 tml_pictures.py
"""
import base64
import io

import numpy as np
from PIL import Image
from tml_renderers import chat, renderers

R = renderers.Inkling2(effort=0.0)


def span_for(data, mime="image/png"):
    msgs = chat.MessageList.from_anthropic_messages([{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": mime, "data": base64.b64encode(data).decode()}}]}])
    spans, _ = R.render_for_completion(msgs)
    return [s.span for s in spans if type(s.span).__name__ == "ImageAssetPointerTokenSpan"][0]


def enc(img, fmt, **kw):
    b = io.BytesIO()
    img.save(b, fmt, **kw)
    return b.getvalue()


RGB = Image.fromarray(np.random.default_rng(0).integers(0, 256, (40, 130, 3), dtype=np.uint8))
JPG, PNG = enc(RGB, "JPEG"), enc(RGB, "PNG")
TURN = Image.Exif()
TURN[0x0112] = 6  # "turn 90 degrees"
CASES = [
    ("PNG", PNG), ("JPEG", JPG), ("WebP", enc(RGB, "WEBP")), ("GIF", enc(RGB.convert("P"), "GIF")), ("BMP", enc(RGB, "BMP")),
    ("JPEG, progressive", enc(RGB, "JPEG", progressive=True)), ("JPEG, CMYK", enc(RGB.convert("CMYK"), "JPEG")),
    ("JPEG, grey", enc(RGB.convert("L"), "JPEG")), ("JPEG whose EXIF says turn 90 degrees", enc(RGB, "JPEG", exif=TURN.tobytes())),
    ("PNG, 16-bit grey", enc(Image.new("I;16", (130, 40), 4000), "PNG")),
    ("JPEG without its end marker", JPG[:-2]), ("JPEG cut 200 bytes short", JPG[:-200]), ("JPEG with bytes after its end", JPG + b"junk" * 10),
    ("PNG cut in half", PNG[: len(PNG) // 2]), ("bytes that are no picture", b"hello there"),
]
for fmt in ("MPO", "TIFF", "ICO", "DIB", "TGA", "PPM", "PCX", "DDS", "QOI", "SGI", "JPEG2000", "AVIF", "EPS", "IM"):
    try:
        CASES.append((fmt, enc(RGB, fmt)))
    except Exception as e:  # noqa: BLE001
        print(f"{fmt}: Pillow cannot write it here ({type(e).__name__})")
for name, data in CASES:
    try:
        sp = span_for(data)
        print(f"{name}: read as {sp.format} {sp.width}x{sp.height}, {sp.num_tokens} tokens")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: refused: {str(e)[:110]}")
