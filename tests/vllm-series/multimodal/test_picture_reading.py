# SPDX-License-Identifier: Apache-2.0
"""Pictures read as Thinking Machines' renderer reads them (D49): its five formats, no EXIF turn, a JPEG without its
end marker read, 16-bit grey by its high byte, the loader and Inkling's decoder agreeing, refusals in fixed words."""
import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from vllm.exceptions import VLLMValidationError
from vllm.models.inkling2.processing import decode_image
from vllm.multimodal import image as picture_rules
from vllm.multimodal.image import CROWDED_PICTURE, UNREADABLE_PICTURE, crowded_container
from vllm.multimodal.media.image import ImageMediaIO

RNG = np.random.default_rng(0)
RGB = RNG.integers(0, 256, (40, 130, 3), dtype=np.uint8)


def enc(img, fmt, **kw):
    b = io.BytesIO()
    img.save(b, fmt, **kw)
    return b.getvalue()


def png_grey16(values, transparent=None):
    h, w = values.shape
    raw = b"".join(b"\x00" + values[y].astype(">u2").tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    extra = chunk(b"tRNS", struct.pack(">H", transparent)) if transparent is not None else b""
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)) + extra
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "GIF", "BMP"])
def test_tml_formats_read(fmt):
    img = Image.fromarray(RGB)
    data = enc(img.convert("P") if fmt == "GIF" else img, fmt)
    media = ImageMediaIO().load_bytes(data)
    assert media.media.size == (130, 40)
    assert decode_image(media).shape == (40, 130, 3)


@pytest.mark.parametrize("fmt", ["TIFF", "ICO", "DIB", "PPM", "TGA", "PCX", "SGI", "QOI"])
def test_other_formats_refused_in_fixed_words(fmt):
    try:
        data = enc(Image.fromarray(RGB), fmt)
    except (KeyError, OSError, ValueError):
        pytest.skip(f"Pillow cannot write {fmt} here")
    with pytest.raises(VLLMValidationError) as e:
        ImageMediaIO().load_bytes(data)
    assert str(e.value).startswith(UNREADABLE_PICTURE)
    with pytest.raises(VLLMValidationError):
        decode_image(data)


@pytest.mark.parametrize("cut", ["half", "garbage", "empty"])
def test_damaged_refused_in_fixed_words(cut):
    png = enc(Image.fromarray(RGB), "PNG")
    data = {"half": png[: len(png) // 2], "garbage": b"hello there", "empty": b""}[cut]
    with pytest.raises(VLLMValidationError) as e:
        ImageMediaIO().load_bytes(data)
    assert str(e.value).startswith(UNREADABLE_PICTURE) and e.value.__cause__ is None


def test_jpeg_without_end_marker_read_by_both():
    jpg = enc(Image.fromarray(RGB), "JPEG")
    media = ImageMediaIO().load_bytes(jpg[:-2])
    assert np.array_equal(decode_image(media), decode_image(jpg))


def test_exif_orientation_not_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # "turn 90 degrees"
    jpg = enc(Image.fromarray(RGB), "JPEG", exif=exif.tobytes())
    media = ImageMediaIO().load_bytes(jpg)
    assert media.media.size == (130, 40)
    plain = enc(Image.fromarray(RGB), "JPEG")
    assert decode_image(media).shape == (40, 130, 3)
    assert np.array_equal(decode_image(media), decode_image(plain))


def test_sixteen_bit_grey_by_high_byte():
    values = RNG.integers(0, 65536, (50, 90), dtype=np.uint16)
    rgb = decode_image(png_grey16(values))
    for c in range(3):
        assert np.array_equal(rgb[..., c], (values >> 8).astype(np.uint8))
    assert np.array_equal(np.asarray(ImageMediaIO(image_mode=None).load_bytes(png_grey16(values)).media), values >> 8)


def test_sixteen_bit_grey_transparency_kept():
    values = RNG.integers(1, 65536, (16, 16), dtype=np.uint16)
    values[:8] = 0
    rgb = decode_image(png_grey16(values, transparent=0))
    # Fully transparent pixels show the checkerboard (204 at the first cell).
    assert (rgb[0, 0] == 204).all()
    assert np.array_equal(rgb[12, 4], np.repeat(values[12, 4] >> 8, 3).astype(np.uint8))


def test_pixel_bound_in_fixed_words(monkeypatch):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(VLLMValidationError) as e:
        ImageMediaIO().load_bytes(enc(Image.fromarray(RGB), "PNG"))
    assert "130" not in str(e.value) and "VLLM_" not in str(e.value)


def _chunk(kind, data=b""):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _png_with(extra):
    png = enc(Image.fromarray(RGB), "PNG")
    return png[:33] + extra + png[33:]  # after IHDR


def _gif_with(extensions):
    gif = enc(Image.fromarray(RGB).convert("P"), "GIF")
    table = 13 + 3 * (2 << (gif[10] & 7))
    return gif[:table] + extensions + gif[table:]


def test_png_of_too_many_chunks_refused_before_pillow(monkeypatch):
    """D50: the walk counts chunks to IEND; at the bound a PNG is read, one chunk past it refused in fixed words."""
    monkeypatch.setattr(picture_rules, "MAX_PNG_CHUNKS", 50)
    plain = enc(Image.fromarray(RGB), "PNG")
    own = 0
    at = 8
    while at < len(plain):
        own += 1
        at += 12 + struct.unpack_from(">I", plain, at)[0]
    at_bound = _png_with(_chunk(b"zzZz") * (50 - own))
    assert not crowded_container(at_bound)
    assert np.array_equal(decode_image(ImageMediaIO().load_bytes(at_bound)), RGB)
    over = _png_with(_chunk(b"zzZz") * (51 - own))
    assert crowded_container(over)
    for read in (ImageMediaIO().load_bytes, decode_image):
        with pytest.raises(VLLMValidationError) as e:
            read(over)
        assert str(e.value).startswith(CROWDED_PICTURE)


def test_gif_blocks_and_comments_bounded_before_its_picture(monkeypatch):
    monkeypatch.setattr(picture_rules, "MAX_GIF_BLOCKS", 40)
    monkeypatch.setattr(picture_rules, "MAX_GIF_COMMENT_BYTES", 1000)
    control = b"\x21\xf9\x04\x00\x00\x00\x00\x00"  # an extension of two sub-blocks: its data and its end
    ok = _gif_with(control * 19)
    assert not crowded_container(enc(Image.fromarray(RGB).convert("P"), "GIF"))
    assert not crowded_container(ok)
    assert ImageMediaIO().load_bytes(ok).media.size == (130, 40)
    assert crowded_container(_gif_with(control * 21))
    comment = b"\x21\xfe\x64" + b"c" * 100 + b"\x00"
    assert not crowded_container(_gif_with(comment * 9))
    assert crowded_container(_gif_with(comment * 11))
    with pytest.raises(VLLMValidationError) as e:
        ImageMediaIO().load_bytes(_gif_with(comment * 11))
    assert str(e.value).startswith(CROWDED_PICTURE)


@pytest.mark.parametrize("cut", [9, 20, 40, 57])
def test_a_container_the_walk_cannot_follow_is_left_to_pillow(cut):
    for whole in (enc(Image.fromarray(RGB), "PNG"), enc(Image.fromarray(RGB).convert("P"), "GIF")):
        assert not crowded_container(whole[:cut])
        with pytest.raises(VLLMValidationError) as e:
            ImageMediaIO().load_bytes(whole[:cut])
        assert str(e.value).startswith(UNREADABLE_PICTURE)


def test_a_side_over_the_cards_range_refused_before_decoding():
    wide = enc(Image.new("L", (4097, 8)), "PNG")
    with pytest.raises(VLLMValidationError) as e:
        ImageMediaIO().load_bytes(wide)
    assert "4,096 pixels a side" in str(e.value)
    assert ImageMediaIO().load_bytes(enc(Image.new("L", (4096, 8)), "PNG")).media.size == (4096, 8)
