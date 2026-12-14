"""Pictures read as Thinking Machines' renderer reads them (D49): PNG, JPEG, WebP, GIF and BMP are answered, a JPEG
without its end marker is read as the whole one is, and any other format or a damaged file is a 400 in the server's own
fixed words, quoting nothing of the decoder's; a PNG of more chunks, or a GIF of more comment, than a picture needs is
refused before it is read (D50); the server answers the next request.

    python3 picture_probe.py https://127.0.0.1:8100 <ca.crt>

The sample pictures are bytes kept here (Pillow wrote them once: 40x24 noise), so the probe needs no library.
"""
import base64
import json
import random
import ssl
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

BASE, CA = sys.argv[1], sys.argv[2]
CTX = ssl.create_default_context(cafile=CA)
WORDS = "An image could not be read as PNG, JPEG, WebP, GIF or BMP"
CROWDED = "An image holds more parts than a picture needs"

JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABsSFBcUERsXFhceHBsgKEIrKCUlKFE6PTBCYFVlZF9VXVtqeJmBanGQc1tdhbWGkJ6jq62r"
    "Z4C8ybqmx5moq6T/2wBDARweHigjKE4rK06kbl1upKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSk"
    "pKT/wAARCAAYACgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQID"
    "AAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlq"
    "c3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3"
    "+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEI"
    "FEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImK"
    "kpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwBW"
    "zv2MTs27sk4BycDvx29ajWM7tmSu0bmY5yDg9fXt+Y+lNVmZwAWIx97gEHgYGfy6VMhAwD8q8AKoPDZPYfT+Q70PRi5tbkO8hnzkAgBt"
    "555wT7cjP/1qk+cyOi5DEHBz8x9Bx3yT1/8Ar1Kw3kclBwcnDY75Hp6e2M1EqFZA/mZYja2zAK5xyMdM07u3QN7Jj5XffvDZwpy2funu"
    "eec+30ooZguN4JKrkEgD8R/n+lFOnTlNe6KVuqI5SFXklg4wXbknoTnr04/nS5+VlJw5AB4Jz3+mevb1GaKKcNXZmiSt/XYcZWZ94+XB"
    "4LsBu45Ht3/P2od1LrkArkFcg4H4jIxz/L1oorDrYVP37XHXBEq7mGCy/MQe3pkj8O386KKK0i+XRD9ndbtH/9k="
)
WEBP = base64.b64decode(
    "UklGRiQCAABXRUJQVlA4IBgCAADQCgCdASooABgAPzWAuVOvKCYiqq354CaJbACdMoMgMR16AP+VuoOeV0yjovfVK/zj76dI9m8prgBp"
    "Gpn3i4fAeUAJDRW4ehUuzwQ45cU6WvjEdyHuBNTV9izr4l6hoADNUOQEuArph4QF7VLWyoGeDTVGPIJwqk1eepMr5cgC6L+PW/IDc2H7"
    "meRqM7s5DVuY7MnKeXCijXg1hm+Rrd+gXET4IgpDz5WQIugObburKe/ZC1IiNRPNtfXqWlBcU/jpmfu241cjp4O9obQXqpTEMtntMos7"
    "KjYnwfxXrbLW7eYiRyCI+TwqMN8HWZWNuMYR2eM0gultTON/x3dCiEqTuuan3+mc8iRGwKMhPTHLxTGpfoDRslVKAPTr1EfLzRViGNBa"
    "2q16gDrQFsSFGDAvdk2nygzmKJ8mGvfsNp3LRj/s8kQBhQ+rJVfu4J5e1mGbeESufJtyfPyLTkHJo5aoL+wSkq7raQ27wSuhwoq5lIOK"
    "xcJqCW+quJSw708xAlMRbhi+KjPg3DvzkVveDROlUrP8vTZ2Eo3+kvPB0nBrDl9/zAKfQ7r+xc1zIQbCRoBzqbDpq4fthHQkJonrQFuf"
    "z6ylYHkVg2XUc2SqLkH/ZRAPsbo4dJTZSoKSE1zrJDZ9dQCP/VXmi/RnxUtoUEUhxRHyMNFirgfv0E0waApnkScvxrjdr2cC8HxGXfM/"
    "cRk/uKJ6wAAAAA=="
)
GIF = base64.b64decode(
    "R0lGODdhKAAYAIcAAAAAADMAAGYAAJkAAMwAAP8AAAAzADMzAGYzAJkzAMwzAP8zAABmADNmAGZmAJlmAMxmAACZADOZAGaZAJmZAMyZ"
    "AADMADPMAGbMAJnMAMzMAP/MAGb/AJn/AMz/AAAAMzMAM2YAM5kAM8wAMwAzMzMzM2YzM5kzM8wzM/8zMwBmMzNmM2ZmM5lmM8xmM/9m"
    "MwCZMzOZM2aZM5mZM8yZM/+ZMwDMMzPMM2bMM5nMM8zMM//MMwD/MzP/M2b/M5n/M///MzMAZmYAZpkAZswAZv8AZgAzZjMzZmYzZpkz"
    "ZswzZv8zZgBmZjNmZmZmZplmZsxmZv9mZgCZZjOZZmaZZpmZZsyZZv+ZZgDMZjPMZmbMZpnMZszMZgD/ZjP/Zmb/Zpn/Zsz/Zv//ZgAA"
    "mTMAmWYAmZkAmcwAmf8AmQAzmTMzmWYzmZkzmcwzmf8zmQBmmTNmmWZmmZlmmcxmmf9mmQCZmTOZmWaZmZmZmcyZmf+ZmQDMmTPMmWbM"
    "mZnMmczMmf/MmQD/mTP/mWb/mZn/mcz/mf//mTMAzGYAzJkAzMwAzP8AzAAzzDMzzGYzzJkzzMwzzP8zzABmzDNmzGZmzJlmzMxmzP9m"
    "zACZzDOZzGaZzJmZzMyZzP+ZzADMzDPMzGbMzJnMzMzMzP/MzDP/zGb/zJn/zMz/zP//zAAA/zMA/2YA/5kA/8wA//8A/wAz/zMz/2Yz"
    "/5kz/8wz//8z/wBm/zNm/2Zm/5lm/8xm//9m/wCZ/zOZ/2aZ/5mZ/8yZ//+Z/wDM/zPM/2bM/5nM/8zM///M/wD//2b//5n//8z//wAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "ACwAAAAAKAAYAEAI/wA1iYLBZYOwNhJu2ACBQwaKKb1AyYnhyxGXX2l2sPIB4lMeLhNQgcJBqIwkDaKmhJp0AwWCHLMSBKFhqoetOTju"
    "kMLxI1ODEhqwQFBA6UALDYXm0PhUo0kCBzuMaYGkAs6oD4s6Pco0SYelGWsGVfgFpZcCVBQWbCoWAxOiGCk8+AFzpNWcSGmIbar06lOW"
    "LyfS+Jlx6EkQIGdccWnUqESkEFCAJTKCB8GmHLUg3XEBpUgkA4Im4SrVCkSMXSgwraiSQNYvCzti6ICjicKSX4AybdpFCs6UT3escALm"
    "QtMbPLgumeqQxgkbSQo2BeCTR9SMNpdEQYohQkcrCq9GCf9T4inRDUdKVFnS4OlJEhl2KlTItAanjRkgtuSgpOeELSYfgCJDIpXkoUgs"
    "AzxRySM4JFMCEzl4AAMbT/ThxxFJ6FHKGYoA4YkGchxhgQgxXFIMKyZ8YcQRs7zAgChZIOBHDpjMwAYNZWggTA5R0NEBCQhkEYICdtxB"
    "wgFfZBLBGh3AMYgnXuDSQSJLZBKCJEbgcEgZRiDDwhBLrBBDFra80Mcmh8SxhhtO4NBFAXsQIYoKYZQQixKK7PDDCb9gMIMvg9ywRzE0"
    "EHGJDBdkQAQLGvCQwiQrOJKBFhL80ggMI+CQhRU6FLJKLRPU4UkGashwQDF9ZNBDEsi0UIUoOvz/AAgKwkxwBCMwbEKIFQfYckAbKGzy"
    "ASacHMALJG9IYEMGfbz6gw95cCLECB+cMAcJyPThihJP6DDHI5AskAMseNpBxiuzKIFCGSssoAUDZyxgBjEt8DGJMFVgcsMqUdhygwI9"
    "IHEFJKTcsQACf9DwwQVc2HFFBIlMgcIsLWTCgRYHZNKELmRwYEolkviRBRmfOHHCJVxoknEfB4AiyRyqMPLAA77wwYoYB2xSxh+moBAC"
    "C1YI4ccSjYDiSRMkDLDJH4gMokcHJSQhRQGbpOD0GkpwkIYtOpwSQiZYFOMGG1UMI0AtOLThiAFfWOBJCSPgYUMxgzSCBhZVQNHJAJSs"
    "/5GLF020gcMclOgAhhlslDKGHi9MUUcFNIiiDAp+aMBEBalEEoYAvJiSAyRVDPKJJMoaEQwAoLRQShNb/PCBJqBwokQyjxCyCSafCHDD"
    "Giv00UIss0xySiN4YCBIL1d8kokLtcjAxCEw2PEJJGwMIocGbJCSwxRzGFFFDrL08kMjVejxiwts4HCLE8cMgccrP8DA0hCawPKAFiDs"
    "gMckMzxBBQ4DIMUMPJGLTWiiBXl4RBwugAIGyGBPNUiBBv6gixC0gAaqMAIWJiGBPfyCFAhwQi6GEYIBaMAHmbgBGB7QBl+gABg20AMO"
    "LMGHT7CABXn4Qg6UAIob4AASBOCBLaBmgAsaTCEWnTgCGCJgCQTAYhZJ2AQqRgAGV8jgDFygAAXkYIIctCAQLvCBHQKhgxv44hKgcEMe"
    "BgCFSLThEVpQAxCU0AtHFCMScXAEC1SwBgTQAQcFYMSYbvCLO9DgB4LQQwVoNQE9MMESK2iDIRpgBzeUIQdVoEMaaLEILOBCC7WIBKWG"
    "AAM1MIAOBfiBAviwBEdcAQGhoEEcQHECEwQEADs="
)
BMP = base64.b64decode(
    "Qk3GAAAAAAAAADYAAAAoAAAACAAAAAYAAAABABgAAAAAAJAAAADEDgAAxA4AAAAAAAAAAAAAe32Xd2GDpnCNgHR2YoKDbXqBfIeKeYmN"
    "fotihnV7eYOIhYyHd4OhcpZ1YaeYgHuEjGVWe31qdYeDfZKNj5GOjI54cIqUgH96eHZiaYBrhpVyip98b4NzeG9nioqGh5p7mneHcIZ3"
    "h3WJgGx9eW13bn5lgouSXXOUdX+Tbntlcl+CdmxxoWePl4JobpF/f4Z6"
)
TIFF = base64.b64decode(
    "SUkqAAgAAAAKAAABBAABAAAACAAAAAEBBAABAAAABgAAAAIBAwADAAAAhgAAAAMBAwABAAAAAQAAAAYBAwABAAAAAgAAABEBBAABAAAA"
    "jAAAABUBAwABAAAAAwAAABYBBAABAAAABgAAABcBBAABAAAAkAAAABwBAwABAAAAAQAAAAAAAAAIAAgACACTf3Vle26CX3JxbHaPZ6Fo"
    "gpd/kW56hn+Hd5p3hnCJdYd9bIB3bXllfm6Si4KUc11idnhrgGlylYZ8n4pzg29nb3iGiop7modWZYxqfXuDh3WNkn2OkY94joyUinB6"
    "f4Bii357dYaIg3mHjIWhg3d1lnKYp2GEe4CXfXuDYXeNcKZ2dICDgmKBem2Kh3yNiXk="
)
ICO = base64.b64decode(
    "AAABAAEAEBAAAAAAIABLAwAAFgAAAIlQTkcNChoKAAAADUlIRFIAAAAQAAAAEAgCAAAAkJFoNgAAAxJJREFUeJwFwUtQEmEAAGD4XRZY"
    "dhdcXvISAsUHmliKkjbaZNYlp2HKS4e6NNOxqVunrp261K1ppkONh5oprcaZLMdHRj5QzEegAqLLc3nDsqyw9H3818+mRN2fU7PXX+qW"
    "XIGiTMgm+kcVy0mTxb4OFbNCCqmKnU1xf1uyPmNCexHQnHkX/Nl+ZFy86MedjcP5o57l/Z9wIS8NwbxtRpskahg0vVesRebEReYkKwA5"
    "mAjh1UxXvNlCfaNIGwFc+o5PFtwdoOz9CYaWk0wUqhqurD3gKuVA3AtWjY+OvS5VXAyJrpnxQtGMXPDjjgPKiPvSQfsSe+jw7V3ErKH+"
    "AwUZHIkw4Co9/1i0LUD0APHNifea0YEdTrItk/HF4sWuafX4alaphyV/osfNxLhSh2TAqk62YFmQbFO6zfpg34gbT5YdVfxeafFcWFrz"
    "mDYSgt19zUhJATT7ZBoIMoD8kq2JpFSlIewsgePMbj3FQgXbfnKSaG1nb3J1NI+40m/oIzmJaq2fHPeh9f4ZoW+4UcsiKgakyBaNA+J1"
    "q3l9U6HwacSPqTu1VWtcpKDT06R52JZuhOyVp7GkP6VCNV6sswhAOVch3q6fOG8jwuORiRBfHdFt1bXIOHlnZZPcEmWh1HzQJIyytr9d"
    "3we5ASi4c+JkRzHTzqmyPawmOezf0xl6lo54+BkhTsvZJjBkLzFNhjE3Ty5Xh1KEBvUtXyqggoeyQkOPO177vftcsTtKeW85ub6vw9al"
    "HrCsLYXPH1LKybMojByoFMZyQsnUch8UCQV8/tRiGgrgEztmo4+V/RpD9OU4yFK5XnU0F4M3LFPS0R95711opdvfgSym3SWgynPvb3Dr"
    "/FZlSc/DzaEfRjPkclpi83V1NpODDWxB3pID10Wta7NufVru2dRXVBN5OsfMNUBWuCxJqdpoYPgTHUowwhivrX5WDvYySv2L2L9XxNrJ"
    "YJ6v3AhgBVkIxSxhEyHoXhWrEA844EPBQZbi/JIqnwvm47FozIZeNgx4xJS74ezJ5qGc/ojNagoRlidtqvkF/wGoCoEq+QEPJAAAAABJ"
    "RU5ErkJggg=="
)


def png() -> bytes:
    w, h = 40, 24
    rows = b"".join(b"\x00" + bytes(random.randrange(256) for _ in range(w * 3)) for _ in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def post(data: bytes, mime: str):
    body = {"model": "inkling-2-mini", "max_tokens": 2, "reasoning_effort": "none", "kv_scope": f"pic-{time.time()}",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64," + base64.b64encode(data).decode()}},
                {"type": "text", "text": "hi"}]}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return repr(e)[:80], ""


def main():
    ok = []
    PNG = png()
    tokens = {}
    for name, data, mime in (("PNG", PNG, "png"), ("JPEG", JPEG, "jpeg"), ("WebP", WEBP, "webp"), ("GIF", GIF, "gif"),
                             ("BMP", BMP, "bmp"), ("JPEG without its end marker", JPEG[:-2], "jpeg")):
        status, answer = post(data, mime)
        good = status == 200
        tokens[name] = answer["usage"]["prompt_tokens"] if good else None
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {status}, prompt of {tokens[name]} tokens")
    good = tokens["JPEG"] is not None and tokens["JPEG"] == tokens["JPEG without its end marker"]
    ok.append(good)
    print(f"{'ok  ' if good else 'FAIL'} the JPEG without its end marker is the same prompt as the whole one")
    for name, data, mime in (("TIFF", TIFF, "tiff"), ("ICO named a PNG", ICO, "png"), ("a PNG cut in half", PNG[: len(PNG) // 2], "png"),
                             ("bytes that are no picture", b"hello there", "png"), ("an empty picture", b"", "png")):
        status, answer = post(data, mime)
        after, _ = post(PNG, "png")
        good = status == 400 and WORDS in answer and after == 200
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {status} {str(answer)[:160]!r}; the next request {after}")
    empty = struct.pack(">I", 0) + b"zzZz" + struct.pack(">I", zlib.crc32(b"zzZz") & 0xFFFFFFFF)
    comment = b"\x21\xfe" + (b"\xff" + b"c" * 255) * 300 + b"\x00"
    table = 13 + 3 * (2 << (GIF[10] & 7))
    for name, data, mime in (("a PNG of 1,000,100 chunks", PNG[:33] + empty * 1_000_100 + PNG[33:], "png"),
                             ("a GIF with 76,500 bytes of comment", GIF[:table] + comment + GIF[table:], "gif")):
        t = time.monotonic()
        status, answer = post(data, mime)
        took = time.monotonic() - t
        after, _ = post(PNG, "png")
        good = status == 400 and CROWDED in answer and after == 200
        ok.append(good)
        print(f"{'ok  ' if good else 'FAIL'} {name}: {status} after {took:.1f} s {str(answer)[:120]!r}; the next request {after}")
    # The model card's range (D54): a side of 4,096 pixels is read, a side of 4,097 is refused in the server's words.
    def grey(w, h):
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

        rows = (b"\x00" + bytes(w)) * h
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))

    status, answer = post(grey(4096, 4096), "png")
    image_tokens = answer["usage"]["prompt_tokens_details"]["multimodal_tokens"]["image"] if status == 200 else None
    good = status == 200 and image_tokens == 103 * 103 + 1
    ok.append(good)
    print(f"{'ok  ' if good else 'FAIL'} an image of 4,096 by 4,096 pixels: {status}, {image_tokens} image tokens")
    status, answer = post(grey(4097, 40), "png")
    after, _ = post(PNG, "png")
    good = status == 400 and "4,096 pixels a side" in answer and after == 200
    ok.append(good)
    print(f"{'ok  ' if good else 'FAIL'} an image 4,097 pixels wide: {status} {str(answer)[:120]!r}; the next request {after}")
    print(f"{sum(ok)}/{len(ok)} passed")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
