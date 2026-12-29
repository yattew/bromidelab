"""ICC profile generation and RGB output color space conversion."""

from __future__ import annotations

import struct

import numpy as np


def _s15fixed16(val: float) -> bytes:
    return struct.pack(">i", int(round(val * 65536.0)))


def _make_icc_xyz_tag(xyz: tuple[float, float, float]) -> bytes:
    return b"XYZ " + b"\x00" * 4 + _s15fixed16(xyz[0]) + _s15fixed16(xyz[1]) + _s15fixed16(xyz[2])


def _make_icc_curv_gamma(gamma: float) -> bytes:
    return b"curv" + b"\x00" * 4 + struct.pack(">IH", 1, int(round(gamma * 256.0))) + b"\x00\x00"


def _make_icc_desc(text: str) -> bytes:
    raw = text.encode("ascii", errors="replace") + b"\x00"
    return b"desc" + b"\x00" * 4 + struct.pack(">I", len(raw)) + raw + b"\x00" * 12


def _make_icc_text(text: str) -> bytes:
    return b"text" + b"\x00" * 4 + text.encode("ascii", errors="replace") + b"\x00"


def _build_rgb_icc(
    desc: str,
    r_xyz: tuple[float, float, float],
    g_xyz: tuple[float, float, float],
    b_xyz: tuple[float, float, float],
    gamma: float,
) -> bytes:
    tags: list[tuple[bytes, bytes]] = [
        (b"desc", _make_icc_desc(desc)),
        (b"cprt", _make_icc_text("BromideLab")),
        (b"wtpt", _make_icc_xyz_tag((0.9642, 1.0, 0.8249))),
        (b"rXYZ", _make_icc_xyz_tag(r_xyz)),
        (b"gXYZ", _make_icc_xyz_tag(g_xyz)),
        (b"bXYZ", _make_icc_xyz_tag(b_xyz)),
        (b"rTRC", _make_icc_curv_gamma(gamma)),
        (b"gTRC", _make_icc_curv_gamma(gamma)),
        (b"bTRC", _make_icc_curv_gamma(gamma)),
    ]
    header_size = 128
    table_size = 4 + 12 * len(tags)
    offset = header_size + table_size
    tag_table = bytearray(struct.pack(">I", len(tags)))
    body = bytearray()
    for sig, payload in tags:
        pad = (-len(payload)) % 4
        tag_table += struct.pack(">4sII", sig, offset, len(payload))
        body += payload + b"\x00" * pad
        offset += len(payload) + pad
    total_size = header_size + len(tag_table) + len(body)
    header = bytearray(header_size)
    struct.pack_into(">I", header, 0, total_size)
    header[8:12] = struct.pack(">BBBB", 2, 0x40, 0, 0)
    header[12:16] = b"mntr"
    header[16:20] = b"RGB "
    header[20:24] = b"XYZ "
    header[36:40] = b"acsp"
    header[68:80] = _s15fixed16(0.9642) + _s15fixed16(1.0) + _s15fixed16(0.8249)
    return bytes(header + tag_table + body)


_ICC_CACHE: dict[str, bytes] = {}
_SRGB_TO_P3 = np.array(
    [
        [0.8224621, 0.1775380, 0.0000000],
        [0.0331941, 0.9668058, 0.0000000],
        [0.0170827, 0.0723974, 0.9105199],
    ],
    dtype=np.float32,
)
_SRGB_TO_ADOBE = np.array(
    [
        [0.7151463, 0.2848537, 0.0000000],
        [0.0000000, 1.0000000, 0.0000000],
        [0.0000000, 0.0411659, 0.9588341],
    ],
    dtype=np.float32,
)


def _get_icc_profile(color_space: str) -> bytes | None:
    cs = (color_space or "").lower()
    if cs in _ICC_CACHE:
        return _ICC_CACHE[cs]
    try:
        if cs == "srgb":
            from PIL import ImageCms

            prof = ImageCms.createProfile("sRGB")
            data = ImageCms.ImageCmsProfile(prof).tobytes()
        elif cs == "display_p3":
            data = _build_rgb_icc(
                "Display P3",
                (0.5151, 0.2412, -0.0011),
                (0.2920, 0.6922, 0.0419),
                (0.1571, 0.0666, 0.7841),
                2.2,
            )
        elif cs == "adobe_rgb":
            data = _build_rgb_icc(
                "Adobe RGB (1998)",
                (0.6097, 0.3111, 0.0195),
                (0.2053, 0.6257, 0.0609),
                (0.1492, 0.0632, 0.7446),
                2.19921875,
            )
        else:
            return None
        _ICC_CACHE[cs] = data
        return data
    except Exception:
        return None


def convert_color_space_u8(rgb_u8: np.ndarray, color_space: str | None) -> tuple[np.ndarray, bytes | None]:
    """Convert sRGB u8 array to requested output space and return matching ICC bytes."""
    cs = (color_space or "").lower()
    if cs not in ("srgb", "display_p3", "adobe_rgb"):
        return rgb_u8, None
    icc = _get_icc_profile(cs)
    if cs == "srgb":
        return rgb_u8, icc
    arr = np.asarray(rgb_u8, dtype=np.float32) / np.float32(255.0)
    lin = np.where(arr <= np.float32(0.04045), arr / np.float32(12.92), ((arr + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4))
    mat = _SRGB_TO_P3 if cs == "display_p3" else _SRGB_TO_ADOBE
    conv = np.clip(lin @ mat.T, 0.0, 1.0)
    if cs == "display_p3":
        enc = np.where(conv <= np.float32(0.0031308), conv * np.float32(12.92), np.float32(1.055) * (conv ** np.float32(1.0 / 2.4)) - np.float32(0.055))
    else:
        enc = conv ** np.float32(1.0 / 2.19921875)
    out_u8 = np.clip(enc * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    return out_u8, icc
