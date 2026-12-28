"""WebGPU WGSL Ratio Corrected Demosaicing (RCD) adapter for 2x2 Bayer RAW files.

Provides a clean-room multi-pass GPU Bayer ISP & demosaicing path matching
LibRaw's Rec.2020 linear output, white balance normalization, highlight clipping,
and Orientation=1 flip semantics. Includes bounded buffer pooling, bind-group
reuse, atomic non-finite checking, and parity-preserving tiling for frames
exceeding device buffer limits. Automatically falls back to RawPyDecoder on any
non-Bayer sensor (X-Trans, mono, 4-color, linear DNG) or GPU error.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import logging
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any
import weakref

import numpy as np
import rawpy

from bromidelab.pipeline.context import CancelledError, CancelToken

log = logging.getLogger("bromidelab.gpu_demosaic")

_SHADER_DIR = Path(__file__).resolve().parent / "shaders"
_SHADER_PATHS = (
    _SHADER_DIR / "bayer_rcd_demosaic.wgsl",
    _SHADER_DIR / "bayer_pre_isp.wgsl",
    _SHADER_DIR / "bayer_post_isp.wgsl",
)
_WG_SIZE = 16

# ISP feature flag bits (DemosaicParams.cfg.w)
FLAG_HOTPIXEL = 1
FLAG_GREEN_EQ = 2
FLAG_PDAF = 4
FLAG_HIGHLIGHT_RECOVERY = 8
FLAG_DEFRINGE = 16
FLAG_LATERAL_CA = 32
FLAG_FBDD = 64
HIGH_ISO_FBDD_THRESHOLD = 3200
_DEFAULT_FLAGS_MASK = (
    FLAG_HOTPIXEL
    | FLAG_GREEN_EQ
    | FLAG_HIGHLIGHT_RECOVERY
    | FLAG_DEFRINGE
)
_SONY_PDAF_MARKERS = ("ilce-", "zv-e", "dsc-rx1")
_SONY_SHORT_PDAF_RE = re.compile(
    r"\ba(?:6\d{3}|7(?:\s?[rcsm])?(?:\s?(?:ii|iii|iv|v|2|3|4|5))?|9(?:\s?(?:ii|iii|2|3))?)\b"
)
_OOM_RE = re.compile(r"\b(?:out[\s_-]?of[\s_-]?memory|outofmemory|oom)\b", re.IGNORECASE)
_DEFAULT_ISP_PARAMS = (0.25, 0.015, 0.04, 0.75)
_DEFAULT_DEFRINGE_STRENGTH = 0.65
_DEFAULT_DEFRINGE_EDGE_THRESH = 0.03

# Buffer pool & tiling limits
_MAX_POOLED_SLOTS = 4
_LOW_RAM_SLOT_CAP_BYTES = 512_000_000
_DEFAULT_SLOT_CAP_BYTES = 2_000_000_000
_BYTES_PER_PIXEL_SLOT = 44  # raw(<=4) + 4*plane(16) + 2*out(24)
_MAX_CONSECUTIVE_ERRORS = 3
_RETRY_COOLDOWN_S = 30.0
_FLAGS_BYTES = 16
_ZERO_FLAGS = b"\x00" * _FLAGS_BYTES
_TILE_MAX_DIM = 4096
_TILE_OVERLAP = 16
_TILE_MAX_PIXELS = 16_000_000

# ITU-R BT.2020 (D65) -> CIE XYZ (D65), exact inverse of XYZ_TO_REC2020.
_REC2020_TO_XYZ = np.array(
    [
        [0.63695805, 0.14461690, 0.16888098],
        [0.26270021, 0.67799807, 0.05930172],
        [0.00000000, 0.02807269, 1.06098506],
    ],
    dtype=np.float64,
)

# Uniform buffer layout matching DemosaicParams in bayer_rcd_demosaic.wgsl:
# 5x vec4<u32> + 10x vec4<f32> = 240 bytes.
_PARAMS_STRUCT = struct.Struct("<20I40f")

_PASS_NAMES = (
    "norm_wb_pass",
    "hotpixel_pass",
    "green_eq_pdaf_pass",
    "bayer_fbdd_pass",
    "rcd_vh_pass",
    "rcd_green_pass",
    "rcd_diag_rb_pass",
    "rcd_card_rb_pass",
    "cam_to_rec2020_orient_pass",
)


def _dispatch_dims(w: int, h: int) -> tuple[int, int]:
    return ((w + _WG_SIZE - 1) // _WG_SIZE, (h + _WG_SIZE - 1) // _WG_SIZE)


def _is_low_ram_host() -> bool:
    try:
        from bromidelab.hardware import is_low_ram_host

        return is_low_ram_host()
    except Exception:
        return True


def _pack_f16_pair_to_f32(a: float, b: float) -> float:
    """Pack two float16 values into a float32 bit pattern for WGSL unpack2x16float."""
    arr16 = np.array([a, b], dtype=np.float16)
    return float(arr16.view(np.float32)[0])


def _estimate_bayer_noise_sigmas(
    raw_vis: np.ndarray,
    pattern: tuple[int, int, int, int],
    bl: tuple[float, float, float, float],
    ir: tuple[float, float, float, float],
    wb: tuple[float, float, float, float],
    iso: int | None = None,
) -> tuple[float, float, float]:
    """Estimate per-channel (R, G, B) shadow noise sigma in post-WB normalized b_cfa units.

    Uses a fast strided subsample and robust MAD of step-2 Bayer differences (< 1 ms on 24MP).
    """
    ch_sigmas: dict[int, list[float]] = {0: [], 1: [], 2: []}
    h, w = int(raw_vis.shape[0]), int(raw_vis.shape[1])
    step = 8 if max(h, w) >= 3000 else 4
    if step % 2 != 0:
        step += 1

    try:
        for ph in range(4):
            py, px = divmod(ph, 2)
            sub = raw_vis[py::step, px::step]
            if sub.shape[0] < 4 or sub.shape[1] < 4:
                continue
            vals = (sub.astype(np.float32) - np.float32(bl[ph])) * np.float32(ir[ph] * wb[ph])
            # Restrict to lower 65% to focus on shadow/midtone noise floor, not specular edges.
            thresh = float(np.percentile(vals, 65))
            dh = vals[:, 1:] - vals[:, :-1]
            mask_h = (vals[:, 1:] <= thresh) & (vals[:, :-1] <= thresh)
            samples = np.abs(dh[mask_h]) if np.any(mask_h) else np.abs(dh.ravel())
            if samples.size < 8:
                continue
            mad = float(np.median(samples))
            # 1.4826 / sqrt(2) converts MAD of pairwise differences to single-pixel sigma.
            sigma = mad * 1.048356
            if np.isfinite(sigma) and sigma > 0.0:
                ch_sigmas[pattern[ph]].append(sigma)
    except Exception:
        pass

    iso_f = float(iso) if (iso is not None and iso > 0) else 3200.0
    base_fb = 0.004 * (iso_f / 3200.0) ** 0.7
    out: list[float] = []
    for c in range(3):
        if ch_sigmas[c]:
            s = float(np.median(ch_sigmas[c]))
        else:
            wb_c = float(np.mean([wb[ph] for ph in range(4) if pattern[ph] == c]))
            s = base_fb * max(wb_c, 1.0)
        out.append(float(np.clip(s, 1e-4, 0.25)))
    return (out[0], out[1], out[2])


def _safe_destroy(buf: Any) -> None:
    if buf is None:
        return
    try:
        buf.destroy()
    except Exception:
        pass


def _destroy_pool_slot(slot: dict[str, Any]) -> None:
    for key in (
        "b_raw",
        "b_cfa",
        "b_vh",
        "b_green",
        "b_blue",
        "b_out",
        "b_stage",
        "b_flags",
        "b_flags_stage",
    ):
        _safe_destroy(slot.get(key))


def _read_raw_camera_model(path: Path | str | None) -> str | None:
    """Fast pure-stdlib TIFF IFD0 Make/Model reader (~0.05 ms)."""
    if path is None:
        return None
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(8)
            if len(hdr) < 8:
                return None
            endian_tag = hdr[:2]
            if endian_tag == b"II":
                bo = "<"
            elif endian_tag == b"MM":
                bo = ">"
            else:
                return None
            magic, ifd_off = struct.unpack(f"{bo}HI", hdr[2:8])
            if magic != 42 or ifd_off < 8:
                return None

            fh.seek(ifd_off)
            count_raw = fh.read(2)
            if len(count_raw) < 2:
                return None
            (num_entries,) = struct.unpack(f"{bo}H", count_raw)
            if num_entries <= 0 or num_entries > 512:
                return None
            entries = fh.read(num_entries * 12)
            if len(entries) < num_entries * 12:
                return None

            make: str | None = None
            model: str | None = None
            for i in range(num_entries):
                off = i * 12
                tag, typ, cnt = struct.unpack(f"{bo}HHI", entries[off : off + 8])
                if tag not in (0x010F, 0x0110) or typ != 2 or cnt == 0 or cnt > 256:
                    continue
                val_field = entries[off + 8 : off + 12]
                if cnt <= 4:
                    raw_s = val_field[:cnt]
                else:
                    (str_off,) = struct.unpack(f"{bo}I", val_field)
                    if str_off < 8:
                        continue
                    fh.seek(str_off)
                    raw_s = fh.read(cnt)
                text = raw_s.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
                if tag == 0x010F and text:
                    make = text
                elif tag == 0x0110 and text:
                    model = text
                if make is not None and model is not None:
                    break

            if make and model:
                return model if model.lower().startswith(make.lower()) else f"{make} {model}"
            return model or make
    except Exception:
        return None


def _is_pdaf_camera(model: str | None) -> bool:
    """Return True if camera model matches known Sony PDAF mirrorless bodies."""
    if not model:
        return False
    m = model.lower()
    if any(tok in m for tok in _SONY_PDAF_MARKERS):
        return True
    return "sony" in m and "dslr-" not in m and _SONY_SHORT_PDAF_RE.search(m) is not None


def _oriented_shape(h: int, w: int, flip: int) -> tuple[int, int]:
    """Return final oriented (out_h, out_w) for LibRaw sizes.flip (0..7)."""
    if flip in (4, 5, 6, 7):
        return (w, h)
    return (h, w)


def _write_oriented_tile(
    out: np.ndarray,
    tile: np.ndarray,
    full_h: int,
    full_w: int,
    cy0: int,
    cy1: int,
    cx0: int,
    cx1: int,
    flip: int,
) -> None:
    """Write an unflipped tile directly into its oriented slice of `out`."""
    if flip == 1:
        out[cy0:cy1, full_w - cx1 : full_w - cx0] = tile[:, ::-1]
    elif flip == 2:
        out[full_h - cy1 : full_h - cy0, cx0:cx1] = tile[::-1, :]
    elif flip == 3:
        out[full_h - cy1 : full_h - cy0, full_w - cx1 : full_w - cx0] = tile[::-1, ::-1]
    elif flip == 4:
        out[cx0:cx1, cy0:cy1] = tile.transpose(1, 0, 2)
    elif flip == 5:
        out[full_w - cx1 : full_w - cx0, cy0:cy1] = tile.transpose(1, 0, 2)[::-1, :]
    elif flip == 6:
        out[cx0:cx1, full_h - cy1 : full_h - cy0] = tile.transpose(1, 0, 2)[:, ::-1]
    elif flip == 7:
        out[full_w - cx1 : full_w - cx0, full_h - cy1 : full_h - cy0] = tile.transpose(1, 0, 2)[::-1, ::-1]
    else:
        out[cy0:cy1, cx0:cx1] = tile


def _apply_flip(arr: np.ndarray, flip: int) -> np.ndarray:
    """Apply exact LibRaw sizes.flip (0..7) matching WGSL cam_to_rec2020_orient_pass."""
    if flip == 1:
        out = arr[:, ::-1]
    elif flip == 2:
        out = arr[::-1, :]
    elif flip == 3:
        out = arr[::-1, ::-1]
    elif flip == 4:
        out = arr.transpose(1, 0, 2)
    elif flip == 5:
        out = arr.transpose(1, 0, 2)[::-1, :]
    elif flip == 6:
        out = arr.transpose(1, 0, 2)[:, ::-1]
    elif flip == 7:
        out = arr.transpose(1, 0, 2)[::-1, ::-1]
    else:
        out = arr
    return np.ascontiguousarray(out)


def _visible_bayer_pattern(raw: rawpy.RawPy) -> np.ndarray | None:
    """Return raw.raw_pattern shifted for odd top_margin/left_margin on raw_image_visible."""
    pattern = getattr(raw, "raw_pattern", None)
    if pattern is None or pattern.shape != (2, 2):
        return None
    sizes = getattr(raw, "sizes", None)
    top = int(getattr(sizes, "top_margin", 0) or 0)
    left = int(getattr(sizes, "left_margin", 0) or 0)
    if (top & 1) or (left & 1):
        return np.roll(pattern, shift=(-(top & 1), -(left & 1)), axis=(0, 1))
    return pattern


def _extract_bayer_pattern(raw: rawpy.RawPy) -> tuple[int, int, int, int] | None:
    """Return 2x2 Bayer color codes (0=R, 1=G, 2=B) or None if not 3-color Bayer."""
    if int(raw.num_colors) != 3:
        return None
    if getattr(raw, "raw_type", None) != rawpy.RawType.Flat:
        return None
    pattern = _visible_bayer_pattern(raw)
    if pattern is None:
        return None
    desc = getattr(raw, "color_desc", b"")
    if isinstance(desc, bytes):
        desc_s = desc.decode("ascii", errors="ignore").upper()
    else:
        desc_s = str(desc).upper()
    if len(desc_s) < 4:
        return None

    # Map raw_pattern indices (0..3) via color_desc (e.g. "RGBG") to R=0, G=1, B=2.
    codes: list[int] = []
    for y in range(2):
        for x in range(2):
            p_idx = int(pattern[y, x])
            if p_idx < 0 or p_idx >= len(desc_s):
                return None
            ch = desc_s[p_idx]
            if ch == "R":
                codes.append(0)
            elif ch == "G":
                codes.append(1)
            elif ch == "B":
                codes.append(2)
            else:
                return None

    if codes.count(0) != 1 or codes.count(1) != 2 or codes.count(2) != 1:
        return None
    return (codes[0], codes[1], codes[2], codes[3])


def _compute_cam_to_rec2020(raw: rawpy.RawPy) -> np.ndarray | None:
    """Derive exact 3x3 Camera RGB -> linear Rec.2020 matrix matching LibRaw."""
    xyz_to_cam_full = getattr(raw, "rgb_xyz_matrix", None)
    if xyz_to_cam_full is None:
        return None
    xyz_to_cam = np.asarray(xyz_to_cam_full[:3, :3], dtype=np.float64)
    if xyz_to_cam.shape != (3, 3) or not np.all(np.isfinite(xyz_to_cam)):
        return None
    if float(np.abs(np.linalg.det(xyz_to_cam))) < 1e-8:
        return None

    rec2020_to_cam = xyz_to_cam @ _REC2020_TO_XYZ
    row_sums = rec2020_to_cam.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 1e-5):
        return None
    rec2020_to_cam_norm = rec2020_to_cam / row_sums
    try:
        cam_to_rec2020 = np.linalg.inv(rec2020_to_cam_norm)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(cam_to_rec2020)):
        return None
    return cam_to_rec2020


def _phase_metadata(
    raw: rawpy.RawPy,
    pattern: tuple[int, int, int, int],
) -> tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]:
    """Build per-2x2-phase (black_level, inv_range, wb_scale, sat_raw, sat_norm)."""
    bl_raw = list(getattr(raw, "black_level_per_channel", None) or (0, 0, 0, 0))
    if len(bl_raw) < 4:
        bl_raw = (bl_raw + [0.0] * 4)[:4]
    wl_global = float(getattr(raw, "white_level", 65535))
    wl_per_ch = list(getattr(raw, "camera_white_level_per_channel", None) or ())
    raw_pat = _visible_bayer_pattern(raw)
    if raw_pat is None:
        raw_pat = raw.raw_pattern

    wb_raw = np.asarray(getattr(raw, "camera_whitebalance", (1.0, 1.0, 1.0, 1.0)), dtype=np.float64)
    has_wb4 = wb_raw.size >= 4 and bool(np.all(np.isfinite(wb_raw[:4]))) and float(np.min(wb_raw[:4])) > 0.0
    if has_wb4:
        wb_norm4 = wb_raw[:4] / float(np.min(wb_raw[:4]))
        wb_norm3 = wb_norm4[:3]
    else:
        wb_rgb = wb_raw[:3].copy()
        if wb_rgb.size < 3 or not np.all(np.isfinite(wb_rgb)) or float(np.min(wb_rgb)) <= 0.0:
            wb_rgb = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        wb_norm3 = wb_rgb / float(np.min(wb_rgb))
        wb_norm4 = None

    bl_list: list[float] = []
    ir_list: list[float] = []
    wb_list: list[float] = []
    sat_raw_list: list[float] = []
    sat_norm_list: list[float] = []
    for ph in range(4):
        py, px = divmod(ph, 2)
        p_idx = int(raw_pat[py, px])
        bl_cand = float(bl_raw[p_idx]) if 0 <= p_idx < 4 else float(bl_raw[0])
        bl = bl_cand if np.isfinite(bl_cand) else 0.0
        cam_wl: float | None = None
        if 0 <= p_idx < len(wl_per_ch):
            cand = float(wl_per_ch[p_idx])
            if np.isfinite(cand) and cand > bl:
                cam_wl = cand

        # Match LibRaw postprocess(): raw.white_level is the effective midtone range
        # (Sony ARWs report camera_white_level_per_channel=15360 vs white_level=16380).
        wl = wl_global
        if (not np.isfinite(wl) or wl <= bl) and cam_wl is not None:
            wl = cam_wl
        rng = max(wl - bl, 1.0)
        ir = 1.0 / rng

        # Saturation threshold in raw ADU units scales above black level by 0.985
        # so near-clipped speculars are caught safely without hurting midtones.
        sat_base = min(wl_global, cam_wl) if (np.isfinite(wl_global) and wl_global > bl and cam_wl is not None) else wl
        sat_raw_ph = max(bl + (sat_base - bl) * 0.985, bl + 1.0)
        sat_norm_ph = (sat_raw_ph - bl) * ir

        color = pattern[ph]
        bl_list.append(bl)
        ir_list.append(ir)
        sat_raw_list.append(sat_raw_ph)
        sat_norm_list.append(sat_norm_ph)
        if wb_norm4 is not None and 0 <= p_idx < 4:
            wb_list.append(float(wb_norm4[p_idx]))
        else:
            wb_list.append(float(wb_norm3[color]))

    return (
        (bl_list[0], bl_list[1], bl_list[2], bl_list[3]),
        (ir_list[0], ir_list[1], ir_list[2], ir_list[3]),
        (wb_list[0], wb_list[1], wb_list[2], wb_list[3]),
        (sat_raw_list[0], sat_raw_list[1], sat_raw_list[2], sat_raw_list[3]),
        (sat_norm_list[0], sat_norm_list[1], sat_norm_list[2], sat_norm_list[3]),
    )


class WgpuBayerDemosaic:
    """Thread-safe lazy singleton WebGPU RCD Bayer demosaicer with circuit breaker."""

    def __init__(
        self,
        device: Any | None = None,
        wgpu_mod: Any | None = None,
        *,
        shared_lock: threading.Lock | None = None,
    ) -> None:
        self._lock = shared_lock if shared_lock is not None else threading.Lock()
        self._wgpu: Any = wgpu_mod
        self._device: Any = device
        self._external_device = device is not None
        self._disabled_reason: str | None = None
        self._consecutive_errors = 0
        self._retry_after_mono = 0.0
        self._max_consecutive_errors = _MAX_CONSECUTIVE_ERRORS
        self._cooldown_s = _RETRY_COOLDOWN_S
        self._low_ram_host = _is_low_ram_host()
        self._inflight = 0
        self._pipelines: dict[str, Any] = {}
        self._bgl: dict[str, Any] = {}
        self._params_buf: Any = None
        self._pool: OrderedDict[tuple[int, int, int, int, bool, int], dict[str, Any]] = OrderedDict()
        self._adapter_name: str = ""
        self._max_storage_bytes: int = 128_000_000
        self._max_buffer_bytes: int = 256_000_000

    @property
    def adapter_name(self) -> str:
        return self._adapter_name

    def _clear_pool_locked(self) -> int:
        count = len(self._pool)
        while self._pool:
            _, slot = self._pool.popitem(last=False)
            _destroy_pool_slot(slot)
        return count

    def trim_pool(self) -> int:
        """Release pooled demosaic GPU buffers safely when no demosaic call is in flight."""
        with self._lock:
            if self._inflight > 0:
                return 0
            return self._clear_pool_locked()

    def _in_cooldown_locked(self) -> bool:
        return self._retry_after_mono > 0.0 and time.monotonic() < self._retry_after_mono

    def _trip_breaker_locked(self, reason: str, exc: Exception | None = None) -> None:
        if self._disabled_reason is None:
            self._disabled_reason = reason
            log.warning("Disabling wgpu Bayer demosaic (fallback to LibRaw): %s (%s)", reason, exc)
        self._release_locked()

    def _record_transient_error_locked(self, reason: str, exc: Exception | None = None) -> None:
        self._consecutive_errors += 1
        msg = str(exc).lower() if exc is not None else ""
        if _OOM_RE.search(msg):
            self._clear_pool_locked()
        if self._consecutive_errors >= self._max_consecutive_errors:
            self._trip_breaker_locked(
                f"{reason} ({self._consecutive_errors} consecutive failures)", exc
            )
            return
        self._retry_after_mono = time.monotonic() + self._cooldown_s
        log.warning(
            "Transient wgpu Bayer demosaic error (%d/%d), cooling down %.1fs (fallback to LibRaw): %s (%s)",
            self._consecutive_errors,
            self._max_consecutive_errors,
            self._cooldown_s,
            reason,
            exc,
        )

    def _release_locked(self) -> None:
        self._clear_pool_locked()
        _safe_destroy(self._params_buf)
        self._params_buf = None
        self._pipelines.clear()
        self._bgl.clear()
        self._device = None
        self._consecutive_errors = 0
        self._retry_after_mono = 0.0
        if self._external_device and self._disabled_reason is None:
            self._disabled_reason = "external_device_released"

    def release(self, *, locked: bool = False) -> None:
        """Destroy pooled buffers, params, pipelines, and drop device reference."""
        if locked:
            self._release_locked()
            return
        with self._lock:
            self._release_locked()

    def _ensure_ready_locked(self) -> bool:
        if self._disabled_reason is not None or self._in_cooldown_locked():
            return False
        if self._pipelines:
            return True
        try:
            wgpu = self._wgpu
            if wgpu is None:
                import wgpu as _wgpu  # type: ignore[import-not-found]

                wgpu = _wgpu
                self._wgpu = wgpu

            device = self._device
            if device is None:
                adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
                if adapter is None:
                    self._trip_breaker_locked("no WebGPU adapter available")
                    return False
                info = dict(adapter.info) if getattr(adapter, "info", None) else {}
                self._adapter_name = f"{info.get('device') or 'unknown'} ({info.get('backend_type') or 'wgpu'})"
                alims = getattr(adapter, "limits", {}) or {}
                req_limits: dict[str, int] = {}
                for k, target in (
                    ("max-storage-buffer-binding-size", 1024 * 1024 * 1024),
                    ("max-buffer-size", 1024 * 1024 * 1024),
                ):
                    avail = int(alims.get(k, 0) or 0)
                    if avail > 0:
                        req_limits[k] = min(avail, target)
                try:
                    device = (
                        adapter.request_device_sync(required_limits=req_limits)
                        if req_limits
                        else adapter.request_device_sync()
                    )
                except Exception:
                    device = adapter.request_device_sync()
                self._device = device

            limits = getattr(device, "limits", {}) or {}
            self._max_storage_bytes = int(
                limits.get("max-storage-buffer-binding-size", 128_000_000)
            )
            self._max_buffer_bytes = int(
                limits.get("max-buffer-size", 256_000_000)
            )

            code = "\n\n".join(p.read_text(encoding="utf-8") for p in _SHADER_PATHS)
            shader = device.create_shader_module(code=code, label="bromidelab_bayer_rcd")

            pipelines: dict[str, Any] = {}
            for ep in _PASS_NAMES:
                pipelines[ep] = device.create_compute_pipeline(
                    layout="auto",
                    compute={"module": shader, "entry_point": ep},
                    label=ep,
                )
            self._pipelines = pipelines
            self._bgl = {ep: p.get_bind_group_layout(0) for ep, p in pipelines.items()}
            self._params_buf = device.create_buffer(
                size=_PARAMS_STRUCT.size,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                label="rcd_params",
            )
            return True
        except Exception as exc:
            self._trip_breaker_locked("shader/pipeline init failed", exc)
            return False

    def _get_or_create_slot_locked(
        self,
        tile_w: int,
        tile_h: int,
        copy_w: int,
        copy_h: int,
        packed_even: bool,
        raw_u32_size: int,
    ) -> dict[str, Any]:
        key = (tile_w, tile_h, copy_w, copy_h, packed_even, raw_u32_size)
        slot = self._pool.get(key)
        if slot is not None:
            self._pool.move_to_end(key)
            return slot

        plane_bytes = tile_w * tile_h * 4
        out_bytes = copy_w * copy_h * 3 * 4
        raw_bytes = raw_u32_size * 4
        # Reuse the smallest pooled slot whose buffer capacities fit this tile
        # (prevents pool thrashing on smaller edge tiles with zero padding/parity loss).
        best_key: tuple[int, int, int, int, bool, int] | None = None
        best_slot: dict[str, Any] | None = None
        best_bytes = -1
        for k, cand in self._pool.items():
            if (
                cand.get("raw_bytes", 0) >= raw_bytes
                and cand.get("plane_bytes", 0) >= plane_bytes
                and cand.get("out_bytes", 0) >= out_bytes
            ):
                cb = int(cand.get("slot_bytes", 0))
                if best_slot is None or cb < best_bytes:
                    best_key = k
                    best_slot = cand
                    best_bytes = cb
        if best_slot is not None and best_key is not None:
            self._pool.move_to_end(best_key)
            return best_slot

        wgpu = self._wgpu
        device = self._device
        # 4 plane buffers (b_cfa, b_vh/b_red, b_green, b_blue) + 2 out buffers (b_out, b_stage)
        slot_bytes = raw_bytes + 4 * plane_bytes + 2 * out_bytes + 2 * _FLAGS_BYTES
        if self._low_ram_host or slot_bytes > 250_000_000:
            max_slots = 1
        elif slot_bytes < 128_000_000:
            max_slots = _MAX_POOLED_SLOTS
        else:
            max_slots = 2

        while len(self._pool) >= max_slots:
            _, evicted = self._pool.popitem(last=False)
            _destroy_pool_slot(evicted)

        rw_usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC

        created: dict[str, Any] = {}
        try:
            b_raw = device.create_buffer(
                size=raw_bytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label="rcd_raw",
            )
            created["b_raw"] = b_raw
            b_cfa = device.create_buffer(
                size=plane_bytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label="rcd_cfa",
            )
            created["b_cfa"] = b_cfa
            b_vh = device.create_buffer(
                size=plane_bytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
                label="rcd_vh",
            )
            created["b_vh"] = b_vh
            b_green = device.create_buffer(size=plane_bytes, usage=wgpu.BufferUsage.STORAGE, label="rcd_green")
            created["b_green"] = b_green
            # Reuse b_vh buffer as b_red (b_vh is dead after rcd_green_pass)
            b_red = b_vh
            b_blue = device.create_buffer(size=plane_bytes, usage=wgpu.BufferUsage.STORAGE, label="rcd_blue")
            created["b_blue"] = b_blue
            b_out = device.create_buffer(size=out_bytes, usage=rw_usage, label="rcd_out")
            created["b_out"] = b_out
            b_stage = device.create_buffer(
                size=out_bytes,
                usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
                label="rcd_stage",
            )
            created["b_stage"] = b_stage
            b_flags = device.create_buffer(
                size=_FLAGS_BYTES,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST,
                label="rcd_flags",
            )
            created["b_flags"] = b_flags
            b_flags_stage = device.create_buffer(
                size=_FLAGS_BYTES,
                usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
                label="rcd_flags_stage",
            )
            created["b_flags_stage"] = b_flags_stage

            bgl = self._bgl
            bg_entries: dict[str, list[tuple[int, Any]]] = {
                "norm_wb_pass": [
                    (0, self._params_buf),
                    (1, b_raw),
                    (2, b_cfa),
                ],
                "hotpixel_pass": [
                    (0, self._params_buf),
                    (2, b_cfa),
                    (3, b_vh),
                ],
                "green_eq_pdaf_pass": [
                    (0, self._params_buf),
                    (2, b_cfa),
                    (3, b_vh),
                ],
                "bayer_fbdd_pass": [
                    (0, self._params_buf),
                    (2, b_cfa),
                    (3, b_vh),
                ],
                "rcd_vh_pass": [
                    (0, self._params_buf),
                    (2, b_cfa),
                    (3, b_vh),
                ],
                "rcd_green_pass": [
                    (0, self._params_buf),
                    (1, b_raw),
                    (2, b_cfa),
                    (3, b_vh),
                    (4, b_green),
                ],
                "rcd_diag_rb_pass": [
                    (0, self._params_buf),
                    (2, b_cfa),
                    (4, b_green),
                    (5, b_red),
                    (6, b_blue),
                ],
                "rcd_card_rb_pass": [
                    (0, self._params_buf),
                    (4, b_green),
                    (5, b_red),
                    (6, b_blue),
                ],
                "cam_to_rec2020_orient_pass": [
                    (0, self._params_buf),
                    (1, b_raw),
                    (4, b_green),
                    (5, b_red),
                    (6, b_blue),
                    (7, b_out),
                    (8, b_flags),
                ],
            }
            bind_groups: dict[str, Any] = {}
            for ep in _PASS_NAMES:
                entries = [
                    {"binding": b_idx, "resource": {"buffer": buf}}
                    for b_idx, buf in bg_entries[ep]
                ]
                bind_groups[ep] = device.create_bind_group(
                    layout=bgl[ep],
                    entries=entries,
                    label=f"bg_{ep}",
                )
            created["bind_groups"] = bind_groups
            created["raw_bytes"] = raw_bytes
            created["plane_bytes"] = plane_bytes
            created["out_bytes"] = out_bytes
            created["slot_bytes"] = slot_bytes
            created["_pool_key"] = key
        except Exception:
            _destroy_pool_slot(created)
            raise

        self._pool[key] = created
        return created

    def _run_tile_locked(
        self,
        tile_u16: np.ndarray,
        *,
        full_w: int,
        full_h: int,
        tile_x0: int,
        tile_y0: int,
        copy_x0: int,
        copy_y0: int,
        copy_x1: int,
        copy_y1: int,
        flip: int,
        flags_mask: int,
        pattern: tuple[int, int, int, int],
        bl: tuple[float, float, float, float],
        ir: tuple[float, float, float, float],
        wb: tuple[float, float, float, float],
        sat_raw: tuple[float, float, float, float],
        sat_norm: tuple[float, float, float, float],
        isp_params: tuple[float, float, float, float],
        ca_params: tuple[float, float, float, float],
        mat_r: tuple[float, float, float, float],
        mat_g: tuple[float, float, float, float],
        mat_b: tuple[float, float, float, float],
    ) -> tuple[np.ndarray | None, float, float]:
        """Dispatch all 8 passes for one tile. Returns (array_or_None, upload_ms, gpu_readback_ms)."""
        wgpu = self._wgpu
        device = self._device

        tile_h, tile_w = int(tile_u16.shape[0]), int(tile_u16.shape[1])
        copy_w = copy_x1 - copy_x0
        copy_h = copy_y1 - copy_y0
        out_w, out_h = (copy_h, copy_w) if flip in (4, 5, 6, 7) else (copy_w, copy_h)

        npix = tile_w * tile_h
        # Use ravel() before viewing as uint32 so odd-width even-height tiles never raise ValueError.
        packed_even = (npix % 2) == 0
        raw_upload = tile_u16.ravel().view(np.uint32) if packed_even else tile_u16.ravel().astype(np.uint32)
        out_count = copy_w * copy_h * 3
        out_bytes = out_count * 4

        t_up0 = time.perf_counter()
        slot = self._get_or_create_slot_locked(
            tile_w, tile_h, copy_w, copy_h, packed_even, int(raw_upload.size)
        )
        params_bytes = _PARAMS_STRUCT.pack(
            tile_w, tile_h, out_w, out_h,
            flip, int(raw_upload.size), 1 if packed_even else 0, flags_mask,
            pattern[0], pattern[1], pattern[2], pattern[3],
            full_w, full_h, tile_x0, tile_y0,
            copy_x0, copy_y0, copy_x1, copy_y1,
            bl[0], bl[1], bl[2], bl[3],
            ir[0], ir[1], ir[2], ir[3],
            wb[0], wb[1], wb[2], wb[3],
            sat_raw[0], sat_raw[1], sat_raw[2], sat_raw[3],
            sat_norm[0], sat_norm[1], sat_norm[2], sat_norm[3],
            isp_params[0], isp_params[1], isp_params[2], isp_params[3],
            ca_params[0], ca_params[1], ca_params[2], ca_params[3],
            mat_r[0], mat_r[1], mat_r[2], mat_r[3],
            mat_g[0], mat_g[1], mat_g[2], mat_g[3],
            mat_b[0], mat_b[1], mat_b[2], mat_b[3],
        )

        device.queue.write_buffer(self._params_buf, 0, params_bytes)
        device.queue.write_buffer(slot["b_raw"], 0, raw_upload)
        device.queue.write_buffer(slot["b_flags"], 0, _ZERO_FLAGS)
        t_up1 = time.perf_counter()

        dx, dy = _dispatch_dims(tile_w, tile_h)
        enc = device.create_command_encoder(label="rcd_demosaic_enc")
        bind_groups = slot["bind_groups"]
        skip_pre_isp = (flags_mask & 7) == 0
        run_fbdd = (flags_mask & FLAG_FBDD) != 0
        for ep in _PASS_NAMES:
            if skip_pre_isp and ep in ("hotpixel_pass", "green_eq_pdaf_pass"):
                continue
            if not run_fbdd and ep == "bayer_fbdd_pass":
                continue
            cp = enc.begin_compute_pass(label=ep)
            cp.set_pipeline(self._pipelines[ep])
            cp.set_bind_group(0, bind_groups[ep])
            cp.dispatch_workgroups(dx, dy, 1)
            cp.end()
            if run_fbdd and ep == "bayer_fbdd_pass":
                enc.copy_buffer_to_buffer(slot["b_vh"], 0, slot["b_cfa"], 0, tile_w * tile_h * 4)

        enc.copy_buffer_to_buffer(slot["b_flags"], 0, slot["b_flags_stage"], 0, _FLAGS_BYTES)
        enc.copy_buffer_to_buffer(slot["b_out"], 0, slot["b_stage"], 0, out_bytes)
        device.queue.submit([enc.finish()])

        try:
            b_flags_stage = slot["b_flags_stage"]
            b_flags_stage.map_sync(mode=wgpu.MapMode.READ)
            try:
                fmv = b_flags_stage.read_mapped(copy=False)
                flag_val = int(np.frombuffer(fmv, dtype=np.uint32, count=1)[0])
            finally:
                b_flags_stage.unmap()

            if flag_val != 0:
                log.warning(
                    "wgpu Bayer demosaic atomic error flag=0x%x; falling back to LibRaw.",
                    flag_val,
                )
                pkey = slot.get("_pool_key")
                evicted = self._pool.pop(pkey, None) if pkey is not None else None
                if evicted is not None:
                    _destroy_pool_slot(evicted)
                return None, (t_up1 - t_up0) * 1000.0, (time.perf_counter() - t_up1) * 1000.0

            b_stage = slot["b_stage"]
            b_stage.map_sync(mode=wgpu.MapMode.READ)
            try:
                mv = b_stage.read_mapped(copy=False)
                out_arr = np.frombuffer(mv, dtype=np.float32, count=out_count).reshape(out_h, out_w, 3).copy()
            finally:
                b_stage.unmap()
        except Exception:
            self._clear_pool_locked()
            raise
        t_done = time.perf_counter()
        return out_arr, (t_up1 - t_up0) * 1000.0, (t_done - t_up1) * 1000.0

    def demosaic_raw(
        self,
        raw: rawpy.RawPy,
        *,
        scene_linear_scale: float = 1.80,
        cancel: CancelToken | None = None,
        return_timings: bool = False,
        flags_mask: int | None = None,
        ca_coeffs: tuple[float, float] = (0.0, 0.0),
        camera_model: str | None = None,
        source_path: Path | str | None = None,
        iso: int | None = None,
        fbdd_strength: float | None = None,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, float]] | None:
        """Attempt GPU RCD demosaicing on an open rawpy.RawPy handle.

        Returns float32 (out_h, out_w, 3) linear Rec.2020 array at Orientation=1,
        or None if the sensor is ineligible or GPU execution fails.
        """
        try:
            pattern = _extract_bayer_pattern(raw)
            if pattern is None:
                return None

            cam_to_rec2020 = _compute_cam_to_rec2020(raw)
            if cam_to_rec2020 is None:
                return None

            t0 = time.perf_counter()
            raw_vis = raw.raw_image_visible
            if raw_vis is None or raw_vis.ndim != 2 or raw_vis.dtype != np.uint16:
                return None
            h, w = int(raw_vis.shape[0]), int(raw_vis.shape[1])
            if w < 8 or h < 8:
                return None

            flip = int(getattr(raw.sizes, "flip", 0) or 0)
            if flip not in (0, 1, 2, 3, 4, 5, 6, 7):
                flip = 0

            cfa_u16 = np.ascontiguousarray(raw_vis, dtype=np.uint16)
            t_unpack = time.perf_counter()

            if cancel is not None:
                cancel.raise_if_cancelled("decode")

            if camera_model is None and source_path is not None:
                camera_model = _read_raw_camera_model(source_path)

            ca_r = float(ca_coeffs[0])
            ca_b = float(ca_coeffs[1])
            if flags_mask is None:
                eff_flags = _DEFAULT_FLAGS_MASK | (FLAG_PDAF if _is_pdaf_camera(camera_model) else 0)
            else:
                eff_flags = int(flags_mask)
            if ca_r != 0.0 or ca_b != 0.0:
                eff_flags |= FLAG_LATERAL_CA

            if fbdd_strength is None:
                if iso is not None and iso >= HIGH_ISO_FBDD_THRESHOLD:
                    # Smooth ramp from 0.65 at ISO 3200 to 1.0 at ISO 12800+.
                    eff_fbdd = float(min(1.0, 0.65 + 0.35 * ((iso - 3200.0) / 9600.0)))
                else:
                    eff_fbdd = 0.0
            else:
                eff_fbdd = float(np.clip(fbdd_strength, 0.0, 1.0))

            npix = w * h
            out_bytes = npix * 3 * 4
            plane_bytes = npix * 4
            raw_bytes = ((npix + 1) // 2) * 4 if (npix % 2) == 0 else npix * 4
            est_slot_bytes = raw_bytes + 4 * plane_bytes + 2 * out_bytes + 2 * _FLAGS_BYTES
            slot_cap_bytes = (
                _LOW_RAM_SLOT_CAP_BYTES if self._low_ram_host else _DEFAULT_SLOT_CAP_BYTES
            )
            bl, ir, wb, sat_raw, sat_norm = _phase_metadata(raw, pattern)
            scale_f = float(scene_linear_scale)
            m = (cam_to_rec2020 * scale_f).astype(np.float32)
            mat_g_w = 0.0
            mat_b_w = 0.0
            if eff_fbdd > 0.0:
                eff_flags |= FLAG_FBDD
                sigma_r, sigma_g, sigma_b = _estimate_bayer_noise_sigmas(
                    cfa_u16, pattern, bl, ir, wb, iso=iso
                )
                mat_g_w = _pack_f16_pair_to_f32(eff_fbdd, sigma_r)
                mat_b_w = _pack_f16_pair_to_f32(sigma_g, sigma_b)
            else:
                eff_flags &= ~FLAG_FBDD
            mat_r = (float(m[0, 0]), float(m[0, 1]), float(m[0, 2]), scale_f)
            mat_g = (float(m[1, 0]), float(m[1, 1]), float(m[1, 2]), mat_g_w)
            mat_b = (float(m[2, 0]), float(m[2, 1]), float(m[2, 2]), mat_b_w)
            ca_params = (ca_r, ca_b, _DEFAULT_DEFRINGE_STRENGTH, _DEFAULT_DEFRINGE_EDGE_THRESH)
        except CancelledError:
            raise
        except Exception as exc:
            log.warning("GPU Bayer demosaic setup failed (fallback to LibRaw): %s", exc)
            return None

        with self._lock:
            if cancel is not None:
                cancel.raise_if_cancelled("decode")
            if not self._ensure_ready_locked():
                return None
            max_storage_bytes = self._max_storage_bytes
            max_buffer_bytes = self._max_buffer_bytes

        need_tiling = (
            max(out_bytes, plane_bytes, raw_bytes) > max_storage_bytes
            or out_bytes > max_buffer_bytes
            or est_slot_bytes > slot_cap_bytes
        )

        if not need_tiling:
            with self._lock:
                if cancel is not None:
                    cancel.raise_if_cancelled("decode")
                if not self._ensure_ready_locked():
                    return None
                self._inflight += 1
                try:
                    out_arr, upload_ms, gpu_readback_ms = self._run_tile_locked(
                        cfa_u16,
                        full_w=w,
                        full_h=h,
                        tile_x0=0,
                        tile_y0=0,
                        copy_x0=0,
                        copy_y0=0,
                        copy_x1=w,
                        copy_y1=h,
                        flip=flip,
                        flags_mask=eff_flags,
                        pattern=pattern,
                        bl=bl,
                        ir=ir,
                        wb=wb,
                        sat_raw=sat_raw,
                        sat_norm=sat_norm,
                        isp_params=_DEFAULT_ISP_PARAMS,
                        ca_params=ca_params,
                        mat_r=mat_r,
                        mat_g=mat_g,
                        mat_b=mat_b,
                    )
                    if out_arr is None:
                        return None
                    self._consecutive_errors = 0
                    self._retry_after_mono = 0.0
                    t_done = time.perf_counter()
                    if return_timings:
                        return out_arr, {
                            "unpack_ms": (t_unpack - t0) * 1000.0,
                            "upload_ms": upload_ms,
                            "gpu_readback_ms": gpu_readback_ms,
                            "total_ms": (t_done - t0) * 1000.0,
                        }
                    return out_arr
                except CancelledError:
                    raise
                except Exception as exc:
                    self._record_transient_error_locked("demosaic execution failed", exc)
                    return None
                finally:
                    self._inflight = max(0, self._inflight - 1)

        # Multi-tile parity-preserving path for buffer-limited or slot-capped frames
        limit_bytes = min(max_storage_bytes, max_buffer_bytes)
        max_tile_pixels = min(
            _TILE_MAX_PIXELS,
            limit_bytes // 12,
            slot_cap_bytes // _BYTES_PER_PIXEL_SLOT,
        )
        if max_tile_pixels < 64 * 64:
            log.debug(
                "Device buffer limit (%d bytes, slot cap %d bytes) too small for tiling %dx%d; falling back.",
                limit_bytes, slot_cap_bytes, w, h,
            )
            return None

        step_x = min(w, _TILE_MAX_DIM)
        if step_x < w:
            step_x &= ~1
        max_tile_w = min(w, step_x + 2 * _TILE_OVERLAP)
        max_tile_h = max_tile_pixels // max(max_tile_w, 1)
        step_y = min(h, _TILE_MAX_DIM)
        if max_tile_h < step_y:
            step_y = (max_tile_h - 2 * _TILE_OVERLAP) & ~1
        elif step_y < h:
            step_y &= ~1
        if step_x < 64 or step_y < 64:
            log.debug("Computed tile step %dx%d too small for %dx%d; falling back.", step_x, step_y, w, h)
            return None

        out_h, out_w = _oriented_shape(h, w, flip)
        out_arr = np.empty((out_h, out_w, 3), dtype=np.float32)
        total_upload_ms = 0.0
        total_gpu_readback_ms = 0.0
        for cy0 in range(0, h, step_y):
            cy1 = min(h, cy0 + step_y)
            tile_y0 = max(0, (cy0 - _TILE_OVERLAP) & ~1)
            tile_y1 = min(h, cy1 + _TILE_OVERLAP)
            for cx0 in range(0, w, step_x):
                if cancel is not None:
                    cancel.raise_if_cancelled("decode")
                cx1 = min(w, cx0 + step_x)
                tile_x0 = max(0, (cx0 - _TILE_OVERLAP) & ~1)
                tile_x1 = min(w, cx1 + _TILE_OVERLAP)

                tile_u16 = np.ascontiguousarray(cfa_u16[tile_y0:tile_y1, tile_x0:tile_x1])
                with self._lock:
                    if cancel is not None:
                        cancel.raise_if_cancelled("decode")
                    if not self._ensure_ready_locked():
                        return None
                    self._inflight += 1
                    try:
                        tile_arr, up_ms, gr_ms = self._run_tile_locked(
                            tile_u16,
                            full_w=w,
                            full_h=h,
                            tile_x0=tile_x0,
                            tile_y0=tile_y0,
                            copy_x0=cx0 - tile_x0,
                            copy_y0=cy0 - tile_y0,
                            copy_x1=cx1 - tile_x0,
                            copy_y1=cy1 - tile_y0,
                            flip=0,
                            flags_mask=eff_flags,
                            pattern=pattern,
                            bl=bl,
                            ir=ir,
                            wb=wb,
                            sat_raw=sat_raw,
                            sat_norm=sat_norm,
                            isp_params=_DEFAULT_ISP_PARAMS,
                            ca_params=ca_params,
                            mat_r=mat_r,
                            mat_g=mat_g,
                            mat_b=mat_b,
                        )
                    except CancelledError:
                        raise
                    except Exception as exc:
                        self._record_transient_error_locked("demosaic execution failed", exc)
                        return None
                    finally:
                        self._inflight = max(0, self._inflight - 1)
                if tile_arr is None:
                    return None
                _write_oriented_tile(out_arr, tile_arr, h, w, cy0, cy1, cx0, cx1, flip)
                total_upload_ms += up_ms
                total_gpu_readback_ms += gr_ms

        with self._lock:
            self._consecutive_errors = 0
            self._retry_after_mono = 0.0
        t_done = time.perf_counter()
        if return_timings:
            return out_arr, {
                "unpack_ms": (t_unpack - t0) * 1000.0,
                "upload_ms": total_upload_ms,
                "gpu_readback_ms": total_gpu_readback_ms,
                "total_ms": (t_done - t0) * 1000.0,
            }
        return out_arr


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: WgpuBayerDemosaic | None = None
_BACKEND_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, WgpuBayerDemosaic]] = weakref.WeakKeyDictionary()


def trim_gpu_demosaic_pool(wgpu_backend: Any | None = None) -> int:
    """Release pooled demosaic buffers for wgpu_backend (or singleton if None) when idle."""
    inst: WgpuBayerDemosaic | None = None
    with _SINGLETON_LOCK:
        if wgpu_backend is not None:
            entry = _BACKEND_CACHE.get(wgpu_backend)
            if entry is not None:
                inst = entry[1]
        else:
            inst = _SINGLETON
    if inst is None:
        return 0
    return inst.trim_pool()


def release_gpu_demosaic(wgpu_backend: Any | None = None, *, _locked: bool = False) -> None:
    """Pop and release cached WgpuBayerDemosaic for wgpu_backend (or singleton if None)."""
    global _SINGLETON
    inst: WgpuBayerDemosaic | None = None
    with _SINGLETON_LOCK:
        if wgpu_backend is not None:
            entry = _BACKEND_CACHE.pop(wgpu_backend, None)
            if entry is not None:
                inst = entry[1]
        elif _SINGLETON is not None:
            inst = _SINGLETON
            _SINGLETON = None
    if inst is not None:
        inst.release(locked=_locked)


def get_gpu_demosaic(wgpu_backend: Any | None = None) -> WgpuBayerDemosaic | None:
    """Return a cached WgpuBayerDemosaic instance (reusing wgpu_backend device & lock safely)."""
    global _SINGLETON
    if wgpu_backend is not None:
        backend_lock = getattr(wgpu_backend, "_lock", None)
        stale: WgpuBayerDemosaic | None = None
        result: WgpuBayerDemosaic | None = None
        lock_ctx = backend_lock if backend_lock is not None else contextlib.nullcontext()
        # Lock order must match WgpuRenderBackend._release_locked(): wb._lock -> _SINGLETON_LOCK.
        with lock_ctx:
            dev = getattr(wgpu_backend, "_device", None)
            wgpu_mod = getattr(wgpu_backend, "_wgpu", None)
            with _SINGLETON_LOCK:
                cached = _BACKEND_CACHE.get(wgpu_backend)
                if dev is not None and wgpu_mod is not None:
                    if cached is not None and cached[0] is dev:
                        return cached[1]
                    if cached is not None:
                        stale = _BACKEND_CACHE.pop(wgpu_backend)[1]
                    result = WgpuBayerDemosaic(device=dev, wgpu_mod=wgpu_mod, shared_lock=backend_lock)
                    _BACKEND_CACHE[wgpu_backend] = (dev, result)
                elif cached is not None:
                    stale = _BACKEND_CACHE.pop(wgpu_backend)[1]
        if stale is not None:
            stale.release()
        return result
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = WgpuBayerDemosaic()
        return _SINGLETON


def try_decode_bayer_gpu(
    raw: rawpy.RawPy,
    *,
    scene_linear_scale: float = 1.80,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
    return_timings: bool = False,
    flags_mask: int | None = None,
    ca_coeffs: tuple[float, float] = (0.0, 0.0),
    camera_model: str | None = None,
    source_path: Path | str | None = None,
    iso: int | None = None,
    fbdd_strength: float | None = None,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]] | None:
    """Convenience entry point to run GPU RCD Bayer demosaicing with safe fallback."""
    demosaicer = get_gpu_demosaic(wgpu_backend=wgpu_backend)
    if demosaicer is None:
        return None
    return demosaicer.demosaic_raw(
        raw,
        scene_linear_scale=scene_linear_scale,
        cancel=cancel,
        return_timings=return_timings,
        flags_mask=flags_mask,
        ca_coeffs=ca_coeffs,
        camera_model=camera_model,
        source_path=source_path,
        iso=iso,
        fbdd_strength=fbdd_strength,
    )
