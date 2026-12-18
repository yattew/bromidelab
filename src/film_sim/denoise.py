"""Multi-stage RAW denoising: Apple Silicon Metal OIDN subgrid + Multi-Scale Garrote Wavelet Chroma."""

import atexit
import threading
from typing import Any

import cv2
import numpy as np

try:
    import pyoidn
except ImportError:  # pragma: no cover - optional fallback if wheel unavailable
    pyoidn = None

_OIDN_LOCK = threading.Lock()
_OIDN_DEVICE: Any = None
_OIDN_DEV_TYPE: int | None = None
_OIDN_DEV_LOCK = threading.Lock()


def _release_oidn_device() -> None:
    global _OIDN_DEVICE, _OIDN_DEV_TYPE
    with _OIDN_DEV_LOCK:
        if _OIDN_DEVICE is not None:
            try:
                _OIDN_DEVICE.release()
            except Exception:
                pass
            _OIDN_DEVICE = None
            _OIDN_DEV_TYPE = None


atexit.register(_release_oidn_device)


def _get_oidn_device() -> tuple[Any, int]:
    """Lazily initialize a persistent Metal (or CPU fallback) OIDN device."""
    if pyoidn is None:
        raise RuntimeError("pyoidn is not installed")
    with _OIDN_DEV_LOCK:
        global _OIDN_DEVICE, _OIDN_DEV_TYPE
        if _OIDN_DEVICE is not None and _OIDN_DEV_TYPE is not None:
            return _OIDN_DEVICE, _OIDN_DEV_TYPE

        for dev_type in (pyoidn.OIDN_DEVICE_TYPE_METAL, pyoidn.OIDN_DEVICE_TYPE_CPU):
            dev = None
            try:
                dev = pyoidn.Device(dev_type)
                dev.commit()
                if dev.get_error() is None:
                    _OIDN_DEVICE = dev
                    _OIDN_DEV_TYPE = dev_type
                    return _OIDN_DEVICE, _OIDN_DEV_TYPE
            except Exception:
                pass
            if dev is not None:
                try:
                    dev.release()
                except Exception:
                    pass

        raise RuntimeError("Failed to initialize any Intel OIDN execution device")


def estimate_noise_sigma(img: np.ndarray) -> float:
    """Measure Anscombe noise std via Haar HH1 wavelet MAD cleanly without striding pixels."""
    h, w, _ = img.shape
    if h > 1400 or w > 1400:
        cy, cx = h // 2, w // 2
        hy, hx = min(512, h // 2), min(512, w // 2)
        sample = img[cy - hy : cy + hy, cx - hx : cx + hx]
    else:
        sample = img
    y_s = np.maximum(
        np.float32(0.2627) * sample[..., 0]
        + np.float32(0.6780) * sample[..., 1]
        + np.float32(0.0593) * sample[..., 2],
        np.float32(0.0),
    )
    guide = np.sqrt(y_s + np.float32(0.002))
    hh = (guide[0:-1:2, 0:-1:2] - guide[0:-1:2, 1::2] - guide[1::2, 0:-1:2] + guide[1::2, 1::2]) * np.float32(0.5)
    return float(np.median(np.abs(hh - np.median(hh)))) / 0.6745


def recommend_nr_for_sigma(noise_sigma: float, *, modern_film: bool = False) -> tuple[float, float]:
    """Map measured proxy Anscombe sigma (~0.002 base ISO -> ~0.009 ISO 10k) to natural Chroma/Luma NR."""
    t = max(0.0, min(1.0, (float(noise_sigma) - 0.0020) / 0.0070))
    if modern_film:
        chroma = round(55.0 + 40.0 * (t ** 0.72))
        luma = round(16.0 + 30.0 * t)
    else:
        chroma = round(48.0 + 44.0 * (t ** 0.75))
        luma = round(12.0 + 32.0 * t)
    return float(chroma), float(luma)


def _oidn_subgrid_step(height: int, width: int, is_proxy: bool) -> int:
    min_dim = min(height, width)
    if min_dim < 64:
        return 1
    if is_proxy:
        return 2
    return 3 if min_dim >= 96 else 2


def _run_oidn_pass(arr: np.ndarray, step: int, dev: Any, dev_type: int) -> np.ndarray:
    h, w, _ = arr.shape
    out = np.zeros_like(arr)
    use_cpu_shared = dev_type == pyoidn.OIDN_DEVICE_TYPE_CPU
    b_in = b_out = None
    try:
        if not use_cpu_shared:
            sh_max = (h + step - 1) // step
            sw_max = (w + step - 1) // step
            nbytes_max = sh_max * sw_max * 3 * 4
            b_in = pyoidn.Buffer(dev, nbytes_max, storage=pyoidn.OIDN_STORAGE_HOST)
            b_out = pyoidn.Buffer(dev, nbytes_max, storage=pyoidn.OIDN_STORAGE_HOST)

        with pyoidn.Filter(dev, pyoidn.OIDN_FILTER_TYPE_RT) as flt:
            flt.set_bool("hdr", True)
            flt.set_quality(pyoidn.OIDN_QUALITY_HIGH)
            for dy in range(step):
                for dx in range(step):
                    sub = np.ascontiguousarray(arr[dy::step, dx::step])
                    sh, sw, _ = sub.shape
                    if sh == 0 or sw == 0:
                        continue
                    sub_out = np.empty_like(sub)
                    if use_cpu_shared:
                        flt.set_image(pyoidn.OIDN_IMAGE_COLOR, sub, pyoidn.OIDN_FORMAT_FLOAT3)
                        flt.set_image(pyoidn.OIDN_IMAGE_OUTPUT, sub_out, pyoidn.OIDN_FORMAT_FLOAT3)
                        flt.commit()
                        flt.execute()
                    else:
                        b_in.write(0, sub.nbytes, sub)
                        flt.set_image(pyoidn.OIDN_IMAGE_COLOR, b_in, pyoidn.OIDN_FORMAT_FLOAT3, width=sw, height=sh)
                        flt.set_image(pyoidn.OIDN_IMAGE_OUTPUT, b_out, pyoidn.OIDN_FORMAT_FLOAT3, width=sw, height=sh)
                        flt.commit()
                        flt.execute()
                        b_out.read(0, sub.nbytes, sub_out)
                    out[dy::step, dx::step] = sub_out

            if err := dev.get_error():
                raise RuntimeError(f"OIDN filter execution error: {err}")
    finally:
        if b_in is not None:
            try:
                b_in.release()
            except Exception:
                pass
        if b_out is not None:
            try:
                b_out.release()
            except Exception:
                pass
    return out


def run_oidn_subgrid(linear_rec2020: np.ndarray, *, is_proxy: bool = False) -> np.ndarray:
    """Execute Intel OIDN RT HDR across strided subgrids with automatic Metal reset & CPU fallback."""
    arr = np.ascontiguousarray(
        np.nan_to_num(np.maximum(linear_rec2020, np.float32(0.0)), nan=0.0, posinf=64.0, neginf=0.0),
        dtype=np.float32,
    )
    h, w, _ = arr.shape
    step = _oidn_subgrid_step(h, w, is_proxy)

    with _OIDN_LOCK:
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                dev, dev_type = _get_oidn_device()
                out = _run_oidn_pass(arr, step, dev, dev_type)
                return np.maximum(out, np.float32(0.0)).astype(np.float32)
            except Exception as exc:
                last_err = exc
                _release_oidn_device()
                if attempt == 0:
                    continue

        # Final resilient CPU OIDN fallback if Metal stays unhealthy under memory pressure
        cpu_dev = None
        try:
            cpu_dev = pyoidn.Device(pyoidn.OIDN_DEVICE_TYPE_CPU)
            cpu_dev.commit()
            if err := cpu_dev.get_error():
                raise RuntimeError(f"OIDN CPU fallback init error: {err}")
            out = _run_oidn_pass(arr, step, cpu_dev, pyoidn.OIDN_DEVICE_TYPE_CPU)
            return np.maximum(out, np.float32(0.0)).astype(np.float32)
        except Exception:
            if last_err is not None:
                raise last_err
            raise
        finally:
            if cpu_dev is not None:
                try:
                    cpu_dev.release()
                except Exception:
                    pass


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - np.float32(lo)) / np.float32(max(hi - lo, 1e-6)), 0.0, 1.0)
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def _hh1_sigma(plane: np.ndarray) -> float:
    h2, w2 = (plane.shape[0] // 2) * 2, (plane.shape[1] // 2) * 2
    if h2 < 4 or w2 < 4:
        return 0.0025
    hh = (
        plane[:h2:2, :w2:2]
        - plane[:h2:2, 1:w2:2]
        - plane[1:h2:2, :w2:2]
        + plane[1:h2:2, 1:w2:2]
    ) * np.float32(0.5)
    return float(np.median(np.abs(hh)) / 0.6745)


def _shrink_chroma_plane(
    plane: np.ndarray,
    sig_noise: float,
    chroma_s: float,
    shadow_boost: np.ndarray,
    edge_protect: np.ndarray,
    sigmas: tuple[float, ...],
    mults: tuple[float, ...],
) -> np.ndarray:
    """Apply 4-scale shadow-aware Garrote wavelet shrinkage on an opponent chroma plane."""
    cur = plane
    out_p = np.zeros_like(plane)
    for sigma_px, mult in zip(sigmas, mults):
        nxt = cv2.GaussianBlur(cur, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
        band = cur - nxt
        thr = np.float32(sig_noise * mult * (0.35 + 1.55 * chroma_s)) * shadow_boost
        mag = np.abs(band)
        shrink_ratio = np.clip(1.0 - (thr * thr) / (mag * mag + np.float32(1e-8)), 0.0, 1.0)
        keep = np.float32(1.0) - np.float32(chroma_s) * edge_protect * (np.float32(1.0) - shrink_ratio)
        out_p += band * keep
        cur = nxt
    out_p += cur
    return out_p


def apply_multiscale_denoise(
    raw_lin: np.ndarray,
    oidn_lin: np.ndarray | None = None,
    *,
    chroma_nr: float = 0.0,
    luma_nr: float = 0.0,
    is_proxy: bool = False,
) -> np.ndarray:
    """Combine OIDN 3x3 structure/luma cleanup with 4-scale opponent-chroma wavelet cloud removal."""
    chroma_s = max(0.0, min(1.0, float(chroma_nr) / 100.0))
    luma_s = max(0.0, min(1.0, float(luma_nr) / 100.0))
    if chroma_s <= 1e-3 and luma_s <= 1e-3:
        return raw_lin

    if oidn_lin is None:
        oidn_lin = run_oidn_subgrid(raw_lin, is_proxy=is_proxy)

    # Smooth monotonic perceptual blend for Luma NR (preserves subtle organic texture around mid values)
    luma_w = np.float32(0.90 * (luma_s ** 1.05))
    y_raw = np.maximum(
        np.float32(0.2627) * raw_lin[..., 0]
        + np.float32(0.6780) * raw_lin[..., 1]
        + np.float32(0.0593) * raw_lin[..., 2],
        np.float32(1e-6),
    )
    y_cln = np.maximum(
        np.float32(0.2627) * oidn_lin[..., 0]
        + np.float32(0.6780) * oidn_lin[..., 1]
        + np.float32(0.0593) * oidn_lin[..., 2],
        np.float32(1e-6),
    )
    y_target = np.float32(1.0 - luma_w) * y_raw + luma_w * y_cln

    if chroma_s <= 1e-3:
        return np.clip(raw_lin * (y_target / y_raw)[..., None], 0.0, None).astype(np.float32)

    # Stage 3: Opponent-chroma wavelet cloud eradication starting from OIDN-cleaned chromatic base
    # Blend raw vs OIDN chroma smoothly before wavelet cloud shrinking so 0..100 slider scales cleanly
    oidn_c = oidn_lin * (y_raw / y_cln)[..., None]
    base_c = raw_lin * np.float32(1.0 - min(1.0, chroma_s * 1.15)) + oidn_c * np.float32(min(1.0, chroma_s * 1.15))
    del oidn_c

    p_src = np.power(np.maximum(base_c, np.float32(0.0)) + np.float32(1e-4), np.float32(1.0 / 2.2))
    del base_c
    yp = (
        np.float32(0.2627) * p_src[..., 0]
        + np.float32(0.6780) * p_src[..., 1]
        + np.float32(0.0593) * p_src[..., 2]
    )
    c1 = p_src[..., 0] - yp
    c2 = p_src[..., 2] - yp
    del p_src

    # Measure high-freq noise floor from pre-OIDN perceptual raw chroma so OIDN attenuation doesn't under-estimate clouds
    p_raw = np.power(np.maximum(raw_lin, np.float32(0.0)) + np.float32(1e-4), np.float32(1.0 / 2.2))
    yp_raw = (
        np.float32(0.2627) * p_raw[..., 0]
        + np.float32(0.6780) * p_raw[..., 1]
        + np.float32(0.0593) * p_raw[..., 2]
    )
    proxy_gain = 1.35 if is_proxy else 1.0
    sig1 = max(_hh1_sigma(p_raw[..., 0] - yp_raw) * proxy_gain, 0.0026)
    sig2 = max(_hh1_sigma(p_raw[..., 2] - yp_raw) * proxy_gain, 0.0032)
    del p_raw, yp_raw

    shadow_boost = np.float32(1.0) + np.float32(0.85) * (np.float32(1.0) - _smoothstep(0.08, 0.36, yp))
    # Use clean OIDN perceptual luma gradient for rock-solid edge locking
    L_clean = np.power(np.clip(y_cln, 0.0, 2.5), np.float32(1.0 / 2.2))
    edge_grad = np.hypot(cv2.Sobel(L_clean, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L_clean, cv2.CV_32F, 0, 1, ksize=3))
    edge_protect = np.clip(np.float32(1.0) - edge_grad / np.float32(0.25), 0.45, 1.0)
    del L_clean, edge_grad

    sigmas = (1.2, 2.8, 6.2, 13.5) if is_proxy else (1.6, 4.0, 9.5, 22.0)
    mults = (2.0, 1.75, 1.50, 1.25)

    c1_clean = _shrink_chroma_plane(c1, sig1, chroma_s, shadow_boost, edge_protect, sigmas, mults)
    c2_clean = _shrink_chroma_plane(c2, sig2, chroma_s, shadow_boost, edge_protect, sigmas, mults)
    del c1, c2, shadow_boost, edge_protect

    rp = yp + c1_clean
    bp = yp + c2_clean
    gp = (yp - np.float32(0.2627) * rp - np.float32(0.0593) * bp) / np.float32(0.6780)
    del yp, c1_clean, c2_clean
    rgb_lin = np.maximum(
        np.power(np.maximum(np.stack([rp, gp, bp], axis=-1), np.float32(0.0)), np.float32(2.2)) - np.float32(1e-4),
        np.float32(0.0),
    )
    del rp, gp, bp

    y_out_rgb = np.maximum(
        np.float32(0.2627) * rgb_lin[..., 0]
        + np.float32(0.6780) * rgb_lin[..., 1]
        + np.float32(0.0593) * rgb_lin[..., 2],
        np.float32(1e-6),
    )
    return np.clip(rgb_lin * (y_target / y_out_rgb)[..., None], 0.0, None).astype(np.float32)
