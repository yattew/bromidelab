"""Denoiser port with ComputeProfile-aware OIDN subgrid + opponent-chroma wavelet denoising."""

from __future__ import annotations

import atexit
import logging
import math
import threading
import time
from typing import Any, Protocol
import weakref

import cv2
import numpy as np

from bromidelab.contracts import ComputeProfile
from bromidelab.pipeline.context import CancelledError, CancelToken
from bromidelab.pipeline.kernels import (
    _smoothstep,
    effective_chroma_strength,
    hh1_sigma as _hh1_sigma,
)

log = logging.getLogger("bromidelab.denoiser")

try:
    import pyoidn
except ImportError:  # pragma: no cover - optional fallback when pyoidn wheel unavailable
    pyoidn = None


class DenoiserPort(Protocol):
    """Port abstracting scene-linear Rec.2020 noise reduction."""

    def denoise(
        self,
        linear: np.ndarray,
        *,
        chroma_nr: float,
        luma_nr: float,
        noise_sigma: float,
        is_proxy: bool,
        compute: ComputeProfile,
        cancel: CancelToken | None = None,
        wgpu_backend: Any | None = None,
        chroma_sigmas: tuple[float, float] | None = None,
    ) -> np.ndarray: ...

    def release_device(self) -> None: ...


_Y_WEIGHTS_MAT = np.array([[0.2627, 0.6780, 0.0593]], dtype=np.float32)


def _luma(arr: np.ndarray) -> np.ndarray:
    return cv2.transform(arr, _Y_WEIGHTS_MAT).reshape(arr.shape[0], arr.shape[1])


def _shrink_chroma_plane(
    plane: np.ndarray,
    sig_noise: float,
    chroma_s: float,
    shadow_boost: np.ndarray,
    edge_protect: np.ndarray,
    sigmas: tuple[float, ...],
    mults: tuple[float, ...],
    cancel: CancelToken | None = None,
) -> np.ndarray:
    """Apply 4-scale shadow-aware Garrote wavelet shrinkage on an opponent chroma plane."""
    chroma_eff = effective_chroma_strength(chroma_s)
    cur = plane
    out_p = np.zeros_like(plane)
    for sigma_px, mult in zip(sigmas, mults):
        if cancel is not None:
            cancel.raise_if_cancelled("denoise")
        if sigma_px >= 8.0 and min(cur.shape[0], cur.shape[1]) >= 32:
            ds = 4 if sigma_px >= 16.0 else 2
            h_, w_ = cur.shape
            small = cv2.resize(cur, (max(2, w_ // ds), max(2, h_ // ds)), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), sigma_px / ds, borderType=cv2.BORDER_REFLECT)
            nxt = cv2.resize(small, (w_, h_), interpolation=cv2.INTER_LINEAR)
        else:
            nxt = cv2.GaussianBlur(cur, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
        band = cur - nxt
        thr = np.float32(sig_noise * mult * (0.35 + 1.55 * chroma_eff)) * shadow_boost
        mag = np.abs(band)
        shrink_ratio = np.clip(1.0 - (thr * thr) / (mag * mag + np.float32(1e-8)), 0.0, 1.0)
        keep = np.clip(
            np.float32(1.0) - np.float32(chroma_eff) * edge_protect * (np.float32(1.0) - shrink_ratio),
            np.float32(0.0),
            np.float32(1.0),
        )
        out_p += band * keep
        cur = nxt
    out_p += cur
    return out_p


def _apply_opponent_chroma_wavelets(
    raw_lin: np.ndarray,
    oidn_lin: np.ndarray,
    *,
    chroma_s: float,
    luma_s: float,
    is_proxy: bool,
    noise_sigma: float,
    chroma_sigmas: tuple[float, float] | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray:
    """Combine structure/luma cleanup with 4-scale opponent-chroma Garrote wavelet cloud removal."""
    raw_f = np.ascontiguousarray(raw_lin, dtype=np.float32)
    oidn_f = np.ascontiguousarray(oidn_lin, dtype=np.float32)
    if not np.isfinite(raw_f).all():
        raw_f = np.nan_to_num(raw_f, nan=0.0, posinf=64.0, neginf=0.0)
    if not np.isfinite(oidn_f).all():
        oidn_f = np.nan_to_num(oidn_f, nan=0.0, posinf=64.0, neginf=0.0)
    np.maximum(raw_f, np.float32(0.0), out=raw_f)
    np.maximum(oidn_f, np.float32(0.0), out=oidn_f)
    # Stronger per-step luma curve across 0-100, clamped at 1.0 to avoid extrapolating past OIDN.
    luma_w = np.float32(min(1.0, luma_s ** 0.72)) if luma_s > 0.0 else np.float32(0.0)
    if chroma_s <= 1e-3 and luma_w <= 1e-6:
        return raw_f
    y_raw = _luma(raw_f)
    np.maximum(y_raw, np.float32(1e-6), out=y_raw)
    y_cln = _luma(oidn_f)
    np.maximum(y_cln, np.float32(1e-6), out=y_cln)
    y_target = np.float32(1.0 - luma_w) * y_raw + luma_w * y_cln

    if chroma_s <= 1e-3:
        # Clamp denominator relative to smooth OIDN luma so zero-clipped shadows never blow up.
        gain = y_target / np.maximum(y_raw, y_cln * np.float32(0.5))
        return np.clip(
            raw_f * gain[..., None] + (y_target - y_raw * gain)[..., None], 0.0, None
        ).astype(np.float32)

    if cancel is not None:
        cancel.raise_if_cancelled("denoise")

    blend_w = np.float32(min(1.0, chroma_s * 1.15))

    # Normalize raw chroma to smooth OIDN luminance and blend clean OIDN BEFORE wavelets so
    # OIDN's high-ISO chroma clouds get suppressed without polluting OIDN with noisy y_raw/y_cln.
    raw_gain = y_cln / np.maximum(y_raw, y_cln * np.float32(0.5))
    raw_norm = raw_f * raw_gain[..., None]
    raw_c = np.maximum(raw_norm + (y_cln - _luma(raw_norm))[..., None], np.float32(0.0))
    del raw_norm, raw_gain

    base_c = raw_c * np.float32(1.0 - blend_w) + oidn_f * blend_w
    del raw_c
    base_c += np.float32(1e-4)
    cv2.pow(base_c, 1.0 / 2.2, dst=base_c)
    p_src = base_c
    yp = _luma(p_src)
    c1 = p_src[..., 0] - yp
    c2 = p_src[..., 2] - yp
    del p_src, base_c

    if chroma_sigmas is not None:
        sig1, sig2 = float(chroma_sigmas[0]), float(chroma_sigmas[1])
    else:
        p_raw = np.maximum(raw_f, np.float32(0.0))
        p_raw += np.float32(1e-4)
        cv2.pow(p_raw, 1.0 / 2.2, dst=p_raw)
        yp_raw = _luma(p_raw)
        sigma_in = float(noise_sigma) if math.isfinite(noise_sigma) else 0.0
        fallback_sig = max(0.0026, sigma_in * 0.65)
        fallback_sig2 = max(0.0032, fallback_sig)
        raw_s1 = _hh1_sigma(p_raw[..., 0] - yp_raw)
        raw_s2 = _hh1_sigma(p_raw[..., 2] - yp_raw)
        sig1 = max(fallback_sig, raw_s1) if math.isfinite(raw_s1) else fallback_sig
        sig2 = max(fallback_sig2, raw_s2) if math.isfinite(raw_s2) else fallback_sig2
        if math.isfinite(noise_sigma) and noise_sigma > 1e-5:
            cap1 = max(fallback_sig * 2.5, float(noise_sigma) * 1.6)
            cap2 = max(fallback_sig2 * 2.5, float(noise_sigma) * 1.6)
            sig1 = min(sig1, cap1)
            sig2 = min(sig2, cap2)
        del p_raw, yp_raw

    shadow_boost = np.float32(1.0) + np.float32(0.85) * (np.float32(1.0) - _smoothstep(0.08, 0.36, yp))
    L_clean = np.clip(y_cln, 0.0, 2.5)
    cv2.pow(L_clean, 1.0 / 2.2, dst=L_clean)
    edge_grad = np.hypot(
        cv2.Sobel(L_clean, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(L_clean, cv2.CV_32F, 0, 1, ksize=3),
    )
    edge_protect = np.clip(np.float32(1.0) - edge_grad / np.float32(0.25), 0.45, 1.0)
    del L_clean, edge_grad

    sigmas = (1.6, 4.0, 9.5, 22.0)
    mults = (2.0, 1.75, 1.50, 1.25)

    c1_clean = _shrink_chroma_plane(c1, sig1, chroma_s, shadow_boost, edge_protect, sigmas, mults, cancel)
    c2_clean = _shrink_chroma_plane(c2, sig2, chroma_s, shadow_boost, edge_protect, sigmas, mults, cancel)
    del c1, c2, shadow_boost, edge_protect

    rp = yp + c1_clean
    bp = yp + c2_clean
    gp = (yp - np.float32(0.2627) * rp - np.float32(0.0593) * bp) / np.float32(0.6780)
    del yp, c1_clean, c2_clean
    clean_c = np.stack([rp, gp, bp], axis=-1)
    del rp, gp, bp
    np.maximum(clean_c, np.float32(0.0), out=clean_c)
    cv2.pow(clean_c, 2.2, dst=clean_c)
    clean_c -= np.float32(1e-4)
    np.maximum(clean_c, np.float32(0.0), out=clean_c)

    y_out_rgb = _luma(clean_c)
    np.maximum(y_out_rgb, np.float32(1e-6), out=y_out_rgb)
    return np.clip(clean_c * (y_target / y_out_rgb)[..., None], 0.0, None).astype(np.float32)


def _oidn_subgrid_step(height: int, width: int, is_proxy: bool) -> int:
    min_dim = min(height, width)
    if min_dim < 64:
        return 1
    if is_proxy:
        return 2
    return 3 if min_dim >= 96 else 2


class WaveletChromaDenoiser:
    """Pure CPU/OpenCV fallback denoiser using edge-aware bilateral luma + Garrote chroma wavelets."""

    def denoise(
        self,
        linear: np.ndarray,
        *,
        chroma_nr: float,
        luma_nr: float,
        noise_sigma: float,
        is_proxy: bool,
        compute: ComputeProfile,
        cancel: CancelToken | None = None,
        wgpu_backend: Any | None = None,
        chroma_sigmas: tuple[float, float] | None = None,
    ) -> np.ndarray:
        chroma_s = max(0.0, min(1.0, float(chroma_nr) / 100.0))
        luma_s = max(0.0, min(1.0, float(luma_nr) / 100.0))
        if chroma_s <= 1e-3 and luma_s <= 1e-3:
            return linear
        if cancel is not None:
            cancel.raise_if_cancelled("denoise")

        arr = np.ascontiguousarray(
            np.nan_to_num(np.maximum(linear, np.float32(0.0)), nan=0.0, posinf=64.0, neginf=0.0),
            dtype=np.float32,
        )
        # Build perceptual guide for gentle bilateral pre-clean standing in for OIDN base.
        p = np.power(arr + np.float32(1e-4), np.float32(1.0 / 2.2))
        sigma_in = float(noise_sigma) if math.isfinite(noise_sigma) else 0.0
        sigma_c = max(0.015, sigma_in * (3.5 + 8.0 * max(chroma_s, luma_s)))
        d = 5 if is_proxy else 7
        p_clean = cv2.bilateralFilter(p, d=d, sigmaColor=sigma_c, sigmaSpace=3.0 if is_proxy else 4.5)
        clean_lin = np.maximum(np.power(np.maximum(p_clean, np.float32(0.0)), np.float32(2.2)) - np.float32(1e-4), 0.0)
        return _apply_opponent_chroma_wavelets(
            arr,
            clean_lin,
            chroma_s=chroma_s,
            luma_s=luma_s,
            is_proxy=is_proxy,
            noise_sigma=noise_sigma,
            chroma_sigmas=chroma_sigmas,
            cancel=cancel,
        )

    def release_device(self) -> None:
        return None


class NoopDenoiser:
    """Pass-through denoiser returning input unchanged."""

    def denoise(
        self,
        linear: np.ndarray,
        *,
        chroma_nr: float,
        luma_nr: float,
        noise_sigma: float,
        is_proxy: bool,
        compute: ComputeProfile,
        cancel: CancelToken | None = None,
        wgpu_backend: Any | None = None,
        chroma_sigmas: tuple[float, float] | None = None,
    ) -> np.ndarray:
        if cancel is not None:
            cancel.raise_if_cancelled("denoise")
        return linear

    def release_device(self) -> None:
        return None


class OidnSubgridDenoiser:
    """Intel OIDN subgrid RT HDR HIGH + 4-scale opponent-chroma Garrote wavelets.

    Strictly honors ComputeProfile(device='metal'|'cpu'|'auto', max_threads=N):
    releases any held Metal device when switching to 'cpu' or on release_device(),
    configures numThreads for CPU devices, and checks cancel between subgrid passes.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._device: Any = None
        self._dev_type: int | None = None
        self._dev_mode: str | None = None  # "metal" | "cpu"
        self._dev_threads: int = 0
        self._metal_cooldown_until: float = 0.0
        self._fallback = WaveletChromaDenoiser()
        self._warned_reasons: set[str] = set()

        weak_self = weakref.ref(self)

        def _cleanup() -> None:
            inst = weak_self()
            if inst is not None:
                inst.release_device()

        atexit.register(_cleanup)

    def release_device(self) -> None:
        with self._lock:
            self._metal_cooldown_until = 0.0
            self._release_locked()

    def _release_locked(self) -> None:
        if self._device is not None:
            try:
                self._device.release()
            except Exception:
                pass
            self._device = None
            self._dev_type = None
            self._dev_mode = None
            self._dev_threads = 0

    def _create_device_locked(self, mode: str, max_threads: int) -> tuple[Any, int, str]:
        assert pyoidn is not None
        metal_in_cooldown = time.monotonic() < self._metal_cooldown_until
        if mode == "cpu" or metal_in_cooldown:
            order = [(pyoidn.OIDN_DEVICE_TYPE_CPU, "cpu")]
        else:
            order = [(pyoidn.OIDN_DEVICE_TYPE_METAL, "metal"), (pyoidn.OIDN_DEVICE_TYPE_CPU, "cpu")]

        for dev_type, dev_name in order:
            dev = None
            try:
                dev = pyoidn.Device(dev_type)
                if dev_name == "cpu" and max_threads > 0:
                    dev.set_int("numThreads", int(max_threads))
                dev.commit()
                if dev.get_error() is None:
                    self._device = dev
                    self._dev_type = dev_type
                    self._dev_mode = dev_name
                    self._dev_threads = int(max_threads) if dev_name == "cpu" else 0
                    if dev_name == "metal":
                        self._metal_cooldown_until = 0.0
                    return dev, dev_type, dev_name
            except Exception:
                pass
            if dev_name == "metal":
                self._metal_cooldown_until = time.monotonic() + 60.0
            if dev is not None:
                try:
                    dev.release()
                except Exception:
                    pass
        raise RuntimeError(f"Failed to initialize OIDN device for mode={mode!r}")

    def _acquire_device_locked(self, compute: ComputeProfile) -> tuple[Any, int]:
        want_mode = compute.device
        want_threads = int(compute.max_threads)

        if self._device is not None and self._dev_type is not None:
            if want_mode == "cpu":
                if self._dev_mode == "cpu" and self._dev_threads == want_threads:
                    return self._device, self._dev_type
                # Release Metal (or differently-threaded CPU) device immediately.
                self._release_locked()
            elif want_mode == "metal":
                if self._dev_mode == "metal":
                    return self._device, self._dev_type
                if (
                    self._dev_mode == "cpu"
                    and self._dev_threads == want_threads
                    and time.monotonic() < self._metal_cooldown_until
                ):
                    return self._device, self._dev_type
                self._release_locked()
            else:  # "auto"
                if self._dev_mode == "metal":
                    return self._device, self._dev_type
                if (
                    self._dev_mode == "cpu"
                    and self._dev_threads == want_threads
                    and time.monotonic() < self._metal_cooldown_until
                ):
                    return self._device, self._dev_type
                self._release_locked()

        dev, dev_type, _ = self._create_device_locked(want_mode, want_threads)
        return dev, dev_type

    def _run_oidn_pass(
        self,
        arr: np.ndarray,
        step: int,
        dev: Any,
        dev_type: int,
        cancel: CancelToken | None,
    ) -> np.ndarray:
        assert pyoidn is not None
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
                sub_in_means: list[float] = []
                sub_out_means: list[float] = []
                for dy in range(step):
                    for dx in range(step):
                        if cancel is not None:
                            cancel.raise_if_cancelled("denoise")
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
                            flt.set_image(
                                pyoidn.OIDN_IMAGE_COLOR, b_in, pyoidn.OIDN_FORMAT_FLOAT3, width=sw, height=sh
                            )
                            flt.set_image(
                                pyoidn.OIDN_IMAGE_OUTPUT, b_out, pyoidn.OIDN_FORMAT_FLOAT3, width=sw, height=sh
                            )
                            flt.commit()
                            flt.execute()
                            if hasattr(dev, "wait"):
                                dev.wait()
                            b_out.read(0, sub.nbytes, sub_out)
                        if err := dev.get_error():
                            raise RuntimeError(f"OIDN filter execution error on subgrid ({dy},{dx}): {err}")
                        if not np.isfinite(sub_out).all():
                            raise RuntimeError(f"OIDN returned non-finite output on subgrid ({dy},{dx})")
                        in_mean = float(np.mean(sub))
                        out_mean = float(np.mean(np.maximum(sub_out, np.float32(0.0))))
                        if (
                            in_mean > 1e-3
                            and out_mean < in_mean * 0.05
                            and (float(np.percentile(sub, 95)) > 1e-2 or float(np.median(sub)) > 5e-3)
                        ):
                            raise RuntimeError(
                                f"OIDN subgrid ({dy},{dx}) collapsed to near-zero "
                                f"(in_mean={in_mean:.5f}, out_mean={out_mean:.5f})"
                            )
                        sub_in_means.append(in_mean)
                        sub_out_means.append(out_mean)
                        out[dy::step, dx::step] = sub_out

                if step > 1 and len(sub_out_means) >= 4:
                    med_in = float(np.median(sub_in_means))
                    med_out = float(np.median(sub_out_means))
                    if med_in > 1e-3 and med_out > 1e-3:
                        for i, (im, om) in enumerate(zip(sub_in_means, sub_out_means)):
                            severe_drop = im > med_in * 0.7 and om < med_out * 0.25
                            partial_div = (
                                med_in > 5e-3
                                and abs(im / med_in - 1.0) < 0.15
                                and abs(om / med_out - 1.0) > 0.35
                            )
                            if severe_drop or partial_div:
                                raise RuntimeError(
                                    f"OIDN subgrid #{i} diverged from peers "
                                    f"(in={im:.5f}/{med_in:.5f}, out={om:.5f}/{med_out:.5f})"
                                )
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

    def _run_oidn_subgrid(
        self,
        arr: np.ndarray,
        *,
        is_proxy: bool,
        compute: ComputeProfile,
        cancel: CancelToken | None,
    ) -> np.ndarray:
        if pyoidn is None:
            raise RuntimeError("pyoidn is not installed")
        h, w, _ = arr.shape
        step = _oidn_subgrid_step(h, w, is_proxy)
        pad_h = (step - (h % step)) % step
        pad_w = (step - (w % step)) % step
        if step > 1 and (pad_h or pad_w):
            work = np.ascontiguousarray(
                cv2.copyMakeBorder(arr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT),
                dtype=np.float32,
            )
            need_crop = True
        else:
            work = arr
            need_crop = False

        with self._lock:
            last_err: Exception | None = None
            tried_cpu = False
            for attempt in range(2):
                if cancel is not None:
                    cancel.raise_if_cancelled("denoise")
                try:
                    dev, dev_type = self._acquire_device_locked(compute)
                    if dev_type == pyoidn.OIDN_DEVICE_TYPE_CPU:
                        tried_cpu = True
                    out = self._run_oidn_pass(work, step, dev, dev_type, cancel)
                    if need_crop:
                        out = out[:h, :w]
                    if not np.isfinite(out).all():
                        out = np.nan_to_num(out, nan=0.0, posinf=64.0, neginf=0.0)
                    return np.maximum(out, np.float32(0.0)).astype(np.float32)
                except CancelledError:
                    raise
                except Exception as exc:
                    last_err = exc
                    if self._dev_mode == "metal":
                        self._metal_cooldown_until = time.monotonic() + 60.0
                    self._release_locked()
                    if attempt == 0:
                        continue

            # Final resilient CPU OIDN fallback if Metal stayed unhealthy under memory pressure.
            if compute.device == "cpu" or tried_cpu:
                if last_err is not None:
                    raise last_err
                raise RuntimeError("OIDN CPU execution failed")
            if cancel is not None:
                cancel.raise_if_cancelled("denoise")
            cpu_dev = None
            try:
                cpu_dev = pyoidn.Device(pyoidn.OIDN_DEVICE_TYPE_CPU)
                if compute.max_threads > 0:
                    cpu_dev.set_int("numThreads", int(compute.max_threads))
                cpu_dev.commit()
                if err := cpu_dev.get_error():
                    raise RuntimeError(f"OIDN CPU fallback init error: {err}")
                out = self._run_oidn_pass(work, step, cpu_dev, pyoidn.OIDN_DEVICE_TYPE_CPU, cancel)
                if need_crop:
                    out = out[:h, :w]
                if not np.isfinite(out).all():
                    out = np.nan_to_num(out, nan=0.0, posinf=64.0, neginf=0.0)
                return np.maximum(out, np.float32(0.0)).astype(np.float32)
            except CancelledError:
                raise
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

    def _warn_once(self, reason: str, message: str, *args: Any) -> None:
        with self._lock:
            if reason not in self._warned_reasons:
                self._warned_reasons.add(reason)
                should_log = True
            else:
                should_log = False
        if should_log:
            log.warning(message, *args)

    def run_oidn_only(
        self,
        linear: np.ndarray,
        *,
        is_proxy: bool,
        compute: ComputeProfile,
        cancel: CancelToken | None = None,
    ) -> np.ndarray | None:
        if pyoidn is None:
            self._warn_once(
                "pyoidn_missing",
                "pyoidn unavailable; falling back to bilateral denoiser.",
            )
            return None
        if cancel is not None:
            cancel.raise_if_cancelled("denoise")

        arr = np.ascontiguousarray(
            np.clip(np.nan_to_num(linear, nan=0.0, posinf=64.0, neginf=0.0), 0.0, 64.0),
            dtype=np.float32,
        )
        try:
            return self._run_oidn_subgrid(arr, is_proxy=is_proxy, compute=compute, cancel=cancel)
        except CancelledError:
            raise
        except Exception as exc:
            log.warning("OIDN failed (falling back to bilateral denoiser): %s", exc)
            return None

    def apply_wavelets(
        self,
        raw_lin: np.ndarray,
        oidn_lin: np.ndarray,
        *,
        chroma_nr: float,
        luma_nr: float,
        noise_sigma: float,
        is_proxy: bool,
        compute: ComputeProfile | None = None,
        wgpu_backend: Any | None = None,
        chroma_sigmas: tuple[float, float] | None = None,
        cancel: CancelToken | None = None,
    ) -> np.ndarray:
        chroma_s = max(0.0, min(1.0, float(chroma_nr) / 100.0))
        luma_s = max(0.0, min(1.0, float(luma_nr) / 100.0))
        if chroma_s <= 1e-3 and luma_s <= 1e-3:
            return raw_lin
        if (
            chroma_s > 1e-3
            and compute is not None
            and compute.device != "cpu"
            and compute.render_backend != "cpu"
            and min(raw_lin.shape[0], raw_lin.shape[1]) >= 32
        ):
            try:
                from bromidelab.adapters.gpu_wavelets import try_apply_wavelets_gpu

                gpu_out = try_apply_wavelets_gpu(
                    raw_lin,
                    oidn_lin,
                    chroma_s=chroma_s,
                    luma_s=luma_s,
                    is_proxy=is_proxy,
                    noise_sigma=noise_sigma,
                    chroma_sigmas=chroma_sigmas,
                    wgpu_backend=wgpu_backend,
                    cancel=cancel,
                )
                if gpu_out is not None:
                    return gpu_out
            except CancelledError:
                raise
            except Exception as exc:
                log.warning("GPU chroma wavelets failed (falling back to CPU): %s", exc)
        return _apply_opponent_chroma_wavelets(
            raw_lin,
            oidn_lin,
            chroma_s=chroma_s,
            luma_s=luma_s,
            is_proxy=is_proxy,
            noise_sigma=noise_sigma,
            chroma_sigmas=chroma_sigmas,
            cancel=cancel,
        )

    def denoise(
        self,
        linear: np.ndarray,
        *,
        chroma_nr: float,
        luma_nr: float,
        noise_sigma: float,
        is_proxy: bool,
        compute: ComputeProfile,
        cancel: CancelToken | None = None,
        wgpu_backend: Any | None = None,
        chroma_sigmas: tuple[float, float] | None = None,
    ) -> np.ndarray:
        chroma_s = max(0.0, min(1.0, float(chroma_nr) / 100.0))
        luma_s = max(0.0, min(1.0, float(luma_nr) / 100.0))
        if chroma_s <= 1e-3 and luma_s <= 1e-3:
            return linear
        if cancel is not None:
            cancel.raise_if_cancelled("denoise")

        oidn_lin = self.run_oidn_only(linear, is_proxy=is_proxy, compute=compute, cancel=cancel)
        if oidn_lin is None:
            return self._fallback.denoise(
                linear,
                chroma_nr=chroma_nr,
                luma_nr=luma_nr,
                noise_sigma=noise_sigma,
                is_proxy=is_proxy,
                compute=compute,
                cancel=cancel,
                chroma_sigmas=chroma_sigmas,
            )

        return self.apply_wavelets(
            linear,
            oidn_lin,
            chroma_nr=chroma_nr,
            luma_nr=luma_nr,
            noise_sigma=noise_sigma,
            is_proxy=is_proxy,
            compute=compute,
            wgpu_backend=wgpu_backend,
            chroma_sigmas=chroma_sigmas,
            cancel=cancel,
        )


def make_denoiser(name: str = "oidn_subgrid") -> DenoiserPort:
    """Factory creating a configured DenoiserPort implementation."""
    key = name.strip().lower()
    if key == "oidn_subgrid":
        return OidnSubgridDenoiser()
    if key in ("wavelet", "wavelet_chroma"):
        return WaveletChromaDenoiser()
    if key in ("noop", "none"):
        return NoopDenoiser()
    raise ValueError(f"Unknown denoiser implementation: {name!r}")
