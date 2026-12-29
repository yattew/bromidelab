// Standalone photochemical spectral emulsion compute shaders.
// Portable storage-buffer-only WGSL (no float32-filterable or texture3d required).
//
// Packed `tables` layout (N_WL = 61, HD_SIZE = 512, total = 5964 f32):
//   [0 .. 183)       neg_sens_d65_norm  (3 x 61: R/C, G/M, B/Y layers)
//   [183 .. 244)     neg_dmin           (61)
//   [244 .. 427)     neg_dyes           (3 x 61: C, M, Y)
//   [427 .. 610)     paper_sens_lamp_cc (3 x 61: R/C, G/M, B/Y layers)
//   [610 .. 671)     paper_base         (61: linear spectral reflectance)
//   [671 .. 854)     paper_dyes         (3 x 61: C, M, Y)
//   [854 .. 1037)    view_E             (3 x 61: X, Y, Z weights normalized to paper base Y=1)
//   [1037 .. 1220)   statusM_resp       (3 x 61: R, G, B normalized to sum=1)
//   [1220 .. 1223)   logH_mid           (3)
//   [1223 .. 1226)   dmin_char          (3)
//   [1226 .. 1229)   D_mid_rel          (3)
//   [1229 .. 1238)   K_sm_to_cmy        (3x3 row-major)
//   [1238 .. 1241)   logE_p_mid         (3)
//   [1241 .. 1244)   dmin_paper         (3)
//   [1244 .. 1253)   K_sa_to_pdye       (3x3 row-major)
//   [1253 .. 1256)   D_scan_mid         (3)
//   [1256 .. 1265)   M_scan_to_logE     (3x3 row-major)
//   [1265 .. 1274)   M_xyz_to_srgb      (3x3 row-major)
//   [1274 .. 1335)   t_wl               (61: (wl - 550) / 150)
//   [1335 .. 2871)   neg_hd_lut         (3 x 512)
//   [2871 .. 4407)   paper_hd_lut       (3 x 512)
//   [4407 .. 4410)   scan_d_lo          (3)
//   [4410 .. 4413)   scan_d_inv         (3)
//   [4413 .. 4416)   scan_e_blk         (3)
//   [4416 .. 4425)   M_scan_color       (3x3 row-major)
//   [4425 .. 4428)   print_blk_lin      (3)
//   [4428 .. 5964)   scan_inv_hd_lut    (3 x 512)

const N_WL: u32 = 61u;
const HD_SIZE: u32 = 512u;
const LOG2_10: f32 = 3.321928095;
const LOG10_2: f32 = 0.3010299957;

const OFF_NEG_SENS: u32 = 0u;
const OFF_NEG_DMIN: u32 = 183u;
const OFF_NEG_DYES: u32 = 244u;
const OFF_PAPER_SENS: u32 = 427u;
const OFF_PAPER_BASE: u32 = 610u;
const OFF_PAPER_DYES: u32 = 671u;
const OFF_VIEW_E: u32 = 854u;
const OFF_STATUSM: u32 = 1037u;
const OFF_LOGH_MID: u32 = 1220u;
const OFF_DMIN_CHAR: u32 = 1223u;
const OFF_D_MID_REL: u32 = 1226u;
const OFF_K_SM_TO_CMY: u32 = 1229u;
const OFF_LOGE_P_MID: u32 = 1238u;
const OFF_DMIN_PAPER: u32 = 1241u;
const OFF_K_SA_TO_PDYE: u32 = 1244u;
const OFF_D_SCAN_MID: u32 = 1253u;
const OFF_M_SCAN_TO_LOGE: u32 = 1256u;
const OFF_M_XYZ_TO_SRGB: u32 = 1265u;
const OFF_T_WL: u32 = 1274u;
const OFF_NEG_HD: u32 = 1335u;
const OFF_PAPER_HD: u32 = 2871u;
const OFF_SCAN_D_LO: u32 = 4407u;
const OFF_SCAN_D_INV: u32 = 4410u;
const OFF_SCAN_E_BLK: u32 = 4413u;
const OFF_M_SCAN_COLOR: u32 = 4416u;
const OFF_PRINT_BLK_LIN: u32 = 4425u;
const OFF_SCAN_INV_HD: u32 = 4428u;

const SCAN_BASE_GAMMA: f32 = 1.18;
const SCAN_SHOULDER_START: f32 = 0.55;

const DISPATCH_X_STRIDE: u32 = 65535u * 256u;

struct EmulsionUniforms {
    // (ev_offset_log10, wb_shift_r_log, wb_shift_b_log, dir_strength)
    u0: vec4<f32>,
    // (dir_green_to_red, paper_blend, paper_gamma, neg_gamma_scale)
    u1: vec4<f32>,
    // (dmin_shadow_floor_lin, neg_hd_min, neg_hd_inv_step, paper_hd_min)
    u2: vec4<f32>,
    // (paper_hd_inv_step, scale_ref, tone_contrast, black_lift)
    u3: vec4<f32>,
    // (num_pixels, jh_res, hd_size, flags: bit0=film_base bit1=return_linear bits2..3=process_mode)
    u4: vec4<u32>,
    // (warmth_b, bw_r, bw_g, bw_b)
    u5: vec4<f32>,
    // (tint_r, tint_g, tint_b, 0.0)
    u6: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: EmulsionUniforms;
@group(0) @binding(1) var<storage, read> tables: array<f32>;
@group(0) @binding(2) var<storage, read> jh_coeffs: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> in_rgb: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_rgb: array<f32>;

fn safe_pow10(x: f32) -> f32 {
    return exp2(clamp(x, -30.0, 20.0) * LOG2_10);
}

fn safe_log10(x: f32) -> f32 {
    return log2(max(x, 1e-30)) * LOG10_2;
}

fn load_vec3(off: u32) -> vec3<f32> {
    return vec3<f32>(tables[off], tables[off + 1u], tables[off + 2u]);
}

fn mul_mat3_rowmajor(off: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        tables[off] * v.x + tables[off + 1u] * v.y + tables[off + 2u] * v.z,
        tables[off + 3u] * v.x + tables[off + 4u] * v.y + tables[off + 5u] * v.z,
        tables[off + 6u] * v.x + tables[off + 7u] * v.y + tables[off + 8u] * v.z,
    );
}

fn sample_hd(base_off: u32, ch: u32, x: f32, x_min: f32, inv_step: f32) -> f32 {
    let fmax = f32(HD_SIZE - 1u);
    let pos = clamp((x - x_min) * inv_step, 0.0, fmax);
    let idx0 = min(u32(floor(pos)), HD_SIZE - 2u);
    let t = pos - f32(idx0);
    let row = base_off + ch * HD_SIZE;
    return mix(tables[row + idx0], tables[row + idx0 + 1u], t);
}

fn sanitize_rgb_clamped(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    let exp_bits = bits & 0x7f800000u;
    if (exp_bits == 0x7f800000u) {
        let mant = bits & 0x007fffffu;
        if (mant != 0u) {
            return 0.0; // NaN -> 0
        }
        return select(32.0, 0.0, (bits & 0x80000000u) != 0u); // +Inf -> 32, -Inf -> 0
    }
    return clamp(v, 0.0, 32.0);
}

fn jh_lookup(rgb_in: vec3<f32>) -> vec4<f32> {
    // Returns (c0, c1, c2, scale) such that L(t) = scale * sigmoid(c0*t^2 + c1*t + c2).
    let rgb = vec3<f32>(
        sanitize_rgb_clamped(rgb_in.x),
        sanitize_rgb_clamped(rgb_in.y),
        sanitize_rgb_clamped(rgb_in.z),
    );
    let m = max(rgb.x, max(rgb.y, rgb.z));
    if (m <= 1e-8) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let inv_m = 1.0 / m;
    let rn = rgb * inv_m;
    var face: u32 = 2u;
    var u: f32 = rn.x;
    var v: f32 = rn.y;
    if (rn.x >= rn.y && rn.x >= rn.z) {
        face = 0u;
        u = rn.y;
        v = rn.z;
    } else if (rn.y >= rn.x && rn.y >= rn.z) {
        face = 1u;
        u = rn.x;
        v = rn.z;
    }
    let res = params.u4.y;
    let fmax = f32(res - 1u);
    let fx = clamp(u * fmax, 0.0, fmax);
    let fy = clamp(v * fmax, 0.0, fmax);
    let ix = min(u32(floor(fx)), res - 2u);
    let iy = min(u32(floor(fy)), res - 2u);
    let tx = fx - f32(ix);
    let ty = fy - f32(iy);
    let f_off = face * res * res;
    let c00 = jh_coeffs[f_off + ix * res + iy].xyz;
    let c10 = jh_coeffs[f_off + (ix + 1u) * res + iy].xyz;
    let c01 = jh_coeffs[f_off + ix * res + (iy + 1u)].xyz;
    let c11 = jh_coeffs[f_off + (ix + 1u) * res + (iy + 1u)].xyz;
    let c0 = mix(c00, c10, tx);
    let c1 = mix(c01, c11, tx);
    let coeffs = mix(c0, c1, ty);
    let scale = m / params.u3.y;
    return vec4<f32>(coeffs, scale);
}

fn gamut_rolloff(lin_in: vec3<f32>) -> vec3<f32> {
    let Y = dot(lin_in, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (Y <= 0.0) {
        return vec3<f32>(0.0);
    }
    let mn = min(lin_in.x, min(lin_in.y, lin_in.z));
    if (mn >= 0.0) {
        return lin_in;
    }
    let alpha = Y / max(Y - mn, 1e-12);
    return max(vec3<f32>(Y) + alpha * (lin_in - vec3<f32>(Y)), vec3<f32>(0.0));
}

fn srgb_encode_scalar(v: f32) -> f32 {
    if (v <= 0.0) {
        return 0.0;
    }
    if (v <= 0.0031308) {
        return 12.92 * v;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn apply_optional_tone(lin_in: vec3<f32>, tone_contrast: f32, black_lift: f32, warmth_b: f32) -> vec3<f32> {
    var x = max(lin_in, vec3<f32>(0.0));
    if (tone_contrast != 0.0) {
        let g = max(1.0 + tone_contrast, 0.05);
        x = vec3<f32>(
            0.18 * pow(max(x.x / 0.18, 0.0), g),
            0.18 * pow(max(x.y / 0.18, 0.0), g),
            0.18 * pow(max(x.z / 0.18, 0.0), g),
        );
    }
    if (black_lift != 0.0) {
        let bl = clamp(black_lift, 0.0, 0.5);
        x = vec3<f32>(bl) + (1.0 - bl) * x;
    }
    if (warmth_b != 0.0) {
        x = max(x * vec3<f32>(1.0 + warmth_b, 1.0, 1.0 - warmth_b), vec3<f32>(0.0));
    }
    return x;
}

@compute @workgroup_size(256)
fn emulsion_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * DISPATCH_X_STRIDE;
    let n_pix = params.u4.x;
    if (idx >= n_pix) {
        return;
    }

    let flags = params.u4.w;
    let film_base = (flags & 1u) != 0u;
    let return_linear = (flags & 2u) != 0u;
    let process_mode = (flags >> 2u) & 3u;

    let ev_log10 = params.u0.x;
    let wb_r = params.u0.y;
    let wb_b = params.u0.z;
    let dir_strength = params.u0.w;
    let dir_g2r = params.u1.x;
    let paper_blend = params.u1.y;
    let paper_gamma = params.u1.z;
    let neg_gamma = params.u1.w;
    let floor_lin = params.u2.x;
    let neg_hd_min = params.u2.y;
    let neg_hd_inv_step = params.u2.z;
    let paper_hd_min = params.u2.w;
    let paper_hd_inv_step = params.u3.x;
    let tone_contrast = params.u3.z;
    let black_lift = params.u3.w;
    let warmth_b = params.u5.x;

    let in_off = idx * 3u;
    let raw_rgb = vec3<f32>(in_rgb[in_off], in_rgb[in_off + 1u], in_rgb[in_off + 2u]);
    let clean_rgb = vec3<f32>(
        sanitize_rgb_clamped(raw_rgb.x),
        sanitize_rgb_clamped(raw_rgb.y),
        sanitize_rgb_clamped(raw_rgb.z),
    );

    var lin_out = vec3<f32>(0.0);

    if (process_mode == 2u) {
        // B&W panchromatic mode: luminance -> parametric silver H&D LUT -> optional tint.
        let mono_w = vec3<f32>(params.u5.y, params.u5.z, params.u5.w);
        let tint = params.u6.xyz;
        let y_in = max(dot(max(clean_rgb, vec3<f32>(0.0)), mono_w), 0.0);
        let logH_mid = load_vec3(OFF_LOGH_MID);
        let logH_raw = logH_mid.x + safe_log10(max(y_in / 0.18, 1e-7)) + ev_log10;
        let logH_eval = logH_mid.x + (logH_raw - logH_mid.x) * neg_gamma;
        var y_out = sample_hd(OFF_NEG_HD, 0u, logH_eval, neg_hd_min, neg_hd_inv_step);
        if (paper_gamma != 1.0) {
            y_out = 0.18 * pow(max(y_out / 0.18, 0.0), paper_gamma);
        }
        lin_out = max(vec3<f32>(y_out) * tint, vec3<f32>(0.0));
        lin_out = apply_optional_tone(lin_out, tone_contrast, black_lift, warmth_b);
    } else if (process_mode == 1u) {
        // E-6 reversal positive transparency mode (no orange mask, no paper inversion).
        let jh = jh_lookup(clean_rgb);
        var E_rev = vec3<f32>(0.0);
        if (jh.w > 0.0) {
            for (var i = 0u; i < N_WL; i = i + 1u) {
                let t = tables[OFF_T_WL + i];
                let x = (jh.x * t + jh.y) * t + jh.z;
                let s = 0.5 + 0.5 * x * inverseSqrt(1.0 + x * x);
                let L = jh.w * s;
                E_rev.x = E_rev.x + tables[OFF_NEG_SENS + i] * L;
                E_rev.y = E_rev.y + tables[OFF_NEG_SENS + N_WL + i] * L;
                E_rev.z = E_rev.z + tables[OFF_NEG_SENS + 2u * N_WL + i] * L;
            }
        }
        let logH_mid = load_vec3(OFF_LOGH_MID);
        let E_rel = E_rev / 0.18;
        let logH_raw = logH_mid + vec3<f32>(
            safe_log10(max(E_rel.x, 1e-7)),
            safe_log10(max(E_rel.y, 1e-7)),
            safe_log10(max(E_rel.z, 1e-7)),
        ) + vec3<f32>(ev_log10 + wb_r, ev_log10, ev_log10 + wb_b);
        let logH_eval = logH_mid + (logH_raw - logH_mid) * neg_gamma;

        let D_pos = vec3<f32>(
            sample_hd(OFF_NEG_HD, 0u, logH_eval.x, neg_hd_min, neg_hd_inv_step),
            sample_hd(OFF_NEG_HD, 1u, logH_eval.y, neg_hd_min, neg_hd_inv_step),
            sample_hd(OFF_NEG_HD, 2u, logH_eval.z, neg_hd_min, neg_hd_inv_step),
        );
        let dmin_char = load_vec3(OFF_DMIN_CHAR);
        let dD_pos = max(D_pos - dmin_char, vec3<f32>(0.0));
        let cmy = max(mul_mat3_rowmajor(OFF_K_SM_TO_CMY, dD_pos), vec3<f32>(0.0));

        var xyz = vec3<f32>(0.0);
        for (var i = 0u; i < N_WL; i = i + 1u) {
            let tau = tables[OFF_NEG_DMIN + i]
                + cmy.x * tables[OFF_NEG_DYES + i]
                + cmy.y * tables[OFF_NEG_DYES + N_WL + i]
                + cmy.z * tables[OFF_NEG_DYES + 2u * N_WL + i];
            let T_slide = safe_pow10(-tau);
            xyz.x = xyz.x + tables[OFF_VIEW_E + i] * T_slide;
            xyz.y = xyz.y + tables[OFF_VIEW_E + N_WL + i] * T_slide;
            xyz.z = xyz.z + tables[OFF_VIEW_E + 2u * N_WL + i] * T_slide;
        }
        let roll_r = gamut_rolloff(mul_mat3_rowmajor(OFF_M_XYZ_TO_SRGB, xyz));
        let blk_r = load_vec3(OFF_PRINT_BLK_LIN);
        lin_out = max((roll_r - blk_r) / (vec3<f32>(1.0) - blk_r), vec3<f32>(0.0));
        if (paper_gamma != 1.0) {
            lin_out = vec3<f32>(
                0.18 * pow(max(lin_out.x / 0.18, 0.0), paper_gamma),
                0.18 * pow(max(lin_out.y / 0.18, 0.0), paper_gamma),
                0.18 * pow(max(lin_out.z / 0.18, 0.0), paper_gamma),
            );
        }
        lin_out = apply_optional_tone(lin_out, tone_contrast, black_lift, warmth_b);
    } else {
        // Stage 1 + 2: Spectral upsampling fused directly with negative camera exposure integral.
        let jh = jh_lookup(clean_rgb);
        var E_neg = vec3<f32>(0.0);
        if (jh.w > 0.0) {
            for (var i = 0u; i < N_WL; i = i + 1u) {
                let t = tables[OFF_T_WL + i];
                let x = (jh.x * t + jh.y) * t + jh.z;
                let s = 0.5 + 0.5 * x * inverseSqrt(1.0 + x * x);
                let L = jh.w * s;
                E_neg.x = E_neg.x + tables[OFF_NEG_SENS + i] * L;
                E_neg.y = E_neg.y + tables[OFF_NEG_SENS + N_WL + i] * L;
                E_neg.z = E_neg.z + tables[OFF_NEG_SENS + 2u * N_WL + i] * L;
            }
        }

        let logH_mid = load_vec3(OFF_LOGH_MID);
        let E_rel = E_neg / 0.18;
        let logH_raw = logH_mid + vec3<f32>(
            safe_log10(max(E_rel.x, 1e-7)),
            safe_log10(max(E_rel.y, 1e-7)),
            safe_log10(max(E_rel.z, 1e-7)),
        ) + vec3<f32>(ev_log10 + wb_r, ev_log10, ev_log10 + wb_b);

        let logH_eval = logH_mid + (logH_raw - logH_mid) * neg_gamma;

        let D_neg = vec3<f32>(
            sample_hd(OFF_NEG_HD, 0u, logH_eval.x, neg_hd_min, neg_hd_inv_step),
            sample_hd(OFF_NEG_HD, 1u, logH_eval.y, neg_hd_min, neg_hd_inv_step),
            sample_hd(OFF_NEG_HD, 2u, logH_eval.z, neg_hd_min, neg_hd_inv_step),
        );

        // Stage 3: DIR coupler interlayer inhibition relative to midscale neutral.
        let dmin_char = load_vec3(OFF_DMIN_CHAR);
        let D_mid_rel = load_vec3(OFF_D_MID_REL);
        let D_rel = max(D_neg - dmin_char, vec3<f32>(0.0));
        let dD = D_rel - D_mid_rel;
        let inhib = vec3<f32>(
            (0.35 + dir_g2r) * dD.y + 0.10 * dD.z,
            0.35 * dD.x + 0.35 * dD.z,
            0.10 * dD.x + 0.35 * dD.y,
        );
        let D_dir = max(D_rel - dir_strength * inhib, vec3<f32>(0.0));

        // Stage 4: Status M delta -> negative dye stack (C, M, Y).
        let cmy = max(mul_mat3_rowmajor(OFF_K_SM_TO_CMY, D_dir), vec3<f32>(0.0));

        // Integrate negative transmittance against enlarger paper SSF and scanner Status M.
        var E_p = vec3<f32>(0.0);
        var T_scan = vec3<f32>(0.0);
        let need_print = paper_blend > 0.0;
        let need_scan = paper_blend < 1.0;
        for (var i = 0u; i < N_WL; i = i + 1u) {
            let tau = tables[OFF_NEG_DMIN + i]
                + cmy.x * tables[OFF_NEG_DYES + i]
                + cmy.y * tables[OFF_NEG_DYES + N_WL + i]
                + cmy.z * tables[OFF_NEG_DYES + 2u * N_WL + i];
            let T_neg = safe_pow10(-tau);
            if (need_print) {
                E_p.x = E_p.x + tables[OFF_PAPER_SENS + i] * T_neg;
                E_p.y = E_p.y + tables[OFF_PAPER_SENS + N_WL + i] * T_neg;
                E_p.z = E_p.z + tables[OFF_PAPER_SENS + 2u * N_WL + i] * T_neg;
            }
            if (need_scan) {
                T_scan.x = T_scan.x + tables[OFF_STATUSM + i] * T_neg;
                T_scan.y = T_scan.y + tables[OFF_STATUSM + N_WL + i] * T_neg;
                T_scan.z = T_scan.z + tables[OFF_STATUSM + 2u * N_WL + i] * T_neg;
            }
        }

        // Stage 5a: Optical RA-4 print / print-film path.
        var lin_print = vec3<f32>(0.0);
        if (need_print) {
            let logE_p_mid = load_vec3(OFF_LOGE_P_MID);
            let logE_p_raw = vec3<f32>(
                safe_log10(max(E_p.x, 1e-12)),
                safe_log10(max(E_p.y, 1e-12)),
                safe_log10(max(E_p.z, 1e-12)),
            );
            let logE_p_eval = logE_p_mid + (logE_p_raw - logE_p_mid) * paper_gamma;
            let D_paper = vec3<f32>(
                sample_hd(OFF_PAPER_HD, 0u, logE_p_eval.x, paper_hd_min, paper_hd_inv_step),
                sample_hd(OFF_PAPER_HD, 1u, logE_p_eval.y, paper_hd_min, paper_hd_inv_step),
                sample_hd(OFF_PAPER_HD, 2u, logE_p_eval.z, paper_hd_min, paper_hd_inv_step),
            );
            let dmin_paper = load_vec3(OFF_DMIN_PAPER);
            let dD_paper = max(D_paper - dmin_paper, vec3<f32>(0.0));
            let pdye = max(mul_mat3_rowmajor(OFF_K_SA_TO_PDYE, dD_paper), vec3<f32>(0.0));

            var xyz = vec3<f32>(0.0);
            for (var i = 0u; i < N_WL; i = i + 1u) {
                let ptau = pdye.x * tables[OFF_PAPER_DYES + i]
                    + pdye.y * tables[OFF_PAPER_DYES + N_WL + i]
                    + pdye.z * tables[OFF_PAPER_DYES + 2u * N_WL + i];
                let R_print = tables[OFF_PAPER_BASE + i] * safe_pow10(-ptau);
                xyz.x = xyz.x + tables[OFF_VIEW_E + i] * R_print;
                xyz.y = xyz.y + tables[OFF_VIEW_E + N_WL + i] * R_print;
                xyz.z = xyz.z + tables[OFF_VIEW_E + 2u * N_WL + i] * R_print;
            }
            let roll_p = gamut_rolloff(mul_mat3_rowmajor(OFF_M_XYZ_TO_SRGB, xyz));
            let blk_p = load_vec3(OFF_PRINT_BLK_LIN);
            lin_print = max((roll_p - blk_p) / (vec3<f32>(1.0) - blk_p), vec3<f32>(0.0));
        }

        // Stage 5b: Calibrated scanner inversion path.
        var lin_scan = vec3<f32>(0.0);
        if (need_scan) {
            let D_scan = -vec3<f32>(
                safe_log10(max(T_scan.x, 1e-12)),
                safe_log10(max(T_scan.y, 1e-12)),
                safe_log10(max(T_scan.z, 1e-12)),
            );
            let d_lo = load_vec3(OFF_SCAN_D_LO);
            let d_inv = load_vec3(OFF_SCAN_D_INV);
            let logE_est = vec3<f32>(
                sample_hd(OFF_SCAN_INV_HD, 0u, D_scan.x, d_lo.x, d_inv.x),
                sample_hd(OFF_SCAN_INV_HD, 1u, D_scan.y, d_lo.y, d_inv.y),
                sample_hd(OFF_SCAN_INV_HD, 2u, D_scan.z, d_lo.z, d_inv.z),
            );
            let E_raw = vec3<f32>(
                safe_pow10(logE_est.x),
                safe_pow10(logE_est.y),
                safe_pow10(logE_est.z),
            );
            let e_blk = load_vec3(OFF_SCAN_E_BLK);
            let E_norm = max((E_raw - e_blk) / (vec3<f32>(0.18) - e_blk) * 0.18, vec3<f32>(0.0));
            let roll = gamut_rolloff(mul_mat3_rowmajor(OFF_M_SCAN_COLOR, E_norm));
            let g_scan = SCAN_BASE_GAMMA * paper_gamma;
            let lin_shaped = vec3<f32>(
                0.18 * pow(max(roll.x / 0.18, 0.0), g_scan),
                0.18 * pow(max(roll.y / 0.18, 0.0), g_scan),
                0.18 * pow(max(roll.z / 0.18, 0.0), g_scan),
            );
            if (film_base) {
                lin_scan = lin_shaped;
            } else {
                let sh_span = 1.0 - SCAN_SHOULDER_START;
                let d_hi = max(lin_shaped - vec3<f32>(SCAN_SHOULDER_START), vec3<f32>(0.0));
                let sh = vec3<f32>(SCAN_SHOULDER_START) + sh_span * (d_hi / (d_hi + vec3<f32>(sh_span)));
                lin_scan = vec3<f32>(
                    select(lin_shaped.x, sh.x, lin_shaped.x > SCAN_SHOULDER_START),
                    select(lin_shaped.y, sh.y, lin_shaped.y > SCAN_SHOULDER_START),
                    select(lin_shaped.z, sh.z, lin_shaped.z > SCAN_SHOULDER_START),
                );
            }
        }

        // Stage 6: Blend.
        lin_out = mix(lin_scan, lin_print, paper_blend);
        if (tone_contrast != 0.0 || black_lift != 0.0 || warmth_b != 0.0) {
            lin_out = apply_optional_tone(lin_out, tone_contrast, black_lift, warmth_b);
        }
    }

    // Shadow floor, output encoding.
    if (!film_base) {
        lin_out = clamp(vec3<f32>(floor_lin) + (1.0 - floor_lin) * lin_out, vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        lin_out = max(lin_out, vec3<f32>(0.0));
    }

    var final_rgb = lin_out;
    if (!return_linear) {
        final_rgb = vec3<f32>(
            srgb_encode_scalar(lin_out.x),
            srgb_encode_scalar(lin_out.y),
            srgb_encode_scalar(lin_out.z),
        );
        if (!film_base) {
            final_rgb = clamp(final_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }

    out_rgb[in_off] = final_rgb.x;
    out_rgb[in_off + 1u] = final_rgb.y;
    out_rgb[in_off + 2u] = final_rgb.z;
}

// ============================================================================
// Portable 3D LUT lookup with sqrt shaper u = sqrt(x / (x + shaper_half)).
// Layout matches BromideLab BGR-major (size, size, size, 4) vec4 storage.
// ============================================================================

struct LutUniforms {
    // (shaper_half, max_lin, 0.0, 0.0)
    f0: vec4<f32>,
    // (num_pixels, lut_size, 0, 0)
    u0: vec4<u32>,
};

@group(0) @binding(0) var<uniform> lut_params: LutUniforms;
@group(0) @binding(1) var<storage, read> lut3d: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> lut_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> lut_out: array<f32>;

fn lut_fetch(b: u32, g: u32, r: u32, s: u32) -> vec3<f32> {
    return lut3d[(b * s + g) * s + r].xyz;
}

@compute @workgroup_size(256)
fn apply_lut3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * DISPATCH_X_STRIDE;
    let n_pix = lut_params.u0.x;
    if (idx >= n_pix) {
        return;
    }

    let shaper_half = lut_params.f0.x;
    let max_lin = lut_params.f0.y;
    let s = lut_params.u0.y;
    let fmax = f32(s - 1u);

    let off = idx * 3u;
    let raw = vec3<f32>(lut_in[off], lut_in[off + 1u], lut_in[off + 2u]);
    let clean = select(vec3<f32>(0.0), raw, raw == raw);
    let x = clamp(clean, vec3<f32>(0.0), vec3<f32>(max_lin));
    let u = sqrt(x / (x + vec3<f32>(shaper_half)));
    let pos = clamp(u * fmax, vec3<f32>(0.0), vec3<f32>(fmax));

    let r0 = min(u32(floor(pos.x)), s - 2u);
    let g0 = min(u32(floor(pos.y)), s - 2u);
    let b0 = min(u32(floor(pos.z)), s - 2u);
    let tr = pos.x - f32(r0);
    let tg = pos.y - f32(g0);
    let tb = pos.z - f32(b0);

    let c000 = lut_fetch(b0, g0, r0, s);
    let c001 = lut_fetch(b0, g0, r0 + 1u, s);
    let c010 = lut_fetch(b0, g0 + 1u, r0, s);
    let c011 = lut_fetch(b0, g0 + 1u, r0 + 1u, s);
    let c100 = lut_fetch(b0 + 1u, g0, r0, s);
    let c101 = lut_fetch(b0 + 1u, g0, r0 + 1u, s);
    let c110 = lut_fetch(b0 + 1u, g0 + 1u, r0, s);
    let c111 = lut_fetch(b0 + 1u, g0 + 1u, r0 + 1u, s);

    let c00 = mix(c000, c001, tr);
    let c01 = mix(c010, c011, tr);
    let c10 = mix(c100, c101, tr);
    let c11 = mix(c110, c111, tr);
    let c0 = mix(c00, c01, tg);
    let c1 = mix(c10, c11, tg);
    let res = mix(c0, c1, tb);

    lut_out[off] = res.x;
    lut_out[off + 1u] = res.y;
    lut_out[off + 2u] = res.z;
}
