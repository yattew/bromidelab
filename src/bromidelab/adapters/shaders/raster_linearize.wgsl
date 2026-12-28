// IEC 61966-2-1 sRGB uint8 -> linear Rec.2020 float32 compute shader.
// Input is tightly packed uint8 RGB bytes inside array<u32> (little-endian).
// Output is tightly packed float32 RGB Rec.2020 (stride 3) clamped to [0, +inf).

struct RasterParams {
    width: u32,
    height: u32,
    src_byte_offset: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: RasterParams;
@group(0) @binding(1) var<storage, read> src_bytes: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<f32>;

fn read_u8(byte_idx: u32) -> u32 {
    let word = src_bytes[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

@compute @workgroup_size(16, 16, 1)
fn raster_linearize_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    if (ox >= params.width || oy >= params.height) {
        return;
    }

    let pix = oy * params.width + ox;
    let base = params.src_byte_offset + pix * 3u;
    let r_s = f32(read_u8(base)) / 255.0;
    let g_s = f32(read_u8(base + 1u)) / 255.0;
    let b_s = f32(read_u8(base + 2u)) / 255.0;

    let r_l = srgb_to_linear_ch(r_s);
    let g_l = srgb_to_linear_ch(g_s);
    let b_l = srgb_to_linear_ch(b_s);

    // Exact BT.709/sRGB -> BT.2020 linear matrix (D65, matches decoder.py _SRGB_TO_BT2020).
    let out_r = max(0.0, 0.6274039 * r_l + 0.32928303 * g_l + 0.04331307 * b_l);
    let out_g = max(0.0, 0.06909729 * r_l + 0.9195404 * g_l + 0.01136232 * b_l);
    let out_b = max(0.0, 0.01639144 * r_l + 0.08801331 * g_l + 0.89559525 * b_l);

    let oidx = pix * 3u;
    dst_buf[oidx] = out_r;
    dst_buf[oidx + 1u] = out_g;
    dst_buf[oidx + 2u] = out_b;
}
