// Separable 2-pass f32 Gaussian blur for coarse Clarity luma grid.
// Matches scipy.ndimage.gaussian_filter(luma, sigma=..., mode="reflect").

struct ClarityBlurParams {
    w: u32,
    h: u32,
    radius: u32,
    _pad: u32,
    weights: array<vec4<f32>, 12>,
};

@group(0) @binding(0) var<uniform> params: ClarityBlurParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn reflect_idx(idx_in: i32, size: i32) -> u32 {
    if (size <= 1) {
        return 0u;
    }
    var i: i32 = idx_in;
    let period: i32 = 2 * size;
    i = i % period;
    if (i < 0) {
        i = i + period;
    }
    if (i >= size) {
        i = period - 1 - i;
    }
    return u32(i);
}

fn kernel_weight(k: u32) -> f32 {
    return params.weights[k >> 2u][k & 3u];
}

@compute @workgroup_size(16, 16, 1)
fn sep_blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.w || y >= params.h) {
        return;
    }
    let w_i = i32(params.w);
    let x_i = i32(x);
    let row = y * params.w;
    var acc = src[row + x] * kernel_weight(0u);
    let r = params.radius;
    for (var k: u32 = 1u; k <= r; k = k + 1u) {
        let wk = kernel_weight(k);
        let xl = reflect_idx(x_i - i32(k), w_i);
        let xr = reflect_idx(x_i + i32(k), w_i);
        acc = acc + wk * (src[row + xl] + src[row + xr]);
    }
    dst[row + x] = acc;
}

@compute @workgroup_size(16, 16, 1)
fn sep_blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.w || y >= params.h) {
        return;
    }
    let h_i = i32(params.h);
    let y_i = i32(y);
    let stride = params.w;
    var acc = src[y * stride + x] * kernel_weight(0u);
    let r = params.radius;
    for (var k: u32 = 1u; k <= r; k = k + 1u) {
        let wk = kernel_weight(k);
        let yu = reflect_idx(y_i - i32(k), h_i);
        let yd = reflect_idx(y_i + i32(k), h_i);
        acc = acc + wk * (src[yu * stride + x] + src[yd * stride + x]);
    }
    dst[y * stride + x] = acc;
}
