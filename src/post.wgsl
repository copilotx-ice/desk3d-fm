// DESK // OS 3D — HDR Separable Optical Bloom + ACES Filmic Tone Mapping + Subtle Studio Vignette & Film Grain

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    let p = pts[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

fn extract_bright(c: vec3<f32>) -> vec3<f32> {
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let knee = smoothstep(0.85, 1.75, lum);
    return c * knee;
}

// Pass A: Downsample HDR scene -> extract bright LEDs/Lamp -> Horizontal 9-tap Gaussian Blur
@fragment
fn fs_bloom_h(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(tex_a));
    let dx = 2.4 / max(dims.x, 1.0);
    let w = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);

    var acc = extract_bright(textureSample(tex_a, samp, in.uv).rgb) * w[0];
    for (var i = 1; i < 5; i++) {
        let off = vec2<f32>(dx * f32(i), 0.0);
        acc += extract_bright(textureSample(tex_a, samp, in.uv + off).rgb) * w[i];
        acc += extract_bright(textureSample(tex_a, samp, in.uv - off).rgb) * w[i];
    }
    return vec4<f32>(acc, 1.0);
}

// Pass B: Vertical 9-tap Gaussian Blur on half-res Bloom buffer
@fragment
fn fs_bloom_v(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(tex_a));
    let dy = 2.4 / max(dims.y, 1.0);
    let w = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);

    var acc = textureSample(tex_a, samp, in.uv).rgb * w[0];
    for (var i = 1; i < 5; i++) {
        let off = vec2<f32>(0.0, dy * f32(i));
        acc += textureSample(tex_a, samp, in.uv + off).rgb * w[i];
        acc += textureSample(tex_a, samp, in.uv - off).rgb * w[i];
    }
    return vec4<f32>(acc, 1.0);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Pass C: Final Composite (Linear HDR Scene + Soft Optical Bloom + Studio Lens Vignette + ACES)
@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(tex_a, samp, in.uv).rgb;
    let bloom = textureSample(tex_b, samp, in.uv).rgb;

    var col = hdr + bloom * 0.42;

    // Gentle optical camera lens vignette (subtle architectural studio framing)
    let d = in.uv - vec2<f32>(0.5, 0.5);
    let vig = 1.0 - dot(d, d) * 0.42;
    col *= clamp(vig, 0.65, 1.0);

    // Filmic ACES Tone Mapping
    col = aces_tonemap(col);

    // Ultra-subtle film micro-grain (prevents dark wood/wall 8-bit banding!)
    let grain = fract(sin(dot(in.pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5;
    col = clamp(col + vec3<f32>(grain * 0.008), vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(col, 1.0);
}
