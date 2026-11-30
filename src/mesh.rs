use bytemuck::{Pod, Zeroable};
use glam::Vec3;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub norm: [f32; 3],
}

impl Vertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

fn push_quad(verts: &mut Vec<Vertex>, idxs: &mut Vec<u32>, a: Vec3, b: Vec3, c: Vec3, d: Vec3) {
    let n = (b - a).cross(c - a).normalize_or_zero();
    let base = verts.len() as u32;
    for p in [a, b, c, d] {
        verts.push(Vertex {
            pos: p.to_array(),
            norm: n.to_array(),
        });
    }
    idxs.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn push_tri(verts: &mut Vec<Vertex>, idxs: &mut Vec<u32>, a: Vec3, b: Vec3, c: Vec3) {
    let n = (b - a).cross(c - a).normalize_or_zero();
    let base = verts.len() as u32;
    for p in [a, b, c] {
        verts.push(Vertex {
            pos: p.to_array(),
            norm: n.to_array(),
        });
    }
    idxs.extend_from_slice(&[base, base + 1, base + 2]);
}

/// High-craft chamfered/beveled unit box (-0.5..0.5).
pub fn make_beveled_box(bevel: f32) -> MeshData {
    let mut v = Vec::new();
    let mut i = Vec::new();
    let h = 0.5_f32;
    let b = bevel.clamp(0.01, 0.14);
    let m = h - b;

    push_quad(&mut v, &mut i, Vec3::new(-m, -m, h), Vec3::new(m, -m, h), Vec3::new(m, m, h), Vec3::new(-m, m, h));
    push_quad(&mut v, &mut i, Vec3::new(m, -m, -h), Vec3::new(-m, -m, -h), Vec3::new(-m, m, -h), Vec3::new(m, m, -h));
    push_quad(&mut v, &mut i, Vec3::new(h, -m, m), Vec3::new(h, -m, -m), Vec3::new(h, m, -m), Vec3::new(h, m, m));
    push_quad(&mut v, &mut i, Vec3::new(-h, -m, -m), Vec3::new(-h, -m, m), Vec3::new(-h, m, m), Vec3::new(-h, m, -m));
    push_quad(&mut v, &mut i, Vec3::new(-m, h, m), Vec3::new(m, h, m), Vec3::new(m, h, -m), Vec3::new(-m, h, -m));
    push_quad(&mut v, &mut i, Vec3::new(-m, -h, -m), Vec3::new(m, -h, -m), Vec3::new(m, -h, m), Vec3::new(-m, -h, m));

    push_quad(&mut v, &mut i, Vec3::new(-m, m, h), Vec3::new(m, m, h), Vec3::new(m, h, m), Vec3::new(-m, h, m));
    push_quad(&mut v, &mut i, Vec3::new(m, m, -h), Vec3::new(-m, m, -h), Vec3::new(-m, h, -m), Vec3::new(m, h, -m));
    push_quad(&mut v, &mut i, Vec3::new(h, m, m), Vec3::new(h, m, -m), Vec3::new(m, h, -m), Vec3::new(m, h, m));
    push_quad(&mut v, &mut i, Vec3::new(-h, m, -m), Vec3::new(-h, m, m), Vec3::new(-m, h, m), Vec3::new(-m, h, -m));

    push_quad(&mut v, &mut i, Vec3::new(-m, -h, m), Vec3::new(m, -h, m), Vec3::new(m, -m, h), Vec3::new(-m, -m, h));
    push_quad(&mut v, &mut i, Vec3::new(m, -h, -m), Vec3::new(-m, -h, -m), Vec3::new(-m, -m, -h), Vec3::new(m, -m, -h));
    push_quad(&mut v, &mut i, Vec3::new(m, -h, m), Vec3::new(m, -h, -m), Vec3::new(h, -m, -m), Vec3::new(h, -m, m));
    push_quad(&mut v, &mut i, Vec3::new(-m, -h, -m), Vec3::new(-m, -h, m), Vec3::new(-h, -m, m), Vec3::new(-h, -m, -m));

    push_quad(&mut v, &mut i, Vec3::new(m, -m, h), Vec3::new(h, -m, m), Vec3::new(h, m, m), Vec3::new(m, m, h));
    push_quad(&mut v, &mut i, Vec3::new(h, -m, -m), Vec3::new(m, -m, -h), Vec3::new(m, m, -h), Vec3::new(h, m, -m));
    push_quad(&mut v, &mut i, Vec3::new(-m, -m, -h), Vec3::new(-h, -m, -m), Vec3::new(-h, m, -m), Vec3::new(-m, m, -h));
    push_quad(&mut v, &mut i, Vec3::new(-h, -m, m), Vec3::new(-m, -m, h), Vec3::new(-m, m, h), Vec3::new(-h, m, m));

    push_tri(&mut v, &mut i, Vec3::new(m, m, h), Vec3::new(h, m, m), Vec3::new(m, h, m));
    push_tri(&mut v, &mut i, Vec3::new(h, m, -m), Vec3::new(m, m, -h), Vec3::new(m, h, -m));
    push_tri(&mut v, &mut i, Vec3::new(-m, m, -h), Vec3::new(-h, m, -m), Vec3::new(-m, h, -m));
    push_tri(&mut v, &mut i, Vec3::new(-h, m, m), Vec3::new(-m, m, h), Vec3::new(-m, h, m));

    push_tri(&mut v, &mut i, Vec3::new(h, -m, m), Vec3::new(m, -m, h), Vec3::new(m, -h, m));
    push_tri(&mut v, &mut i, Vec3::new(m, -m, -h), Vec3::new(h, -m, -m), Vec3::new(m, -h, -m));
    push_tri(&mut v, &mut i, Vec3::new(-h, -m, -m), Vec3::new(-m, -m, -h), Vec3::new(-m, -h, -m));
    push_tri(&mut v, &mut i, Vec3::new(-m, -m, h), Vec3::new(-h, -m, m), Vec3::new(-m, -h, m));

    MeshData { vertices: v, indices: i }
}

/// Single-sided unit quad in the XY plane, normal +Z. One clean rectangle so MSAA
/// can antialias a picture edge instead of a faceted bevel.
pub fn make_unit_quad() -> MeshData {
    let mut v = Vec::new();
    let mut i = Vec::new();
    push_quad(
        &mut v,
        &mut i,
        Vec3::new(-0.5, -0.5, 0.0),
        Vec3::new(0.5, -0.5, 0.0),
        Vec3::new(0.5, 0.5, 0.0),
        Vec3::new(-0.5, 0.5, 0.0),
    );
    MeshData { vertices: v, indices: i }
}

/// Smooth beveled cylinder (diameter 1.0, height 1.0 along Y).
pub fn make_cylinder(segs: u32) -> MeshData {
    let rings = [
        (-0.5, 0.465),
        (-0.465, 0.5),
        (0.465, 0.5),
        (0.5, 0.465),
    ];
    make_lathe(&rings, segs, true, true)
}

/// Smooth unit sphere (diameter 1.0) for the Pixar lamp's warm frosted glass bulb & rounded brass caps.
pub fn make_sphere(stacks: u32, slices: u32) -> MeshData {
    let mut v = Vec::new();
    let mut idx = Vec::new();
    let r = 0.5_f32;
    for i in 0..=stacks {
        let phi = (i as f32 / stacks as f32) * std::f32::consts::PI;
        let y = phi.cos();
        let sin_p = phi.sin();
        for j in 0..=slices {
            let theta = (j as f32 / slices as f32) * std::f32::consts::TAU;
            let n = Vec3::new(sin_p * theta.cos(), y, sin_p * theta.sin()).normalize();
            v.push(Vertex {
                pos: (n * r).to_array(),
                norm: n.to_array(),
            });
        }
    }
    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    MeshData { vertices: v, indices: idx }
}

/// Iconic Pixar Luxo Jr. flared bell lamp shade with stepped rear heat-vent cap,
/// rolled bottom lip, and hollow reflective interior cavity!
pub fn make_luxo_shade(segs: u32) -> MeshData {
    // Lathe profile (y, radius) from inner ceiling -> inner cone -> rolled lip -> outer flared bell -> stepped vent cap
    let rings = [
        (0.18, 0.14),  // inner reflector neck
        (-0.44, 0.455), // inner cone opening
        (-0.495, 0.478), // rolled lip bottom inner
        (-0.50, 0.498), // rolled lip bottom outer
        (-0.46, 0.502), // rolled lip rim outer
        (-0.22, 0.415), // lower flared bell
        (0.06, 0.275),  // mid taper
        (0.22, 0.185),  // upper cone shoulder
        (0.24, 0.175),  // heat-vent step
        (0.42, 0.165),  // cylindrical rear vent cap
        (0.48, 0.135),  // rounded dome crown
        (0.50, 0.08),   // top neck boss
    ];
    make_lathe(&rings, segs, true, false)
}

/// True 3D helical coil spring along Y (-0.5..0.5) for the Pixar Luxo Jr. articulated tension arms!
pub fn make_spring_coil(turns: u32, tube_segs: u32) -> MeshData {
    let mut v = Vec::new();
    let mut idx = Vec::new();
    let path_segs = turns * 14;
    let coil_r = 0.34_f32;
    let wire_r = 0.095_f32;

    for i in 0..=path_segs {
        let t = i as f32 / path_segs as f32;
        let a = t * turns as f32 * std::f32::consts::TAU;
        let y = -0.5 + t;
        let center = Vec3::new(a.cos() * coil_r, y, a.sin() * coil_r);
        let radial = Vec3::new(a.cos(), 0.0, a.sin()).normalize();
        let tangent = Vec3::new(-a.sin() * coil_r * std::f32::consts::TAU * turns as f32, 1.0, a.cos() * coil_r * std::f32::consts::TAU * turns as f32).normalize();
        let binorm = tangent.cross(radial).normalize();
        let norm_r = binorm.cross(tangent).normalize();

        for j in 0..=tube_segs {
            let b = (j as f32 / tube_segs as f32) * std::f32::consts::TAU;
            let n = (norm_r * b.cos() + binorm * b.sin()).normalize();
            let p = center + n * wire_r;
            v.push(Vertex {
                pos: p.to_array(),
                norm: n.to_array(),
            });
        }
    }

    let stride = tube_segs + 1;
    for i in 0..path_segs {
        for j in 0..tube_segs {
            let a = i * stride + j;
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    MeshData { vertices: v, indices: idx }
}

/// Sculpted open-top tapered wire-mesh metal desktop wastebasket (IKEA/MUJI perforated steel cup style).
/// Double-sided hollow wall so shader diamond cutouts let you see straight through to the inner back mesh!
pub fn make_mesh_bin(segs: u32) -> MeshData {
    // Profile (y, radius): outer wall bottom -> top rolled rim -> inner wall down to solid bottom floor
    let rings = [
        (-0.50, 0.36),  // outer bottom corner
        (-0.46, 0.385), // lower body
        (0.45, 0.485),  // tapered wider top body
        (0.495, 0.50),  // rolled top rim outer
        (0.50, 0.478),  // rolled top rim crest
        (0.475, 0.460), // rolled top rim inner
        (-0.44, 0.365), // inner tapered wall back down to floor
        (-0.46, 0.01),  // inner solid bottom plate
    ];
    make_lathe(&rings, segs, false, true)
}

/// Sculpted glazed ceramic coffee mug with rounded bottom, hollow inner rim, and curved C-handle.
pub fn make_ceramic_mug(segs: u32) -> MeshData {
    let rings = [
        (-0.50, 0.38),
        (-0.44, 0.45),
        (-0.30, 0.47),
        (0.42, 0.48),
        (0.49, 0.46),
        (0.50, 0.42),
        (0.47, 0.39),
        (0.24, 0.39),
    ];
    let mut mesh = make_lathe(&rings, segs, false, true);

    let arc_segs = 14u32;
    let tube_segs = 10u32;
    let tube_r = 0.055_f32;
    let cx = 0.44_f32;
    let cy = 0.02_f32;
    let rx = 0.24_f32;
    let ry = 0.28_f32;

    let base_v = mesh.vertices.len() as u32;
    for i in 0..=arc_segs {
        let t = i as f32 / arc_segs as f32;
        let a = -std::f32::consts::FRAC_PI_2 * 0.92 + t * std::f32::consts::PI * 0.92;
        let center = Vec3::new(cx + a.cos() * rx, cy + a.sin() * ry, 0.0);
        let tangent = Vec3::new(-a.sin() * rx, a.cos() * ry, 0.0).normalize();
        let radial = Vec3::new(tangent.y, -tangent.x, 0.0).normalize();
        let binorm = Vec3::Z;

        for j in 0..=tube_segs {
            let b = (j as f32 / tube_segs as f32) * std::f32::consts::TAU;
            let n = (radial * b.cos() + binorm * b.sin()).normalize();
            let p = center + n * tube_r;
            mesh.vertices.push(Vertex {
                pos: p.to_array(),
                norm: n.to_array(),
            });
        }
    }
    let stride = tube_segs + 1;
    for i in 0..arc_segs {
        for j in 0..tube_segs {
            let a = base_v + i * stride + j;
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    mesh
}

/// Sculpted hardcover book/folder binder with a TRUE SMOOTHLY CURVED FRONT SPINE (+Z).
pub fn make_curved_binder() -> MeshData {
    let mut v = Vec::new();
    let mut idx = Vec::new();

    let hw = 0.5_f32;
    let hh = 0.5_f32;
    let back_z = -0.5_f32;
    let spine_base_z = 0.36_f32;
    let spine_bulge = 0.14_f32;
    let segs = 12u32;

    let base_spine = v.len() as u32;
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let x = -hw + t * (2.0 * hw);
        let ang = (t - 0.5) * std::f32::consts::PI;
        let z = spine_base_z + ang.cos() * spine_bulge;
        let nx = ang.sin() * 0.72;
        let nz = ang.cos().max(0.25);
        let n = Vec3::new(nx, 0.0, nz).normalize();

        v.push(Vertex { pos: [x, -hh, z], norm: n.to_array() });
        v.push(Vertex { pos: [x, hh, z], norm: n.to_array() });
    }
    for i in 0..segs {
        let a = base_spine + i * 2;
        let b = a + 2;
        let c = a + 3;
        let d = a + 1;
        idx.extend_from_slice(&[a, b, c, a, c, d]);
    }

    push_quad(&mut v, &mut idx, Vec3::new(hw, -hh, spine_base_z), Vec3::new(hw, -hh, back_z), Vec3::new(hw, hh, back_z), Vec3::new(hw, hh, spine_base_z));
    push_quad(&mut v, &mut idx, Vec3::new(-hw, -hh, back_z), Vec3::new(-hw, -hh, spine_base_z), Vec3::new(-hw, hh, spine_base_z), Vec3::new(-hw, hh, back_z));
    push_quad(&mut v, &mut idx, Vec3::new(hw, -hh, back_z), Vec3::new(-hw, -hh, back_z), Vec3::new(-hw, hh, back_z), Vec3::new(hw, hh, back_z));
    push_quad(&mut v, &mut idx, Vec3::new(-hw, hh, spine_base_z), Vec3::new(hw, hh, spine_base_z), Vec3::new(hw, hh, back_z), Vec3::new(-hw, hh, back_z));
    push_quad(&mut v, &mut idx, Vec3::new(-hw, -hh, back_z), Vec3::new(hw, -hh, back_z), Vec3::new(hw, -hh, spine_base_z), Vec3::new(-hw, -hh, spine_base_z));

    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let x0 = -hw + t0 * (2.0 * hw);
        let x1 = -hw + t1 * (2.0 * hw);
        let z0 = spine_base_z + ((t0 - 0.5) * std::f32::consts::PI).cos() * spine_bulge;
        let z1 = spine_base_z + ((t1 - 0.5) * std::f32::consts::PI).cos() * spine_bulge;
        push_tri(&mut v, &mut idx, Vec3::new(0.0, hh, spine_base_z), Vec3::new(x0, hh, z0), Vec3::new(x1, hh, z1));
        push_tri(&mut v, &mut idx, Vec3::new(0.0, -hh, spine_base_z), Vec3::new(x1, -hh, z1), Vec3::new(x0, -hh, z0));
    }

    MeshData { vertices: v, indices: idx }
}

fn make_lathe(rings: &[(f32, f32)], segs: u32, cap_top: bool, cap_bottom: bool) -> MeshData {
    let mut v = Vec::new();
    let mut idxs = Vec::new();

    for seg in 0..segs {
        let a0 = (seg as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((seg + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());

        for r_idx in 0..(rings.len() - 1) {
            let (y0, rad0) = rings[r_idx];
            let (y1, rad1) = rings[r_idx + 1];
            let p00 = Vec3::new(c0 * rad0, y0, s0 * rad0);
            let p10 = Vec3::new(c1 * rad0, y0, s1 * rad0);
            let p11 = Vec3::new(c1 * rad1, y1, s1 * rad1);
            let p01 = Vec3::new(c0 * rad1, y1, s0 * rad1);

            let dy = y1 - y0;
            let dr = rad0 - rad1;
            let len = (dy * dy + dr * dr).sqrt().max(1e-5);
            let n_y = dr / len;
            let n_r = dy / len;

            let n0 = Vec3::new(c0 * n_r, n_y, s0 * n_r).normalize();
            let n1 = Vec3::new(c1 * n_r, n_y, s1 * n_r).normalize();

            let base = v.len() as u32;
            v.push(Vertex { pos: p00.to_array(), norm: n0.to_array() });
            v.push(Vertex { pos: p10.to_array(), norm: n1.to_array() });
            v.push(Vertex { pos: p11.to_array(), norm: n1.to_array() });
            v.push(Vertex { pos: p01.to_array(), norm: n0.to_array() });
            idxs.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }

        if cap_top {
            let (yt, rt) = *rings.last().unwrap();
            let base_t = v.len() as u32;
            v.push(Vertex { pos: [0.0, yt, 0.0], norm: [0.0, 1.0, 0.0] });
            v.push(Vertex { pos: [c1 * rt, yt, s1 * rt], norm: [0.0, 1.0, 0.0] });
            v.push(Vertex { pos: [c0 * rt, yt, s0 * rt], norm: [0.0, 1.0, 0.0] });
            idxs.extend_from_slice(&[base_t, base_t + 1, base_t + 2]);
        }
        if cap_bottom {
            let (yb, rb) = rings[0];
            let base_b = v.len() as u32;
            v.push(Vertex { pos: [0.0, yb, 0.0], norm: [0.0, -1.0, 0.0] });
            v.push(Vertex { pos: [c0 * rb, yb, s0 * rb], norm: [0.0, -1.0, 0.0] });
            v.push(Vertex { pos: [c1 * rb, yb, s1 * rb], norm: [0.0, -1.0, 0.0] });
            idxs.extend_from_slice(&[base_b, base_b + 1, base_b + 2]);
        }
    }

    MeshData { vertices: v, indices: idxs }
}
