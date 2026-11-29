use bytemuck::{Pod, Zeroable};
use chrono::{Local, Timelike};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;

use crate::camera::StudioCamera;
use crate::fs_engine::{DeskItem, FileKind, BINDER_D, BINDER_H, BINDER_W, SHELF_Y, SHELF_Z};
use crate::mesh::{
    make_beveled_box, make_ceramic_mug, make_clock_case, make_curved_binder, make_cylinder,
    make_luxo_shade, make_sphere, make_spring_coil, MeshData, Vertex,
};

pub const MSAA_SAMPLES: u32 = 4;
const SHADOW_MAP_SIZE: u32 = 2048;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub const TRASH_POS: Vec3 = Vec3::new(4.85, 0.0, 1.85);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeskMaterial {
    Walnut,
    Obsidian,
    Oak,
}

impl DeskMaterial {
    /// Returns (wood1, wood2, cutting_mat_base, cutting_mat_ink, bg_clear, back_wall)
    pub fn colors(self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        match self {
            Self::Walnut => (
                [0.25, 0.135, 0.075],
                [0.13, 0.068, 0.036],
                [0.038, 0.155, 0.105], // Classic OLFA/Tamiya deep emerald cutting mat
                [0.72, 0.88, 0.78],    // Crisp pale mint-ivory drafting grid ink
                [0.018, 0.017, 0.016],
                [0.088, 0.082, 0.076],
            ),
            Self::Obsidian => (
                [0.055, 0.068, 0.095],
                [0.026, 0.034, 0.050],
                [0.055, 0.066, 0.082], // Matte charcoal graphite cutting mat
                [0.64, 0.76, 0.86],    // Cool drafting silver-cyan grid ink
                [0.008, 0.011, 0.020],
                [0.038, 0.046, 0.066],
            ),
            Self::Oak => (
                [0.52, 0.38, 0.23],
                [0.37, 0.25, 0.14],
                [0.042, 0.168, 0.115], // Classic architect green cutting mat on light oak
                [0.78, 0.92, 0.84],
                [0.095, 0.098, 0.105],
                [0.26, 0.255, 0.245],
            ),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SceneUniforms {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    lamp_pos: [f32; 4],
    bg_color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct InstanceRaw {
    pub m0: [f32; 4],
    pub m1: [f32; 4],
    pub m2: [f32; 4],
    pub m3: [f32; 4],
    pub color: [f32; 4],    // rgb + metallic
    pub color2: [f32; 4],   // rgb2 + roughness
    pub emissive: [f32; 4], // rgb + clearcoat
    pub extra: [f32; 4],    // x = mat_type, y = seed
}

impl InstanceRaw {
    fn layout() -> wgpu::VertexBufferLayout<'static> {
        use std::mem::size_of;
        wgpu::VertexBufferLayout {
            array_stride: size_of::<InstanceRaw>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 2, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 16, shader_location: 3, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 32, shader_location: 4, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 48, shader_location: 5, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 64, shader_location: 6, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 80, shader_location: 7, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 96, shader_location: 8, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 112, shader_location: 9, format: wgpu::VertexFormat::Float32x4 },
            ],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn from_quat(
        pos: Vec3,
        q: Quat,
        scale: Vec3,
        color: [f32; 3],
        color2: [f32; 3],
        emissive: [f32; 3],
        metallic: f32,
        roughness: f32,
        clearcoat: f32,
        mat_type: i32,
        seed: f32,
    ) -> Self {
        let mat = Mat4::from_scale_rotation_translation(scale, q, pos).to_cols_array_2d();
        Self {
            m0: mat[0],
            m1: mat[1],
            m2: mat[2],
            m3: mat[3],
            color: [color[0], color[1], color[2], metallic],
            color2: [color2[0], color2[1], color2[2], roughness],
            emissive: [emissive[0], emissive[1], emissive[2], clearcoat],
            extra: [mat_type as f32, seed, 0.0, 0.0],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        pos: Vec3,
        rot: Vec3,
        scale: Vec3,
        color: [f32; 3],
        color2: [f32; 3],
        emissive: [f32; 3],
        metallic: f32,
        roughness: f32,
        clearcoat: f32,
        mat_type: i32,
        seed: f32,
    ) -> Self {
        let q = Quat::from_euler(glam::EulerRot::YXZ, rot.y, rot.x, rot.z);
        Self::from_quat(pos, q, scale, color, color2, emissive, metallic, roughness, clearcoat, mat_type, seed)
    }

    /// Connect two 3D points `a` and `b` exactly with an aligned Y-axis rod/spring mesh!
    #[allow(clippy::too_many_arguments)]
    fn between(
        a: Vec3,
        b: Vec3,
        diameter: f32,
        color: [f32; 3],
        metallic: f32,
        roughness: f32,
        clearcoat: f32,
        mat_type: i32,
    ) -> Self {
        let delta = b - a;
        let len = delta.length().max(0.001);
        let dir = delta / len;
        let q = Quat::from_rotation_arc(Vec3::Y, dir);
        Self::from_quat(
            (a + b) * 0.5,
            q,
            Vec3::new(diameter, len, diameter),
            color,
            color,
            [0.0; 3],
            metallic,
            roughness,
            clearcoat,
            mat_type,
            0.0,
        )
    }
}

struct InstancedMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    inst_buf: wgpu::Buffer,
    instances: Vec<InstanceRaw>,
    cap: usize,
}

impl InstancedMesh {
    fn new(device: &wgpu::Device, data: &MeshData, cap: usize) -> Self {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-vb"),
            contents: bytemuck::cast_slice(&data.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-ib"),
            contents: bytemuck::cast_slice(&data.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh-inst-buf"),
            size: (cap * std::mem::size_of::<InstanceRaw>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            vb,
            ib,
            index_count: data.indices.len() as u32,
            inst_buf,
            instances: Vec::with_capacity(cap),
            cap,
        }
    }

    fn clear(&mut self) {
        self.instances.clear();
    }

    fn push(&mut self, inst: InstanceRaw) {
        if self.instances.len() < self.cap {
            self.instances.push(inst);
        }
    }

    fn upload(&self, queue: &wgpu::Queue) {
        if !self.instances.is_empty() {
            queue.write_buffer(&self.inst_buf, 0, bytemuck::cast_slice(&self.instances));
        }
    }

    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.instances.is_empty() {
            return;
        }
        pass.set_vertex_buffer(0, self.vb.slice(..));
        pass.set_vertex_buffer(1, self.inst_buf.slice(..));
        pass.set_index_buffer(self.ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..self.instances.len() as u32);
    }
}

pub struct RenderStateInfo<'a> {
    pub material: DeskMaterial,
    pub lamp_on: f32,
    pub time: f32,
    pub items: &'a [DeskItem],
    pub hovered_id: Option<&'a str>,
    pub selected_id: Option<&'a str>,
    pub drag_over_folder_id: Option<&'a str>,
    pub drag_over_trash: bool,
    pub search_query: &'a str,
}

struct PostTargets {
    hdr_msaa_view: wgpu::TextureView,
    hdr_resolve_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    bloom_a_view: wgpu::TextureView,
    bloom_b_view: wgpu::TextureView,
    bg_bloom_h: wgpu::BindGroup,
    bg_bloom_v: wgpu::BindGroup,
    bg_composite: wgpu::BindGroup,
}

pub struct DeskRenderer {
    shadow_pipeline: wgpu::RenderPipeline,
    main_pipeline: wgpu::RenderPipeline,
    bloom_h_pipeline: wgpu::RenderPipeline,
    bloom_v_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,

    uniform_buf: wgpu::Buffer,
    shadow_bind_group: wgpu::BindGroup,
    bind_group: wgpu::BindGroup,
    shadow_view: wgpu::TextureView,

    post_bgl: wgpu::BindGroupLayout,
    post_sampler: wgpu::Sampler,
    targets: PostTargets,

    boxes: InstancedMesh,
    cyls: InstancedMesh,
    spheres: InstancedMesh,
    springs: InstancedMesh,
    clock_cases: InstancedMesh,
    binders: InstancedMesh,
    mugs: InstancedMesh,
    luxo_shades: InstancedMesh,
}

impl DeskRenderer {
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("desk-pbr-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("desk-post-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("post.wgsl").into()),
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene-uniforms"),
            size: std::mem::size_of::<SceneUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow-map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-bg"),
            layout: &shadow_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let main_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene-bg"),
            layout: &main_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
            ],
        });

        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-pl"),
            bind_group_layouts: &[&shadow_bgl],
            push_constant_ranges: &[],
        });
        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main-pl"),
            bind_group_layouts: &[&main_bgl],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow-pipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Vertex::layout(), InstanceRaw::layout()],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pbr-hdr-pipeline"),
            layout: Some(&main_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Vertex::layout(), InstanceRaw::layout()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let post_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post-pl"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });
        let post_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let make_post = |label: &str, entry: &str, format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&post_pl),
                vertex: wgpu::VertexState {
                    module: &post_shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &post_shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };

        let bloom_h_pipeline = make_post("bloom-h", "fs_bloom_h", HDR_FORMAT);
        let bloom_v_pipeline = make_post("bloom-v", "fs_bloom_v", HDR_FORMAT);
        let composite_pipeline = make_post("composite", "fs_composite", surface_format);

        let targets = create_post_targets(device, &post_bgl, &post_sampler, width, height);

        let boxes = InstancedMesh::new(device, &make_beveled_box(0.045), 1024);
        let cyls = InstancedMesh::new(device, &make_cylinder(40), 256);
        let spheres = InstancedMesh::new(device, &make_sphere(16, 24), 32);
        let springs = InstancedMesh::new(device, &make_spring_coil(11, 10), 16);
        let clock_cases = InstancedMesh::new(device, &make_clock_case(44), 4);
        let binders = InstancedMesh::new(device, &make_curved_binder(), 64);
        let mugs = InstancedMesh::new(device, &make_ceramic_mug(36), 8);
        let luxo_shades = InstancedMesh::new(device, &make_luxo_shade(44), 4);

        Self {
            shadow_pipeline,
            main_pipeline,
            bloom_h_pipeline,
            bloom_v_pipeline,
            composite_pipeline,
            uniform_buf,
            shadow_bind_group,
            bind_group,
            shadow_view,
            post_bgl,
            post_sampler,
            targets,
            boxes,
            cyls,
            spheres,
            springs,
            clock_cases,
            binders,
            mugs,
            luxo_shades,
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.targets = create_post_targets(device, &self.post_bgl, &self.post_sampler, width, height);
    }

    /// Build the iconic Pixar Luxo Jr. articulated dual-arm spring desk lamp!
    fn build_pixar_luxo_lamp(&mut self, lamp_on: f32) -> Vec3 {
        let base = Vec3::new(-5.18, 0.0, -1.42);
        // Classic Pixar Luxo Jr. warm satin ivory-silver lacquer + polished steel rods & springs + charcoal joints
        let enamel = [0.80, 0.78, 0.74];
        let chrome = [0.76, 0.78, 0.82];
        let dark_joint = [0.11, 0.12, 0.15];
        let brass = [0.82, 0.64, 0.28];

        // 1) Weighted stepped circular domed base + crimson power switch
        self.cyls.push(InstanceRaw::new(
            base + Vec3::new(0.0, 0.045, 0.0), Vec3::ZERO, Vec3::new(1.06, 0.09, 1.06),
            enamel, enamel, [0.0; 3], 0.25, 0.22, 0.75, 0, 0.0,
        ));
        self.cyls.push(InstanceRaw::new(
            base + Vec3::new(0.0, 0.115, 0.0), Vec3::ZERO, Vec3::new(0.82, 0.075, 0.82),
            enamel, enamel, [0.0; 3], 0.25, 0.22, 0.75, 0, 0.0,
        ));
        // Little crimson power rocker button sitting on front-right rim of base
        self.boxes.push(InstanceRaw::new(
            base + Vec3::new(0.28, 0.135, 0.24), Vec3::new(0.0, 0.6, 0.0), Vec3::new(0.11, 0.06, 0.08),
            [0.82, 0.14, 0.14], [0.82, 0.14, 0.14], [0.18 * lamp_on, 0.02, 0.02], 0.1, 0.3, 0.5, 0, 0.0,
        ));
        // Base swivel turret stem
        self.cyls.push(InstanceRaw::new(
            base + Vec3::new(0.0, 0.22, 0.0), Vec3::ZERO, Vec3::new(0.24, 0.16, 0.24),
            chrome, chrome, [0.0; 3], 0.94, 0.16, 0.4, 5, 0.0,
        ));

        // 2) Exact 3D Kinematic Joint Coordinates (angled gracefully toward center cutting mat!)
        let p_base = base + Vec3::new(0.0, 0.30, 0.0);
        let p_elbow = base + Vec3::new(-0.34, 1.48, -0.18);
        let p_wrist = base + Vec3::new(0.76, 2.38, 0.48);

        // Direction perpendicular in XZ to offset parallel double rods cleanly
        let side = Vec3::new(-0.42, 0.0, 0.91).normalize();
        let fwd_off = Vec3::new(0.09, 0.0, 0.04);

        // Lower joint bracket & bolt
        self.boxes.push(InstanceRaw::new(
            p_base, Vec3::new(0.0, 0.42, 0.0), Vec3::new(0.22, 0.14, 0.22),
            dark_joint, dark_joint, [0.0; 3], 0.82, 0.28, 0.2, 5, 0.0,
        ));

        // 3) Lower Parallel Dual-Bar Arm (4 slender precision tubes: 2 front + 2 back!) + 2 Helical Coil Springs!
        for s in [-0.075_f32, 0.075] {
            let off_s = side * s;
            self.cyls.push(InstanceRaw::between(
                p_base + off_s - fwd_off * 0.5, p_elbow + off_s - fwd_off * 0.5,
                0.036, enamel, 0.35, 0.24, 0.6, 0,
            ));
            self.cyls.push(InstanceRaw::between(
                p_base + off_s + fwd_off * 0.8, p_elbow + off_s + fwd_off * 0.8,
                0.032, chrome, 0.94, 0.16, 0.35, 5,
            ));
            // REAL 3D HELICAL TENSION SPRING flanking both sides of the lower arm!
            let sp_a = p_base + off_s * 1.45 + Vec3::new(0.08, 0.05, 0.02);
            let sp_b = p_base.lerp(p_elbow, 0.78) + off_s * 1.45 - Vec3::new(0.04, 0.0, 0.02);
            self.springs.push(InstanceRaw::between(
                sp_a, sp_b, 0.105, chrome, 0.96, 0.16, 0.4, 5,
            ));
        }

        // 4) Iconic Circular Elbow Knuckle Joint + Brushed Brass Wingnut Caps
        self.cyls.push(InstanceRaw::between(
            p_elbow - side * 0.14, p_elbow + side * 0.14,
            0.20, dark_joint, 0.84, 0.26, 0.25, 5,
        ));
        self.cyls.push(InstanceRaw::between(
            p_elbow - side * 0.17, p_elbow + side * 0.17,
            0.10, brass, 0.95, 0.18, 0.45, 5,
        ));

        // 5) Upper Parallel Articulated Arm + Upper Helical Tension Spring!
        for s in [-0.058_f32, 0.058] {
            let off_s = side * s;
            self.cyls.push(InstanceRaw::between(
                p_elbow + off_s + Vec3::new(0.0, 0.04, 0.0),
                p_wrist + off_s + Vec3::new(0.0, 0.04, 0.0),
                0.034, enamel, 0.35, 0.24, 0.6, 0,
            ));
            self.cyls.push(InstanceRaw::between(
                p_elbow + off_s - Vec3::new(0.0, 0.06, 0.0),
                p_wrist + off_s - Vec3::new(0.0, 0.06, 0.0),
                0.028, chrome, 0.94, 0.16, 0.35, 5,
            ));
        }
        // Upper tension spring running cleanly along top of upper arm!
        self.springs.push(InstanceRaw::between(
            p_elbow + Vec3::new(0.06, 0.12, 0.04),
            p_elbow.lerp(p_wrist, 0.72) + Vec3::new(0.0, 0.11, 0.0),
            0.095, chrome, 0.96, 0.16, 0.4, 5,
        ));

        // 6) Wrist Swivel Joint + Iconic Pixar Luxo Jr. Flared Bell Shade!
        self.spheres.push(InstanceRaw::new(
            p_wrist, Vec3::ZERO, Vec3::splat(0.16),
            dark_joint, dark_joint, [0.0; 3], 0.85, 0.24, 0.3, 5, 0.0,
        ));
        // Aim lamp shade toward the center of the cutting mat (0.0, 0.0, 0.25)
        let aim_target = Vec3::new(-0.35, 0.0, 0.25);
        let aim_dir = (aim_target - p_wrist).normalize();
        // Luxo shade opens toward -Y in local space, so align -Y with aim_dir (i.e. +Y with -aim_dir)!
        let shade_q = Quat::from_rotation_arc(Vec3::Y, -aim_dir);
        let shade_center = p_wrist + aim_dir * 0.40;

        self.luxo_shades.push(InstanceRaw::from_quat(
            shade_center,
            shade_q,
            Vec3::new(0.96, 0.92, 0.96),
            enamel,
            enamel,
            [0.0; 3],
            0.28,
            0.20,
            0.82,
            0,
            0.0,
        ));
        // Rear dark heat-vent neck ring on top of Luxo shade
        self.cyls.push(InstanceRaw::from_quat(
            p_wrist + aim_dir * 0.04,
            shade_q,
            Vec3::new(0.24, 0.14, 0.24),
            dark_joint,
            dark_joint,
            [0.0; 3],
            0.82,
            0.28,
            0.25,
            5,
            0.0,
        ));

        // 7) Glowing Warm Frosted Tungsten Spherical Bulb nestled inside the Luxo bell shade!
        let bulb_pos = p_wrist + aim_dir * 0.56;
        let lg = lamp_on * 3.8 + 0.35;
        self.spheres.push(InstanceRaw::new(
            bulb_pos,
            Vec3::ZERO,
            Vec3::splat(0.30),
            [1.0, 0.94, 0.82],
            [1.0, 0.94, 0.82],
            [lg, lg * 0.82, lg * 0.52],
            0.04,
            0.18,
            0.6,
            0,
            0.0,
        ));

        bulb_pos
    }

    /// Build a realistic sculpted Braun / Leica-inspired Round Mechanical Analog Desk Clock
    /// with 12 physical metallic hour indices and LIVE moving 3D Hour / Minute / Red Second hands!
    fn build_analog_desk_clock(&mut self) {
        let center = Vec3::new(5.05, 0.56, -1.48);
        // Slightly turned toward viewer & tilted back ergonomically (-12 deg)
        let clock_q = Quat::from_euler(glam::EulerRot::YXZ, -0.26, -0.18, 0.0);
        // Clock case mesh axis is +Y; rotate +90 deg around X so front bezel faces local +Z!
        let case_q = clock_q * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);

        let housing_col = [0.13, 0.14, 0.17];
        let brass = [0.80, 0.64, 0.30];
        let dial_ivory = [0.91, 0.89, 0.83];
        let hand_dark = [0.09, 0.10, 0.12];
        let sec_red = [0.88, 0.15, 0.12];

        // 1) Twin machined brass feet supporting the round clock cleanly on the wooden desk
        for fx in [-0.28_f32, 0.28] {
            let foot_pos = center + clock_q * Vec3::new(fx, -0.49, -0.02);
            self.cyls.push(InstanceRaw::new(
                Vec3::new(foot_pos.x, 0.055, foot_pos.z),
                Vec3::ZERO,
                Vec3::new(0.11, 0.11, 0.11),
                brass,
                brass,
                [0.0; 3],
                0.95,
                0.18,
                0.4,
                5,
                0.0,
            ));
        }

        // 2) Sculpted Recessed Round Machined Aluminum Case (diameter 1.04, depth 0.34)
        self.clock_cases.push(InstanceRaw::from_quat(
            center,
            case_q,
            Vec3::new(1.04, 0.34, 1.04),
            housing_col,
            housing_col,
            [0.0; 3],
            0.88,
            0.22,
            0.38,
            5,
            0.0,
        ));

        // 3) Matte Warm-Ivory Recessed Dial Plate
        let dial_z = 0.095_f32;
        self.cyls.push(InstanceRaw::from_quat(
            center + clock_q * Vec3::new(0.0, 0.0, dial_z - 0.012),
            case_q,
            Vec3::new(0.89, 0.024, 0.89),
            dial_ivory,
            dial_ivory,
            [0.02, 0.02, 0.018],
            0.04,
            0.68,
            0.12,
            0,
            0.0,
        ));

        // 4) 12 Real 3D Physical Raised Metallic Hour Tick Marks around the Dial!
        for h in 0..12 {
            let ang = (h as f32 / 12.0) * std::f32::consts::TAU;
            let major = h % 3 == 0;
            let r = 0.365_f32;
            let local_pos = Vec3::new(ang.sin() * r, ang.cos() * r, dial_z + 0.006);
            let tick_q = clock_q * Quat::from_rotation_z(-ang);
            self.boxes.push(InstanceRaw::from_quat(
                center + clock_q * local_pos,
                tick_q,
                Vec3::new(if major { 0.030 } else { 0.016 }, if major { 0.095 } else { 0.060 }, 0.014),
                if major { hand_dark } else { [0.24, 0.25, 0.28] },
                hand_dark,
                [0.0; 3],
                0.78,
                0.24,
                0.2,
                5,
                0.0,
            ));
        }

        // 5) REAL LIVE LOCAL TIME -> SMOOTH 3D PHYSICAL HOUR, MINUTE & SWEEPING RED SECOND HANDS!
        let now = Local::now();
        let sec = now.second() as f32 + (now.nanosecond() as f32 * 1e-9);
        let min = now.minute() as f32 + sec / 60.0;
        let hr = (now.hour() % 12) as f32 + min / 60.0;

        let ang_sec = (sec / 60.0) * std::f32::consts::TAU;
        let ang_min = (min / 60.0) * std::f32::consts::TAU;
        let ang_hr = (hr / 12.0) * std::f32::consts::TAU;

        // Hour hand
        let q_hr = clock_q * Quat::from_rotation_z(-ang_hr);
        self.boxes.push(InstanceRaw::from_quat(
            center + clock_q * Vec3::new(ang_hr.sin() * 0.11, ang_hr.cos() * 0.11, dial_z + 0.020),
            q_hr,
            Vec3::new(0.034, 0.25, 0.012),
            hand_dark,
            hand_dark,
            [0.0; 3],
            0.75,
            0.26,
            0.25,
            5,
            0.0,
        ));

        // Minute hand
        let q_min = clock_q * Quat::from_rotation_z(-ang_min);
        self.boxes.push(InstanceRaw::from_quat(
            center + clock_q * Vec3::new(ang_min.sin() * 0.155, ang_min.cos() * 0.155, dial_z + 0.032),
            q_min,
            Vec3::new(0.024, 0.35, 0.010),
            hand_dark,
            hand_dark,
            [0.0; 3],
            0.78,
            0.24,
            0.25,
            5,
            0.0,
        ));

        // Sweeping Crimson-Red Second hand (Dieter Rams / Braun signature accent!)
        let q_sec = clock_q * Quat::from_rotation_z(-ang_sec);
        self.boxes.push(InstanceRaw::from_quat(
            center + clock_q * Vec3::new(ang_sec.sin() * 0.145, ang_sec.cos() * 0.145, dial_z + 0.044),
            q_sec,
            Vec3::new(0.011, 0.39, 0.008),
            sec_red,
            sec_red,
            [0.18, 0.02, 0.02],
            0.35,
            0.25,
            0.4,
            0,
            0.0,
        ));

        // Brushed brass central pinion cap
        self.cyls.push(InstanceRaw::from_quat(
            center + clock_q * Vec3::new(0.0, 0.0, dial_z + 0.048),
            case_q,
            Vec3::new(0.068, 0.026, 0.068),
            brass,
            brass,
            [0.0; 3],
            0.96,
            0.16,
            0.45,
            5,
            0.0,
        ));
    }

    fn build_scene_instances(&mut self, info: &RenderStateInfo<'_>) -> Vec3 {
        self.boxes.clear();
        self.cyls.clear();
        self.spheres.clear();
        self.springs.clear();
        self.clock_cases.clear();
        self.binders.clear();
        self.mugs.clear();
        self.luxo_shades.clear();

        let (wood1, wood2, mat_col, mat_ink, _, wall_col) = info.material.colors();

        // 1. Matte Architectural Micro-Plaster Studio Back Wall
        self.boxes.push(InstanceRaw::new(
            Vec3::new(0.0, 3.2, -3.48),
            Vec3::ZERO,
            Vec3::new(28.0, 15.0, 0.35),
            wall_col,
            wall_col,
            [0.0; 3],
            0.02,
            0.92,
            0.0,
            7,
            0.0,
        ));

        // Acoustic Wood-Slat Wall Backdrop behind the 3 shelves (using mat_type=0 dark felt)
        self.boxes.push(InstanceRaw::new(
            Vec3::new(0.0, 3.1, -3.29),
            Vec3::ZERO,
            Vec3::new(10.6, 6.2, 0.05),
            [0.024, 0.026, 0.030],
            [0.024, 0.026, 0.030],
            [0.0; 3],
            0.02,
            0.95,
            0.0,
            0,
            0.0,
        ));
        for s in 0..30 {
            let sx = -5.08 + s as f32 * 0.35;
            self.boxes.push(InstanceRaw::new(
                Vec3::new(sx, 3.1, -3.22),
                Vec3::ZERO,
                Vec3::new(0.18, 6.1, 0.09),
                wood1,
                wood2,
                [0.0; 3],
                0.06,
                0.42,
                0.35,
                1,
                s as f32 * 0.31,
            ));
        }

        // 2. THREE WALL-MOUNTED FLOATING SHELVES
        let shelf_led = 1.05 + info.lamp_on * 2.1;
        for &sy in &SHELF_Y {
            self.boxes.push(InstanceRaw::new(
                Vec3::new(0.0, sy - 0.06, SHELF_Z),
                Vec3::ZERO,
                Vec3::new(9.65, 0.12, 1.14),
                wood1,
                wood2,
                [0.0; 3],
                0.08,
                0.34,
                0.60,
                1,
                sy,
            ));
            for bx in [-4.0_f32, 0.0, 4.0] {
                self.boxes.push(InstanceRaw::new(
                    Vec3::new(bx, sy - 0.24, -3.14),
                    Vec3::ZERO,
                    Vec3::new(0.10, 0.28, 0.14),
                    [0.72, 0.56, 0.26],
                    [0.72, 0.56, 0.26],
                    [0.0; 3],
                    0.94,
                    0.20,
                    0.4,
                    5,
                    0.0,
                ));
                self.boxes.push(InstanceRaw::new(
                    Vec3::new(bx, sy - 0.14, -2.76),
                    Vec3::ZERO,
                    Vec3::new(0.10, 0.07, 0.82),
                    [0.72, 0.56, 0.26],
                    [0.72, 0.56, 0.26],
                    [0.0; 3],
                    0.94,
                    0.20,
                    0.4,
                    5,
                    0.0,
                ));
            }
            for ex in [-4.58_f32, 4.58] {
                self.boxes.push(InstanceRaw::new(
                    Vec3::new(ex, sy + 0.36, SHELF_Z),
                    Vec3::ZERO,
                    Vec3::new(0.055, 0.72, 0.78),
                    [0.14, 0.16, 0.20],
                    [0.14, 0.16, 0.20],
                    [0.0; 3],
                    0.88,
                    0.24,
                    0.25,
                    5,
                    0.0,
                ));
            }
            self.boxes.push(InstanceRaw::new(
                Vec3::new(0.0, sy - 0.125, SHELF_Z + 0.38),
                Vec3::ZERO,
                Vec3::new(9.1, 0.024, 0.042),
                [1.0, 0.90, 0.72],
                [1.0, 0.90, 0.72],
                [shelf_led, shelf_led * 0.78, shelf_led * 0.48],
                0.05,
                0.2,
                0.0,
                0,
                0.0,
            ));
        }

        // 3. Thick Solid Desk Slab pushed flush against the acoustic wall
        self.boxes.push(InstanceRaw::new(
            Vec3::new(0.0, -0.18, -0.30),
            Vec3::ZERO,
            Vec3::new(12.2, 0.36, 5.95),
            wood1,
            wood2,
            [0.0; 3],
            0.08,
            0.34,
            0.62,
            1,
            0.0,
        ));
        for (lx, lz) in [(-5.4, -2.8), (5.4, -2.8), (-5.4, 2.2), (5.4, 2.2)] {
            self.boxes.push(InstanceRaw::new(
                Vec3::new(lx, -2.2, lz),
                Vec3::ZERO,
                Vec3::new(0.22, 4.0, 0.22),
                [0.07, 0.08, 0.10],
                [0.07, 0.08, 0.10],
                [0.0; 3],
                0.80,
                0.34,
                0.15,
                5,
                0.0,
            ));
        }

        // 4. PROFESSIONAL SELF-HEALING ARCHITECT CUTTING MAT (美工垫板, mat_type = 2!)
        self.boxes.push(InstanceRaw::new(
            Vec3::new(0.0, 0.017, 0.25),
            Vec3::ZERO,
            Vec3::new(8.8, 0.034, 4.25),
            mat_col,
            mat_ink,
            [0.0; 3],
            0.02,
            0.80,
            0.05,
            2,
            0.0,
        ));

        // 5. PIXAR LUXO JR. ARTICULATED SPRING DESK LAMP (Left side)
        let bulb_pos = self.build_pixar_luxo_lamp(info.lamp_on);

        // 6. Sculpted Glazed Ceramic Coffee Mug with Curved C-Handle
        let mx = -5.15;
        let mz = 1.15;
        self.mugs.push(InstanceRaw::new(
            Vec3::new(mx, 0.36, mz),
            Vec3::new(0.0, -0.42, 0.0),
            Vec3::new(0.72, 0.72, 0.72),
            [0.84, 0.80, 0.74],
            [0.84, 0.80, 0.74],
            [0.0; 3],
            0.04,
            0.18,
            0.90,
            0,
            0.0,
        ));
        self.cyls.push(InstanceRaw::new(
            Vec3::new(mx, 0.56, mz),
            Vec3::ZERO,
            Vec3::new(0.54, 0.04, 0.54),
            [0.07, 0.038, 0.018],
            [0.07, 0.038, 0.018],
            [0.0; 3],
            0.15,
            0.06,
            0.98,
            0,
            0.0,
        ));

        // 7. REAL SCULPTED ROUND MECHANICAL ANALOG DESK CLOCK (Right rear!)
        self.build_analog_desk_clock();

        // 8. Metallic Desk Trash Can
        let tx = TRASH_POS.x;
        let tz = TRASH_POS.z;
        let trash_col = if info.drag_over_trash {
            [0.65, 0.14, 0.18]
        } else {
            [0.12, 0.14, 0.18]
        };
        let trash_em = if info.drag_over_trash {
            [0.85, 0.12, 0.16]
        } else {
            [0.0; 3]
        };
        self.cyls.push(InstanceRaw::new(
            Vec3::new(tx, 0.44, tz),
            Vec3::ZERO,
            Vec3::new(0.88, 0.88, 0.88),
            trash_col,
            trash_col,
            trash_em,
            0.85,
            0.28,
            0.25,
            5,
            0.0,
        ));
        self.cyls.push(InstanceRaw::new(
            Vec3::new(tx, 0.89, tz),
            Vec3::ZERO,
            Vec3::new(0.94, 0.055, 0.94),
            [0.62, 0.66, 0.74],
            [0.62, 0.66, 0.74],
            trash_em,
            0.94,
            0.18,
            0.4,
            5,
            0.0,
        ));
        self.cyls.push(InstanceRaw::new(
            Vec3::new(tx, 0.87, tz),
            Vec3::ZERO,
            Vec3::new(0.78, 0.05, 0.78),
            [0.015, 0.02, 0.025],
            [0.015, 0.02, 0.025],
            [0.0; 3],
            0.04,
            0.95,
            0.0,
            0,
            0.0,
        ));

        // 9. ALL FOLDERS ON WALL SHELVES & FILES ON CUTTING MAT
        let query = info.search_query.trim().to_lowercase();
        for (idx, item) in info.items.iter().enumerate() {
            let seed = (idx as f32 + 1.0) * 1.37;
            let is_hover = info.hovered_id == Some(item.id.as_str());
            let is_sel = info.selected_id == Some(item.id.as_str());
            let is_drop_folder = info.drag_over_folder_id == Some(item.id.as_str());
            let matches_search = !query.is_empty() && item.name.to_lowercase().contains(&query);
            let dim = if !query.is_empty() && !matches_search { 0.28 } else { 1.0 };

            let boost = if matches_search {
                0.55
            } else if is_sel || is_drop_folder {
                0.35
            } else if is_hover {
                0.18
            } else {
                0.0
            };

            let x = item.x;
            let y = item.base_y + item.y + if matches_search && item.kind != FileKind::Dir { 0.16 } else { 0.0 };
            let z = item.z;
            let rot = Vec3::new(item.tilt_x, item.rot, item.tilt_z);

            match item.kind {
                FileKind::Dir => {
                    let h_var = 1.0 + ((seed * 3.7).sin() * 0.045);
                    let bh = BINDER_H * h_var;
                    let c = [
                        item.folder_color[0] * dim,
                        item.folder_color[1] * dim,
                        item.folder_color[2] * dim,
                    ];
                    let em = [c[0] * boost, c[1] * boost, c[2] * boost];
                    let front_z = z + BINDER_D * 0.5;

                    self.binders.push(InstanceRaw::new(
                        Vec3::new(x, y + bh * 0.5, z),
                        rot,
                        Vec3::new(BINDER_W, bh, BINDER_D),
                        c,
                        c,
                        em,
                        0.06,
                        0.54,
                        0.18,
                        6,
                        seed,
                    ));
                    let plate_col = if is_hover || is_sel || is_drop_folder || matches_search {
                        [0.98 * dim, 0.95 * dim, 0.87 * dim]
                    } else {
                        [0.91 * dim, 0.88 * dim, 0.80 * dim]
                    };
                    let plate_em = if is_drop_folder || matches_search {
                        [0.45, 0.34, 0.12]
                    } else if is_hover || is_sel {
                        [0.14, 0.12, 0.08]
                    } else {
                        [0.0; 3]
                    };
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + bh * 0.58, front_z - 0.008),
                        rot,
                        Vec3::new(BINDER_W * 0.66, bh * 0.62, 0.026),
                        plate_col,
                        plate_col,
                        plate_em,
                        0.02,
                        0.72,
                        0.06,
                        0,
                        seed,
                    ));
                    for band_y in [y + bh * 0.92, y + bh * 0.23] {
                        self.boxes.push(InstanceRaw::new(
                            Vec3::new(x, band_y, front_z - 0.005),
                            rot,
                            Vec3::new(BINDER_W * 0.72, 0.020, 0.024),
                            [0.82 * dim, 0.66 * dim, 0.30 * dim],
                            [0.82 * dim, 0.66 * dim, 0.30 * dim],
                            [0.0; 3],
                            0.95,
                            0.18,
                            0.45,
                            5,
                            seed,
                        ));
                    }
                    self.cyls.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.13, front_z - 0.004),
                        Vec3::new(std::f32::consts::FRAC_PI_2, 0.0, 0.0),
                        Vec3::new(0.13, 0.024, 0.13),
                        [0.80 * dim, 0.64 * dim, 0.28 * dim],
                        [0.80 * dim, 0.64 * dim, 0.28 * dim],
                        [0.0; 3],
                        0.95,
                        0.18,
                        0.4,
                        5,
                        seed,
                    ));
                    self.cyls.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.13, front_z + 0.002),
                        Vec3::new(std::f32::consts::FRAC_PI_2, 0.0, 0.0),
                        Vec3::new(0.08, 0.022, 0.08),
                        [0.03, 0.03, 0.04],
                        [0.03, 0.03, 0.04],
                        [0.0; 3],
                        0.1,
                        0.9,
                        0.0,
                        0,
                        seed,
                    ));
                }
                FileKind::Doc => {
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x + 0.03, y + 0.028, z + 0.02),
                        Vec3::new(rot.x, rot.y + 0.06, rot.z),
                        Vec3::new(0.96, 0.04, 1.24),
                        [0.80 * dim, 0.78 * dim, 0.73 * dim],
                        [0.80 * dim, 0.78 * dim, 0.73 * dim],
                        [0.0; 3],
                        0.02,
                        0.85,
                        0.0,
                        0,
                        seed,
                    ));
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.075, z),
                        rot,
                        Vec3::new(0.96, 0.048, 1.24),
                        [0.94 * dim, 0.92 * dim, 0.87 * dim],
                        [0.94 * dim, 0.92 * dim, 0.87 * dim],
                        [boost * 0.35, boost * 0.35, boost * 0.30],
                        0.02,
                        0.76,
                        0.05,
                        3,
                        seed,
                    ));
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x - 0.24, y + 0.106, z - 0.47),
                        rot,
                        Vec3::new(0.32, 0.024, 0.075),
                        [0.18 * dim, 0.76 * dim, 0.58 * dim],
                        [0.18 * dim, 0.76 * dim, 0.58 * dim],
                        [0.04, 0.20, 0.14],
                        0.82,
                        0.20,
                        0.4,
                        5,
                        seed,
                    ));
                }
                FileKind::Code => {
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.10, z),
                        rot,
                        Vec3::new(1.12, 0.16, 0.72),
                        [0.10 * dim, 0.13 * dim, 0.19 * dim],
                        [0.10 * dim, 0.13 * dim, 0.19 * dim],
                        [0.0, boost * 0.4, boost * 0.6],
                        0.90,
                        0.22,
                        0.38,
                        5,
                        seed,
                    ));
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x - 0.06, y + 0.19, z - 0.22),
                        rot,
                        Vec3::new(0.80, 0.026, 0.055),
                        [0.20, 0.88, 1.0],
                        [0.20, 0.88, 1.0],
                        [0.35 * dim, 1.55 * dim, 2.05 * dim],
                        0.1,
                        0.2,
                        0.0,
                        0,
                        seed,
                    ));
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x + 0.44, y + 0.10, z),
                        rot,
                        Vec3::new(0.15, 0.11, 0.45),
                        [0.90 * dim, 0.70 * dim, 0.24 * dim],
                        [0.90 * dim, 0.70 * dim, 0.24 * dim],
                        [0.0; 3],
                        0.96,
                        0.14,
                        0.35,
                        5,
                        seed,
                    ));
                }
                FileKind::Media => {
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.34, z - 0.20),
                        Vec3::new(rot.x + 0.42, rot.y, rot.z),
                        Vec3::new(0.28, 0.68, 0.07),
                        [0.14 * dim, 0.15 * dim, 0.18 * dim],
                        [0.14 * dim, 0.15 * dim, 0.18 * dim],
                        [0.0; 3],
                        0.78,
                        0.32,
                        0.1,
                        5,
                        seed,
                    ));
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.46, z),
                        Vec3::new(rot.x - 0.22, rot.y, rot.z),
                        Vec3::new(1.18, 0.86, 0.09),
                        [0.15 * dim, 0.16 * dim, 0.20 * dim],
                        [0.15 * dim, 0.16 * dim, 0.20 * dim],
                        [boost * 0.5, boost * 0.2, boost * 0.3],
                        0.85,
                        0.24,
                        0.40,
                        5,
                        seed,
                    ));
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.46, z + 0.04),
                        Vec3::new(rot.x - 0.22, rot.y, rot.z),
                        Vec3::new(1.02, 0.72, 0.04),
                        [dim, dim, dim],
                        [dim, dim, dim],
                        [0.14 * dim, 0.10 * dim, 0.16 * dim],
                        0.08,
                        0.10,
                        0.98,
                        4,
                        seed,
                    ));
                }
                FileKind::Model => {
                    self.cyls.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.07, z),
                        rot,
                        Vec3::new(0.84, 0.13, 0.84),
                        [0.13 * dim, 0.15 * dim, 0.21 * dim],
                        [0.13 * dim, 0.15 * dim, 0.21 * dim],
                        [0.0; 3],
                        0.90,
                        0.20,
                        0.35,
                        5,
                        seed,
                    ));
                    self.cyls.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.44, z),
                        Vec3::new(rot.x, rot.y + info.time * 0.6, rot.z),
                        Vec3::new(0.58, 0.62, 0.58),
                        [0.64 * dim, 0.40 * dim, 0.96 * dim],
                        [0.64 * dim, 0.40 * dim, 0.96 * dim],
                        [(0.72 + boost) * dim, (0.30 + boost * 0.5) * dim, (1.35 + boost) * dim],
                        0.35,
                        0.08,
                        0.98,
                        0,
                        seed,
                    ));
                    self.cyls.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.78, z),
                        rot,
                        Vec3::new(0.68, 0.08, 0.68),
                        [0.18 * dim, 0.20 * dim, 0.26 * dim],
                        [0.18 * dim, 0.20 * dim, 0.26 * dim],
                        [0.0; 3],
                        0.92,
                        0.18,
                        0.4,
                        5,
                        seed,
                    ));
                }
                FileKind::Archive => {
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.32, z),
                        rot,
                        Vec3::new(0.88, 0.64, 0.88),
                        [0.48 * dim, 0.35 * dim, 0.21 * dim],
                        [0.48 * dim, 0.35 * dim, 0.21 * dim],
                        [boost * 0.35, boost * 0.25, boost * 0.08],
                        0.15,
                        0.60,
                        0.1,
                        0,
                        seed,
                    ));
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.32, z),
                        rot,
                        Vec3::new(0.92, 0.11, 0.92),
                        [0.16 * dim, 0.18 * dim, 0.22 * dim],
                        [0.16 * dim, 0.18 * dim, 0.22 * dim],
                        [0.0; 3],
                        0.86,
                        0.24,
                        0.3,
                        5,
                        seed,
                    ));
                    self.boxes.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.65, z),
                        rot,
                        Vec3::new(0.22, 0.04, 0.90),
                        [0.95 * dim, 0.72 * dim, 0.20 * dim],
                        [0.95 * dim, 0.72 * dim, 0.20 * dim],
                        [0.55 * dim, 0.36 * dim, 0.06 * dim],
                        0.4,
                        0.22,
                        0.35,
                        0,
                        seed,
                    ));
                }
            }
        }

        bulb_pos
    }

    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        camera: &StudioCamera,
        aspect: f32,
        info: &RenderStateInfo<'_>,
    ) {
        let bulb_pos = self.build_scene_instances(info);
        self.boxes.upload(queue);
        self.cyls.upload(queue);
        self.spheres.upload(queue);
        self.springs.upload(queue);
        self.clock_cases.upload(queue);
        self.binders.upload(queue);
        self.mugs.upload(queue);
        self.luxo_shades.upload(queue);

        let light_view = Mat4::look_at_rh(
            Vec3::new(-4.2, 9.6, 5.4),
            Vec3::new(0.0, 1.8, -1.2),
            Vec3::Y,
        );
        let light_proj = Mat4::orthographic_rh(-8.8, 8.8, -6.5, 6.8, 1.0, 26.0);
        let light_vp = light_proj * light_view;

        let (_, _, _, _, bg, _) = info.material.colors();
        let eye = camera.current_eye();
        let uniforms = SceneUniforms {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, info.lamp_on],
            lamp_pos: [bulb_pos.x, bulb_pos.y, bulb_pos.z, info.time],
            bg_color: [bg[0], bg[1], bg[2], 1.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        // PASS 1: 2048x2048 REAL-TIME SHADOW DEPTH PASS
        {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            spass.set_pipeline(&self.shadow_pipeline);
            spass.set_bind_group(0, &self.shadow_bind_group, &[]);
            self.boxes.draw(&mut spass);
            self.cyls.draw(&mut spass);
            self.spheres.draw(&mut spass);
            self.springs.draw(&mut spass);
            self.clock_cases.draw(&mut spass);
            self.binders.draw(&mut spass);
            self.mugs.draw(&mut spass);
            self.luxo_shades.draw(&mut spass);
        }

        // PASS 2: 4x MSAA LINEAR HDR PBR PASS
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pbr-hdr-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_msaa_view,
                    resolve_target: Some(&self.targets.hdr_resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg[0] as f64,
                            g: bg[1] as f64,
                            b: bg[2] as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.main_pipeline);
            rpass.set_bind_group(0, &self.bind_group, &[]);
            self.boxes.draw(&mut rpass);
            self.cyls.draw(&mut rpass);
            self.spheres.draw(&mut rpass);
            self.springs.draw(&mut rpass);
            self.clock_cases.draw(&mut rpass);
            self.binders.draw(&mut rpass);
            self.mugs.draw(&mut rpass);
            self.luxo_shades.draw(&mut rpass);
        }

        // PASS 3: HALF-RES HDR BLOOM HORIZONTAL BLUR
        {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom-h-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            bpass.set_pipeline(&self.bloom_h_pipeline);
            bpass.set_bind_group(0, &self.targets.bg_bloom_h, &[]);
            bpass.draw(0..3, 0..1);
        }

        // PASS 4: HALF-RES HDR BLOOM VERTICAL BLUR
        {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom-v-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_b_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            bpass.set_pipeline(&self.bloom_v_pipeline);
            bpass.set_bind_group(0, &self.targets.bg_bloom_v, &[]);
            bpass.draw(0..3, 0..1);
        }

        // PASS 5: FINAL COMPOSITE (HDR + Soft Optical Bloom + Lens Vignette + ACES -> sRGB Swapchain)
        {
            let mut cpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            cpass.set_pipeline(&self.composite_pipeline);
            cpass.set_bind_group(0, &self.targets.bg_composite, &[]);
            cpass.draw(0..3, 0..1);
        }
    }
}

fn create_post_targets(
    device: &wgpu::Device,
    post_bgl: &wgpu::BindGroupLayout,
    post_sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
) -> PostTargets {
    let w = width.max(2);
    let h = height.max(2);
    let bw = (w / 2).max(1);
    let bh = (h / 2).max(1);

    let make_tex = |label: &str, tw: u32, th: u32, samples: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
            .create_view(&Default::default())
    };

    let hdr_msaa_view = make_tex("hdr-msaa", w, h, MSAA_SAMPLES, HDR_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let hdr_resolve_view = make_tex("hdr-resolve", w, h, 1, HDR_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
    let depth_view = make_tex("msaa-depth", w, h, MSAA_SAMPLES, wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let bloom_a_view = make_tex("bloom-a", bw, bh, 1, HDR_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
    let bloom_b_view = make_tex("bloom-b", bw, bh, 1, HDR_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);

    let make_bg = |label: &str, a: &wgpu::TextureView, b: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: post_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(a) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(b) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(post_sampler) },
            ],
        })
    };

    let bg_bloom_h = make_bg("bg-bloom-h", &hdr_resolve_view, &hdr_resolve_view);
    let bg_bloom_v = make_bg("bg-bloom-v", &bloom_a_view, &bloom_a_view);
    let bg_composite = make_bg("bg-composite", &hdr_resolve_view, &bloom_b_view);

    PostTargets {
        hdr_msaa_view,
        hdr_resolve_view,
        depth_view,
        bloom_a_view,
        bloom_b_view,
        bg_bloom_h,
        bg_bloom_v,
        bg_composite,
    }
}
