use std::path::Path;

use bytemuck::{Pod, Zeroable};
use chrono::{Local, Timelike};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;

use crate::camera::StudioCamera;
use crate::file_icons::FileIconAtlas;
use crate::flip_digits::{digit_atlas_rgba, DIGIT_COUNT, DIGIT_H, DIGIT_W};
use crate::fs_engine::{
    DeskItem, FileKind, BINDER_D, BINDER_H, BINDER_W, FILE_ICON_SCALE, SHELF_Y, SHELF_Z,
};
use crate::mesh::{
    make_beveled_box, make_ceramic_mug, make_curved_binder, make_cylinder, make_luxo_shade,
    make_mesh_bin, make_sphere, make_spring_coil, make_unit_quad, MeshData, Vertex,
};

// Rgba16Float render targets require 4x MSAA on the supported Metal path.
pub const MSAA_SAMPLES: u32 = 4;
const SHADOW_MAP_SIZE: u32 = 1024;
const POLAROID_TEX_SIZE: u32 = 512;
const POLAROID_MIP_LEVELS: u32 = 10;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub const TRASH_POS: Vec3 = Vec3::new(4.85, 0.0, 1.85);
pub const WALL_SWITCH_POS: Vec3 = Vec3::new(5.58, 2.38, -3.26);
pub const POLAROID_POS: Vec3 = Vec3::new(3.48, 0.0, -1.60);
pub const LAMP_BASE_POS: Vec3 = Vec3::new(-5.18, 0.0, -1.42);
pub const LAMP_WRIST_POS: Vec3 = Vec3::new(-4.42, 2.38, -0.94);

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
                [0.038, 0.155, 0.105],
                [0.72, 0.88, 0.78],
                [0.018, 0.017, 0.016],
                [0.088, 0.082, 0.076],
            ),
            Self::Obsidian => (
                [0.055, 0.068, 0.095],
                [0.026, 0.034, 0.050],
                [0.055, 0.066, 0.082],
                [0.64, 0.76, 0.86],
                [0.008, 0.011, 0.020],
                [0.038, 0.046, 0.066],
            ),
            Self::Oak => (
                [0.52, 0.38, 0.23],
                [0.37, 0.25, 0.14],
                [0.042, 0.168, 0.115],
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
    cam_pos: [f32; 4],  // xyz = eye, w = lamp_on
    lamp_pos: [f32; 4], // xyz = bulb pos, w = room_light_on
    lamp_dir: [f32; 4], // xyz = spotlight aim direction, w = time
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
    pub room_light_on: f32,
    pub lamp_aim: Vec3,
    pub lamp_base_pos: Vec3,
    pub clock_pos: Vec3,
    pub polaroid_pos: Vec3,
    pub trash_pos: Vec3,
    pub lamp_hover: bool,
    pub switch_hover: bool,
    pub polaroid_hover: bool,
    pub time: f32,
    pub items: &'a [DeskItem],
    pub hovered_id: Option<&'a str>,
    pub selected_id: Option<&'a str>,
    pub drag_over_folder_id: Option<&'a str>,
    pub drag_over_trash: bool,
    pub search_query: &'a str,
}

#[derive(Clone, Copy)]
struct Flap {
    shown: u8,
    from: u8,
    to: u8,
    anim: f32,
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
    polaroid_tex: wgpu::Texture,
    // Kept alive: the bind group only holds a view.
    #[allow(dead_code)]
    digit_tex: wgpu::Texture,
    icon_tex: wgpu::Texture,
    icons: FileIconAtlas,
    flaps: [Flap; 4],
    flap_time: f32,

    post_bgl: wgpu::BindGroupLayout,
    post_sampler: wgpu::Sampler,
    targets: PostTargets,

    boxes: InstancedMesh,
    panels: InstancedMesh,
    quads: InstancedMesh,
    cyls: InstancedMesh,
    spheres: InstancedMesh,
    springs: InstancedMesh,
    mesh_bins: InstancedMesh,
    binders: InstancedMesh,
    mugs: InstancedMesh,
    luxo_shades: InstancedMesh,
}

impl DeskRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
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

        // 512x512 sRGB Polaroid photo GPU texture (holds default sunset OR user-chosen real photo!)
        let polaroid_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("polaroid-photo-tex"),
            size: wgpu::Extent3d {
                width: POLAROID_TEX_SIZE,
                height: POLAROID_TEX_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: POLAROID_MIP_LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let polaroid_view = polaroid_tex.create_view(&Default::default());
        let polaroid_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("polaroid-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let default_rgba = generate_default_polaroid_rgba(POLAROID_TEX_SIZE);
        upload_polaroid_rgba(queue, &polaroid_tex, &default_rgba);

        let digit_rgba = digit_atlas_rgba();
        let digit_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("split-flap-digits"),
            size: wgpu::Extent3d {
                width: DIGIT_W * DIGIT_COUNT,
                height: DIGIT_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let digit_view = digit_tex.create_view(&Default::default());
        upload_rgba(queue, &digit_tex, &digit_rgba, DIGIT_W * DIGIT_COUNT, DIGIT_H);

        let icons = FileIconAtlas::new();
        let icon_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("file-icon-atlas"),
            size: wgpu::Extent3d {
                width: crate::file_icons::ATLAS,
                height: crate::file_icons::ATLAS,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let icon_view = icon_tex.create_view(&Default::default());
        let card_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("card-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&polaroid_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&polaroid_samp) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&digit_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&card_samp) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&icon_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&card_samp) },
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

        let boxes = InstancedMesh::new(device, &make_beveled_box(0.045), 1152);
        // Near-sharp panels: a fat bevel on a thin frame reads as a serrated border.
        let panels = InstancedMesh::new(device, &make_beveled_box(0.012), 160);
        let quads = InstancedMesh::new(device, &make_unit_quad(), 96);
        let cyls = InstancedMesh::new(device, &make_cylinder(40), 256);
        let spheres = InstancedMesh::new(device, &make_sphere(16, 24), 32);
        let springs = InstancedMesh::new(device, &make_spring_coil(11, 10), 16);
        let mesh_bins = InstancedMesh::new(device, &make_mesh_bin(48), 4);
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
            polaroid_tex,
            digit_tex,
            icon_tex,
            icons,
            flaps: [Flap { shown: 255, from: 0, to: 0, anim: 0.0 }; 4],
            flap_time: 0.0,
            post_bgl,
            post_sampler,
            targets,
            boxes,
            panels,
            quads,
            cyls,
            spheres,
            springs,
            mesh_bins,
            binders,
            mugs,
            luxo_shades,
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.targets = create_post_targets(device, &self.post_bgl, &self.post_sampler, width, height);
    }

    /// Decode a user-selected local photo (.png/.jpg/.webp), square-crop to 512x512, and upload to GPU!
    pub fn load_polaroid_photo(&self, queue: &wgpu::Queue, path: &Path) -> Result<(), String> {
        let img = image::open(path).map_err(|e| format!("无法读取图片: {e}"))?;
        let (w, h) = (img.width(), img.height());
        let side = w.min(h);
        let cx = (w - side) / 2;
        let cy = (h - side) / 2;
        let cropped = img.crop_imm(cx, cy, side, side);
        let resized = cropped
            .resize_exact(POLAROID_TEX_SIZE, POLAROID_TEX_SIZE, image::imageops::FilterType::Triangle)
            .to_rgba8();
        upload_polaroid_rgba(queue, &self.polaroid_tex, resized.as_raw());
        Ok(())
    }

    /// Steerable Pixar Luxo Jr. articulated dual-arm spring lamp with Natural Light bulb!
    fn build_pixar_luxo_lamp(&mut self, lamp_on: f32, lamp_aim: Vec3, base: Vec3, hover: bool) -> (Vec3, Vec3) {
        let enamel = if hover { [0.13, 0.15, 0.18] } else { [0.035, 0.043, 0.055] };
        let chrome = [0.25, 0.28, 0.33];
        let dark_joint = [0.018, 0.022, 0.030];
        let brass = [0.42, 0.48, 0.56];

        // Weighted stepped domed circular base + clickable crimson power switch
        self.cyls.push(InstanceRaw::new(
            base + Vec3::new(0.0, 0.045, 0.0), Vec3::ZERO, Vec3::new(1.06, 0.09, 1.06),
            enamel, enamel, [0.0; 3], 0.25, 0.22, 0.75, 0, 0.0,
        ));
        self.cyls.push(InstanceRaw::new(
            base + Vec3::new(0.0, 0.115, 0.0), Vec3::ZERO, Vec3::new(0.82, 0.075, 0.82),
            enamel, enamel, [0.0; 3], 0.25, 0.22, 0.75, 0, 0.0,
        ));
        // Recessed metal socket and a rounded red plunger with clear travel.
        self.cyls.push(InstanceRaw::new(
            base + Vec3::new(0.28, 0.105, 0.24), Vec3::ZERO, Vec3::new(0.20, 0.045, 0.20),
            [0.10, 0.12, 0.15], [0.10, 0.12, 0.15], [0.0; 3], 0.82, 0.25, 0.2, 5, 0.0,
        ));
        let button_y = 0.135 + 0.065 * lamp_on;
        self.spheres.push(InstanceRaw::new(
            base + Vec3::new(0.28, button_y, 0.24), Vec3::ZERO, Vec3::new(0.12, 0.07, 0.12),
            [0.72, 0.09, 0.075], [0.72, 0.09, 0.075], [0.06 * lamp_on, 0.0, 0.0],
            0.24, 0.28, 0.32, 0, 0.0,
        ));
        self.cyls.push(InstanceRaw::new(
            base + Vec3::new(0.0, 0.22, 0.0), Vec3::ZERO, Vec3::new(0.24, 0.16, 0.24),
            chrome, chrome, [0.0; 3], 0.94, 0.16, 0.4, 5, 0.0,
        ));

        let p_base = base + Vec3::new(0.0, 0.30, 0.0);
        let p_elbow = base + Vec3::new(-0.34, 1.48, -0.18);
        let p_wrist = base + (LAMP_WRIST_POS - LAMP_BASE_POS);

        let side = Vec3::new(-0.42, 0.0, 0.91).normalize();
        let fwd_off = Vec3::new(0.09, 0.0, 0.04);

        self.boxes.push(InstanceRaw::new(
            p_base, Vec3::new(0.0, 0.42, 0.0), Vec3::new(0.22, 0.14, 0.22),
            dark_joint, dark_joint, [0.0; 3], 0.82, 0.28, 0.2, 5, 0.0,
        ));

        // Lower parallel dual bars + 2 REAL 3D helical coil springs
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
            let sp_a = p_base + off_s * 1.45 + Vec3::new(0.08, 0.05, 0.02);
            let sp_b = p_base.lerp(p_elbow, 0.78) + off_s * 1.45 - Vec3::new(0.04, 0.0, 0.02);
            self.springs.push(InstanceRaw::between(
                sp_a, sp_b, 0.105, chrome, 0.96, 0.16, 0.4, 5,
            ));
        }

        // Elbow knuckle & brass wingnuts
        self.cyls.push(InstanceRaw::between(
            p_elbow - side * 0.14, p_elbow + side * 0.14,
            0.20, dark_joint, 0.84, 0.26, 0.25, 5,
        ));
        self.cyls.push(InstanceRaw::between(
            p_elbow - side * 0.17, p_elbow + side * 0.17,
            0.10, brass, 0.95, 0.18, 0.45, 5,
        ));

        // Upper parallel arm + upper helical spring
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
        self.springs.push(InstanceRaw::between(
            p_elbow + Vec3::new(0.06, 0.12, 0.04),
            p_elbow.lerp(p_wrist, 0.72) + Vec3::new(0.0, 0.11, 0.0),
            0.095, chrome, 0.96, 0.16, 0.4, 5,
        ));

        // Swivel wrist + steerable Luxo flared bell shade aiming straight at `lamp_aim`!
        self.spheres.push(InstanceRaw::new(
            p_wrist, Vec3::ZERO, Vec3::splat(0.16),
            dark_joint, dark_joint, [0.0; 3], 0.85, 0.24, 0.3, 5, 0.0,
        ));
        let aim_dir = (lamp_aim - p_wrist).normalize_or_zero();
        let shade_q = Quat::from_rotation_arc(Vec3::Y, -aim_dir);
        let shade_center = p_wrist + aim_dir * 0.40;
        let hover_em = if hover { [0.14, 0.12, 0.08] } else { [0.0; 3] };

        self.luxo_shades.push(InstanceRaw::from_quat(
            shade_center,
            shade_q,
            Vec3::new(0.96, 0.92, 0.96),
            enamel,
            enamel,
            hover_em,
            0.28,
            0.20,
            0.82,
            0,
            0.0,
        ));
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

        // Clean High-CRI Natural Light Frosted Glass Spherical Bulb inside the Luxo shade!
        let bulb_pos = p_wrist + aim_dir * 0.56;
        let lg = lamp_on * 4.0 + 0.12;
        self.spheres.push(InstanceRaw::new(
            bulb_pos,
            Vec3::ZERO,
            Vec3::splat(0.30),
            [1.0, 0.98, 0.94],
            [1.0, 0.98, 0.94],
            [lg, lg * 0.95, lg * 0.86],
            0.04,
            0.18,
            0.6,
            0,
            0.0,
        ));

        (bulb_pos, aim_dir)
    }

    /// Build a Real 3D Physical Wall Rocker Light Switch on the right wall!
    /// Turning it OFF kills global room lighting while shelf LEDs & Pixar lamp stay 100% ON!
    fn build_wall_light_switch(&mut self, room_on: f32, hover: bool) {
        let p = WALL_SWITCH_POS;
        let plate_col = if hover { [0.88, 0.86, 0.82] } else { [0.80, 0.78, 0.74] };
        let brass = [0.82, 0.64, 0.28];

        // Wall mounting face plate
        self.boxes.push(InstanceRaw::new(
            p, Vec3::ZERO, Vec3::new(0.54, 0.82, 0.05),
            plate_col, plate_col, if hover { [0.08, 0.08, 0.07] } else { [0.0; 3] },
            0.18, 0.34, 0.45, 5, 0.0,
        ));
        // Dark recessed inner switch frame
        self.boxes.push(InstanceRaw::new(
            p + Vec3::new(0.0, 0.0, 0.025), Vec3::ZERO, Vec3::new(0.28, 0.46, 0.03),
            [0.10, 0.11, 0.13], [0.10, 0.11, 0.13], [0.0; 3], 0.3, 0.5, 0.1, 0, 0.0,
        ));
        // Physical tilting 3D rocker paddle (tilts UP when ON, DOWN when OFF!)
        let tilt = -0.22 + (1.0 - room_on) * 0.44;
        self.boxes.push(InstanceRaw::new(
            p + Vec3::new(0.0, 0.0, 0.055), Vec3::new(tilt, 0.0, 0.0), Vec3::new(0.22, 0.38, 0.07),
            [0.92, 0.90, 0.86], [0.92, 0.90, 0.86], [0.0; 3], 0.12, 0.28, 0.55, 0, 0.0,
        ));
        // Subtle glowing amber night-finder pilot LED bar on switch (brighter when room is dark!)
        let pilot = 0.5 + (1.0 - room_on) * 1.9;
        self.boxes.push(InstanceRaw::new(
            p + Vec3::new(0.0, 0.26, 0.032), Vec3::ZERO, Vec3::new(0.14, 0.028, 0.015),
            [1.0, 0.78, 0.36], [1.0, 0.78, 0.36], [pilot, pilot * 0.68, pilot * 0.22], 0.1, 0.2, 0.0, 0, 0.0,
        ));
        // Top & bottom tiny brass mounting screws
        for sy in [-0.32_f32, 0.32] {
            self.cyls.push(InstanceRaw::new(
                p + Vec3::new(0.0, sy, 0.028), Vec3::new(std::f32::consts::FRAC_PI_2, 0.0, 0.0),
                Vec3::new(0.045, 0.018, 0.045), brass, brass, [0.0; 3], 0.95, 0.18, 0.4, 5, 0.0,
            ));
        }
    }

    /// Solari-style split-flap clock. Each leaf falls on a hinge when its digit changes.
    fn build_split_flap_clock(&mut self, center: Vec3, time: f32) {
        let now = Local::now();
        let digits = [
            (now.hour() / 10) as u8,
            (now.hour() % 10) as u8,
            (now.minute() / 10) as u8,
            (now.minute() % 10) as u8,
        ];
        self.tick_flaps(digits, time);

        let q = Quat::from_rotation_x(-0.16);
        let case = [0.10, 0.09, 0.08];
        let case2 = [0.045, 0.042, 0.040];
        let brass = [0.62, 0.46, 0.22];

        self.boxes.push(InstanceRaw::from_quat(
            center + q * Vec3::new(0.0, 0.0, -0.06), q, Vec3::new(1.58, 0.72, 0.30),
            case, case2, [0.0; 3], 0.62, 0.34, 0.28, 5, 0.0,
        ));
        let bezel = [0.03, 0.03, 0.034];
        self.boxes.push(InstanceRaw::from_quat(
            center + q * Vec3::new(0.0, 0.26, 0.12), q, Vec3::new(1.46, 0.055, 0.04),
            bezel, bezel, [0.0; 3], 0.4, 0.45, 0.15, 5, 1.0,
        ));
        self.boxes.push(InstanceRaw::from_quat(
            center + q * Vec3::new(0.0, -0.26, 0.12), q, Vec3::new(1.46, 0.055, 0.04),
            bezel, bezel, [0.0; 3], 0.4, 0.45, 0.15, 5, 1.0,
        ));
        self.boxes.push(InstanceRaw::from_quat(
            center + q * Vec3::new(-0.72, 0.0, 0.12), q, Vec3::new(0.05, 0.58, 0.04),
            bezel, bezel, [0.0; 3], 0.4, 0.45, 0.15, 5, 1.0,
        ));
        self.boxes.push(InstanceRaw::from_quat(
            center + q * Vec3::new(0.72, 0.0, 0.12), q, Vec3::new(0.05, 0.58, 0.04),
            bezel, bezel, [0.0; 3], 0.4, 0.45, 0.15, 5, 1.0,
        ));
        for sx in [-0.48_f32, 0.48] {
            self.boxes.push(InstanceRaw::from_quat(
                center + q * Vec3::new(sx, -0.39, 0.02), q, Vec3::new(0.26, 0.05, 0.28),
                brass, brass, [0.0; 3], 0.88, 0.26, 0.45, 5, 0.0,
            ));
        }

        let xs = [-0.50_f32, -0.18, 0.18, 0.50];
        let card_w = 0.28_f32;
        let half_h = 0.205_f32;
        let face_z = 0.16_f32;
        for i in 0..4 {
            let flap = self.flaps[i];
            let hinge = Vec3::new(xs[i], 0.015, face_z);
            let shown = if flap.shown == 255 { digits[i] } else { flap.shown };
            let flipping = flap.anim > 0.0;
            let top_digit = if flipping { flap.to } else { shown };
            let bot_digit = if flipping { flap.from } else { shown };

            self.boxes.push(InstanceRaw::from_quat(
                center + q * Vec3::new(xs[i], 0.015, face_z - 0.025),
                q,
                Vec3::new(card_w + 0.028, half_h * 2.0 + 0.03, 0.02),
                [0.012, 0.012, 0.014],
                [0.012, 0.012, 0.014],
                [0.0; 3],
                0.15,
                0.75,
                0.0,
                0,
                0.0,
            ));
            self.push_leaf(center + q * (hinge + Vec3::new(0.0, half_h * 0.5, 0.0)), q, card_w, half_h, top_digit, 0.0);
            self.push_leaf(center + q * (hinge + Vec3::new(0.0, -half_h * 0.5, 0.0)), q, card_w, half_h, bot_digit, 1.0);

            let left = center + q * (hinge + Vec3::new(-card_w * 0.48, 0.0, 0.014));
            let right = center + q * (hinge + Vec3::new(card_w * 0.48, 0.0, 0.014));
            self.cyls.push(InstanceRaw::between(left, right, 0.005, [0.22, 0.20, 0.18], 0.75, 0.32, 0.25, 5));

            if flipping {
                let spin = Quat::from_rotation_x(flap_angle(flap.anim));
                let mid = hinge + spin * Vec3::new(0.0, half_h * 0.5, 0.018);
                let q_flap = q * spin;
                self.push_leaf(center + q * mid, q_flap, card_w, half_h, flap.from, 0.0);
                let mid_back = hinge + spin * Vec3::new(0.0, half_h * 0.5, 0.010);
                let q_back = q_flap * Quat::from_rotation_y(std::f32::consts::PI);
                self.push_leaf(center + q * mid_back, q_back, card_w, half_h, flap.to, 2.0);
                self.boxes.push(InstanceRaw::from_quat(
                    center + q * mid,
                    q_flap,
                    Vec3::new(card_w * 0.98, half_h * 0.98, 0.010),
                    [0.03, 0.03, 0.032],
                    [0.03, 0.03, 0.032],
                    [0.0; 3],
                    0.25,
                    0.5,
                    0.05,
                    0,
                    0.0,
                ));
            }
        }
        for cx in [0.0_f32] {
            for cy in [0.09_f32, -0.06] {
                self.boxes.push(InstanceRaw::from_quat(
                    center + q * Vec3::new(cx, cy, face_z + 0.012),
                    q,
                    Vec3::new(0.032, 0.032, 0.018),
                    [0.86, 0.82, 0.72],
                    [0.86, 0.82, 0.72],
                    [0.0; 3],
                    0.12,
                    0.4,
                    0.15,
                    0,
                    0.0,
                ));
            }
        }
    }

    pub fn clock_is_flipping(&self) -> bool {
        self.flaps.iter().any(|flap| flap.anim > 0.0)
    }

    fn tick_flaps(&mut self, digits: [u8; 4], time: f32) {
        let dt = if self.flap_time == 0.0 {
            0.0
        } else {
            (time - self.flap_time).clamp(0.0, 0.05)
        };
        self.flap_time = time.max(0.0001);
        for i in 0..4 {
            let target = digits[i];
            let flap = &mut self.flaps[i];
            if flap.shown == 255 {
                flap.shown = target;
                flap.from = target;
                flap.to = target;
                flap.anim = 0.0;
                continue;
            }
            if flap.anim <= 0.0 {
                if flap.shown != target {
                    flap.from = flap.shown;
                    flap.to = target;
                    flap.anim = 0.001;
                }
            } else {
                flap.anim += dt / 0.46;
                if flap.anim >= 1.0 {
                    flap.shown = flap.to;
                    flap.anim = 0.0;
                    if flap.shown != target {
                        flap.from = flap.shown;
                        flap.to = target;
                        flap.anim = 0.001;
                    }
                }
            }
        }
    }

    fn push_leaf(&mut self, pos: Vec3, q: Quat, w: f32, h: f32, digit: u8, mode: f32) {
        let mut inst = InstanceRaw::from_quat(
            pos,
            q,
            Vec3::new(w, h, 1.0),
            [0.07, 0.07, 0.075],
            [0.07, 0.07, 0.075],
            [0.0; 3],
            0.04,
            0.62,
            0.06,
            11,
            0.0,
        );
        inst.extra[1] = digit as f32;
        inst.extra[2] = mode;
        self.quads.push(inst);
    }

    /// Small standing card. The front face is the operating system's icon for this file.
    pub fn reset_file_icons(&mut self) { self.icons = FileIconAtlas::new(); }

    fn push_file_card(
        &mut self,
        anchor: Vec3,
        x: f32,
        y: f32,
        z: f32,
        rot: Vec3,
        dim: f32,
        boost: f32,
        path: &std::path::Path,
    ) {
        let slot = self.icons.slot_for_path(path) as f32;
        let q = Quat::from_euler(glam::EulerRot::YXZ, rot.y, rot.x - 0.50, rot.z);
        let (center, scale) = file_icon(anchor, Vec3::new(x, y + 0.48, z), Vec3::new(0.78, 0.86, 0.055));
        let card = [0.20 * dim, 0.205 * dim, 0.22 * dim];
        let mut inst = InstanceRaw::from_quat(
            center,
            q,
            scale,
            card,
            card,
            [boost * 0.22, boost * 0.22, boost * 0.18],
            0.05,
            0.5,
            0.1,
            10,
            0.0,
        );
        inst.extra[1] = slot;
        inst.extra[3] = scale.x / scale.y.max(0.001);
        self.panels.push(inst);
        let (foot_p, foot_s) = file_icon(anchor, Vec3::new(x, y + 0.03, z + 0.04), Vec3::new(0.40, 0.04, 0.28));
        self.boxes.push(InstanceRaw::new(
            foot_p,
            Vec3::new(rot.x, rot.y, rot.z),
            foot_s,
            [0.11 * dim, 0.11 * dim, 0.12 * dim],
            [0.11 * dim, 0.11 * dim, 0.12 * dim],
            [0.0; 3],
            0.35,
            0.42,
            0.12,
            5,
            0.0,
        ));
    }

    /// Build a Classic Polaroid Instant Photo Standing Frame just to the left of the Clock!
    fn build_polaroid_frame(&mut self, wood1: [f32; 3], wood2: [f32; 3], base: Vec3, hover: bool) {
        let q = Quat::from_euler(glam::EulerRot::YXZ, -0.16, -0.15, 0.0);

        // Minimalist slotted walnut wood card stand resting on desk
        self.boxes.push(InstanceRaw::new(
            base + Vec3::new(0.0, 0.055, 0.0),
            Vec3::new(0.0, -0.16, 0.0),
            Vec3::new(0.84, 0.11, 0.28),
            wood1,
            wood2,
            [0.0; 3],
            0.08,
            0.36,
            0.5,
            1,
            4.2,
        ));

        // One sharp card. The photo window is painted in-shader with fwidth AA,
        // so the white margin is not a second beveled mesh with a jagged rim.
        let card_center = base + Vec3::new(0.0, 0.64, -0.02);
        let paper_col = if hover { [0.99, 0.98, 0.95] } else { [0.94, 0.93, 0.89] };
        let hover_em = if hover { [0.14, 0.13, 0.11] } else { [0.0; 3] };

        self.panels.push(InstanceRaw::from_quat(
            card_center,
            q,
            Vec3::new(0.96, 1.16, 0.040),
            paper_col,
            paper_col,
            hover_em,
            0.02,
            0.62,
            0.22,
            9,
            0.0,
        ));
    }

    fn build_scene_instances(&mut self, info: &RenderStateInfo<'_>) -> (Vec3, Vec3) {
        self.boxes.clear();
        self.panels.clear();
        self.quads.clear();
        self.cyls.clear();
        self.spheres.clear();
        self.springs.clear();
        self.mesh_bins.clear();
        self.binders.clear();
        self.mugs.clear();
        self.luxo_shades.clear();

        let (wood1, wood2, mat_col, mat_ink, _, wall_col) = info.material.colors();

        // 1. Studio Back Wall + Acoustic Walnut Wood-Slat Backdrop
        self.boxes.push(InstanceRaw::new(
            Vec3::new(0.0, 3.2, -3.48), Vec3::ZERO, Vec3::new(28.0, 15.0, 0.35),
            wall_col, wall_col, [0.0; 3], 0.02, 0.92, 0.0, 7, 0.0,
        ));
        self.boxes.push(InstanceRaw::new(
            Vec3::new(0.0, 3.1, -3.29), Vec3::ZERO, Vec3::new(10.6, 6.2, 0.05),
            [0.024, 0.026, 0.030], [0.024, 0.026, 0.030], [0.0; 3], 0.02, 0.95, 0.0, 0, 0.0,
        ));
        for s in 0..30 {
            let sx = -5.08 + s as f32 * 0.35;
            self.boxes.push(InstanceRaw::new(
                Vec3::new(sx, 3.1, -3.22), Vec3::ZERO, Vec3::new(0.18, 6.1, 0.09),
                wood1, wood2, [0.0; 3], 0.06, 0.42, 0.35, 1, s as f32 * 0.31,
            ));
        }

        // 2. THREE WALL-MOUNTED FLOATING SHELVES (LED strips stay 100% ON even when room light switch is OFF!)
        let shelf_led = 2.6;
        for &sy in &SHELF_Y {
            self.boxes.push(InstanceRaw::new(
                Vec3::new(0.0, sy - 0.06, SHELF_Z), Vec3::ZERO, Vec3::new(9.65, 0.12, 1.14),
                wood1, wood2, [0.0; 3], 0.08, 0.34, 0.60, 1, sy,
            ));
            for bx in [-4.0_f32, 0.0, 4.0] {
                self.boxes.push(InstanceRaw::new(
                    Vec3::new(bx, sy - 0.24, -3.14), Vec3::ZERO, Vec3::new(0.10, 0.28, 0.14),
                    [0.72, 0.56, 0.26], [0.72, 0.56, 0.26], [0.0; 3], 0.94, 0.20, 0.4, 5, 0.0,
                ));
                self.boxes.push(InstanceRaw::new(
                    Vec3::new(bx, sy - 0.14, -2.76), Vec3::ZERO, Vec3::new(0.10, 0.07, 0.82),
                    [0.72, 0.56, 0.26], [0.72, 0.56, 0.26], [0.0; 3], 0.94, 0.20, 0.4, 5, 0.0,
                ));
            }
            for ex in [-4.58_f32, 4.58] {
                self.boxes.push(InstanceRaw::new(
                    Vec3::new(ex, sy + 0.36, SHELF_Z), Vec3::ZERO, Vec3::new(0.055, 0.72, 0.78),
                    [0.14, 0.16, 0.20], [0.14, 0.16, 0.20], [0.0; 3], 0.88, 0.24, 0.25, 5, 0.0,
                ));
            }
            self.boxes.push(InstanceRaw::new(
                Vec3::new(0.0, sy - 0.125, SHELF_Z + 0.38), Vec3::ZERO, Vec3::new(9.1, 0.024, 0.042),
                [1.0, 0.90, 0.72], [1.0, 0.90, 0.72], [shelf_led, shelf_led * 0.78, shelf_led * 0.48],
                0.05, 0.2, 0.0, 0, 0.0,
            ));
        }

        // 3. RIGHT WALL PHYSICAL LIGHT SWITCH (Controls global room light only!)
        self.build_wall_light_switch(info.room_light_on, info.switch_hover);

        // 4. Solid Desk Slab & Legs
        self.boxes.push(InstanceRaw::new(
            Vec3::new(0.0, -0.18, -0.30), Vec3::ZERO, Vec3::new(12.2, 0.36, 5.95),
            wood1, wood2, [0.0; 3], 0.08, 0.34, 0.62, 1, 0.0,
        ));
        for (lx, lz) in [(-5.4, -2.8), (5.4, -2.8), (-5.4, 2.2), (5.4, 2.2)] {
            self.boxes.push(InstanceRaw::new(
                Vec3::new(lx, -2.2, lz), Vec3::ZERO, Vec3::new(0.22, 4.0, 0.22),
                [0.07, 0.08, 0.10], [0.07, 0.08, 0.10], [0.0; 3], 0.80, 0.34, 0.15, 5, 0.0,
            ));
        }

        // 5. Self-Healing Architect Cutting Mat (美工切割垫板)
        self.boxes.push(InstanceRaw::new(
            Vec3::new(0.0, 0.017, 0.25), Vec3::ZERO, Vec3::new(8.8, 0.034, 4.25),
            mat_col, mat_ink, [0.0; 3], 0.02, 0.80, 0.05, 2, 0.0,
        ));

        // 6. Steerable Pixar Luxo Jr. Lamp (Natural Light)
        let (bulb_pos, aim_dir) = self.build_pixar_luxo_lamp(info.lamp_on, info.lamp_aim, info.lamp_base_pos, info.lamp_hover);

        // 8. POLAROID PHOTO FRAME (Just to the left of the Big-Digit Clock!)
        self.build_polaroid_frame(wood1, wood2, info.polaroid_pos, info.polaroid_hover);

        // 9. SPLIT-FLAP MECHANICAL DESK CLOCK
        self.build_split_flap_clock(info.clock_pos, info.time);

        // 10. OPEN-TOP WIRE-MESH METAL TRASH BIN (无盖金属网格笔筒废纸篓, mat_type = 8!)
        let tx = info.trash_pos.x;
        let tz = info.trash_pos.z;
        let bin_col = if info.drag_over_trash {
            [0.72, 0.18, 0.20]
        } else {
            [0.14, 0.16, 0.19]
        };
        let bin_em = if info.drag_over_trash {
            [0.65, 0.10, 0.12]
        } else {
            [0.0; 3]
        };
        self.mesh_bins.push(InstanceRaw::new(
            Vec3::new(tx, 0.46, tz),
            Vec3::ZERO,
            Vec3::new(0.94, 0.92, 0.94),
            bin_col,
            bin_col,
            bin_em,
            0.88,
            0.28,
            0.25,
            8, // Perforated diamond wire-mesh shader!
            0.0,
        ));

        // 11. ALL FOLDERS ON WALL SHELVES & FILES ON CUTTING MAT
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
            let y = item.base_y
                + item.y
                + if matches_search && item.kind != FileKind::Dir {
                    0.16 * FILE_ICON_SCALE
                } else {
                    0.0
                };
            let z = item.z;
            let rot = Vec3::new(item.tilt_x, item.rot, item.tilt_z);
            let anchor = Vec3::new(x, y, z);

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
                        Vec3::new(x, y + bh * 0.5, z), rot, Vec3::new(BINDER_W, bh, BINDER_D),
                        c, c, em, 0.06, 0.54, 0.18, 6, seed,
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
                        Vec3::new(x, y + bh * 0.58, front_z - 0.008), rot,
                        Vec3::new(BINDER_W * 0.66, bh * 0.62, 0.026),
                        plate_col, plate_col, plate_em, 0.02, 0.72, 0.06, 0, seed,
                    ));
                    for band_y in [y + bh * 0.92, y + bh * 0.23] {
                        self.boxes.push(InstanceRaw::new(
                            Vec3::new(x, band_y, front_z - 0.005), rot,
                            Vec3::new(BINDER_W * 0.72, 0.020, 0.024),
                            [0.82 * dim, 0.66 * dim, 0.30 * dim],
                            [0.82 * dim, 0.66 * dim, 0.30 * dim],
                            [0.0; 3], 0.95, 0.18, 0.45, 5, seed,
                        ));
                    }
                    self.cyls.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.13, front_z - 0.004),
                        Vec3::new(std::f32::consts::FRAC_PI_2, 0.0, 0.0),
                        Vec3::new(0.13, 0.024, 0.13),
                        [0.80 * dim, 0.64 * dim, 0.28 * dim],
                        [0.80 * dim, 0.64 * dim, 0.28 * dim],
                        [0.0; 3], 0.95, 0.18, 0.4, 5, seed,
                    ));
                    self.cyls.push(InstanceRaw::new(
                        Vec3::new(x, y + 0.13, front_z + 0.002),
                        Vec3::new(std::f32::consts::FRAC_PI_2, 0.0, 0.0),
                        Vec3::new(0.08, 0.022, 0.08),
                        [0.03, 0.03, 0.04], [0.03, 0.03, 0.04], [0.0; 3], 0.1, 0.9, 0.0, 0, seed,
                    ));
                }
                FileKind::Doc | FileKind::Code | FileKind::Media | FileKind::Model | FileKind::Archive => {
                    self.push_file_card(anchor, x, y, z, rot, dim, boost, &item.path);
                }
            }
        }

        (bulb_pos, aim_dir)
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
        let (bulb_pos, aim_dir) = self.build_scene_instances(info);
        if let Some(px) = self.icons.take_upload() {
            upload_rgba(queue, &self.icon_tex, px, crate::file_icons::ATLAS, crate::file_icons::ATLAS);
        }
        self.boxes.upload(queue);
        self.panels.upload(queue);
        self.quads.upload(queue);
        self.cyls.upload(queue);
        self.spheres.upload(queue);
        self.springs.upload(queue);
        self.mesh_bins.upload(queue);
        self.binders.upload(queue);
        self.mugs.upload(queue);
        self.luxo_shades.upload(queue);

        // Shadow light shifts gently with the steerable Pixar lamp aim so shadows move realistically!
        let shadow_eye = Vec3::new(-4.4 + info.lamp_aim.x * 0.22, 9.2, 4.8 + info.lamp_aim.z * 0.35);
        let light_view = Mat4::look_at_rh(shadow_eye, Vec3::new(0.0, 1.6, -1.0), Vec3::Y);
        let light_proj = Mat4::orthographic_rh(-8.8, 8.8, -6.5, 6.8, 1.0, 26.0);
        let light_vp = light_proj * light_view;

        let (_, _, _, _, bg, _) = info.material.colors();
        let eye = camera.current_eye();
        let uniforms = SceneUniforms {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, info.lamp_on],
            lamp_pos: [bulb_pos.x, bulb_pos.y, bulb_pos.z, info.room_light_on],
            lamp_dir: [aim_dir.x, aim_dir.y, aim_dir.z, info.time],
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
            self.panels.draw(&mut spass);
            self.quads.draw(&mut spass);
            self.cyls.draw(&mut spass);
            self.spheres.draw(&mut spass);
            self.springs.draw(&mut spass);
            self.mesh_bins.draw(&mut spass);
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
                            r: (bg[0] * (0.18 + 0.82 * info.room_light_on)) as f64,
                            g: (bg[1] * (0.18 + 0.82 * info.room_light_on)) as f64,
                            b: (bg[2] * (0.18 + 0.82 * info.room_light_on)) as f64,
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
            self.panels.draw(&mut rpass);
            self.quads.draw(&mut rpass);
            self.cyls.draw(&mut rpass);
            self.spheres.draw(&mut rpass);
            self.springs.draw(&mut rpass);
            self.mesh_bins.draw(&mut rpass);
            self.binders.draw(&mut rpass);
            self.mugs.draw(&mut rpass);
            self.luxo_shades.draw(&mut rpass);
        }

        // PASS 3..5: SEPARABLE HDR OPTICAL BLOOM + ACES COMPOSITE
        {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom-h-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            bpass.set_pipeline(&self.bloom_h_pipeline);
            bpass.set_bind_group(0, &self.targets.bg_bloom_h, &[]);
            bpass.draw(0..3, 0..1);
        }
        {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom-v-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_b_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            bpass.set_pipeline(&self.bloom_v_pipeline);
            bpass.set_bind_group(0, &self.targets.bg_bloom_v, &[]);
            bpass.draw(0..3, 0..1);
        }
        {
            let mut cpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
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

/// Shrink a desk-file prop around its item anchor so the pieces stay assembled.
fn file_icon(anchor: Vec3, pos: Vec3, scale: Vec3) -> (Vec3, Vec3) {
    (
        anchor + (pos - anchor) * FILE_ICON_SCALE,
        scale * FILE_ICON_SCALE,
    )
}

fn flap_angle(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let slam = t.powf(1.65) * std::f32::consts::PI;
    if t > 0.84 {
        let u = (t - 0.84) / 0.16;
        slam + (u * std::f32::consts::PI).sin() * (1.0 - u) * 0.05
    } else {
        slam
    }
}

fn upload_rgba(queue: &wgpu::Queue, tex: &wgpu::Texture, rgba: &[u8], width: u32, height: u32) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

fn upload_polaroid_rgba(queue: &wgpu::Queue, tex: &wgpu::Texture, rgba: &[u8]) {
    let mut level = rgba.to_vec();
    let mut size = POLAROID_TEX_SIZE;
    for mip in 0..POLAROID_MIP_LEVELS {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &level,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 4),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        if size == 1 {
            break;
        }
        level = downsample_rgba(&level, size);
        size /= 2;
    }
}

fn downsample_rgba(src: &[u8], size: u32) -> Vec<u8> {
    let n = size / 2;
    let mut dst = vec![0u8; (n * n * 4) as usize];
    for y in 0..n {
        for x in 0..n {
            for c in 0..4 {
                let mut acc = 0u32;
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        let sx = x * 2 + dx;
                        let sy = y * 2 + dy;
                        acc += src[((sy * size + sx) * 4 + c) as usize] as u32;
                    }
                }
                dst[((y * n + x) * 4 + c) as usize] = (acc / 4) as u8;
            }
        }
    }
    dst
}

/// Generate a warm nostalgic golden-hour instant film default photo until the user picks their own!
fn generate_default_polaroid_rgba(size: u32) -> Vec<u8> {
    let mut data = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        let v = 1.0 - (y as f32 / size as f32);
        for x in 0..size {
            let u = x as f32 / size as f32;
            // Warm twilight sky gradient
            let mut r = 0.96 * (1.0 - v) + 0.14 * v;
            let mut g = 0.56 * (1.0 - v) + 0.24 * v;
            let mut b = 0.36 * (1.0 - v) + 0.48 * v;

            // Golden sun glow
            let d_sun = ((u - 0.58).powi(2) + (v - 0.54).powi(2)).sqrt();
            let sun = ((0.22 - d_sun) / 0.14).clamp(0.0, 1.0);
            r += sun * 0.95;
            g += sun * 0.78;
            b += sun * 0.45;

            // Distant misty mountain range & dark foreground hill
            let m1 = 0.36 + 0.06 * (u * 5.2).sin() + 0.025 * (u * 13.0).cos();
            let m2 = 0.23 + 0.045 * (u * 7.8 + 1.4).sin();
            if v < m1 {
                r *= 0.42;
                g *= 0.38;
                b *= 0.52;
            }
            if v < m2 {
                r *= 0.32;
                g *= 0.30;
                b *= 0.36;
            }

            // Subtle Polaroid film edge vignette
            let vig = (1.0 - ((u - 0.5).powi(2) + (v - 0.5).powi(2)) * 0.7).clamp(0.65, 1.0);
            let idx = ((y * size + x) * 4) as usize;
            data[idx] = (r.clamp(0.0, 1.0) * vig * 255.0) as u8;
            data[idx + 1] = (g.clamp(0.0, 1.0) * vig * 255.0) as u8;
            data[idx + 2] = (b.clamp(0.0, 1.0) * vig * 255.0) as u8;
            data[idx + 3] = 255;
        }
    }
    data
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
