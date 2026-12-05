//! GPU primal step using wgpu.
//!
//! This module is a **separate** implementation of the per-body primal solve
//! and delta application, running all bodies in parallel on the GPU. It is
//! intentionally kept apart from the CPU solver ([`crate::solver`]) so that
//! the core (CPU) delivery is unaffected: the GPU is an optional feature.
//!
//! Scope boundary: the force **stamping** (building each body's 6x6 system)
//! stays on the CPU because forces are heterogeneous [`crate::force::Force`]
//! objects that cannot be expressed in a shader. The GPU only consumes the
//! already-stamped [`crate::solver::BodySystem`]s and runs the expensive part —
//! the per-body 6x6 LDL^T solve plus the delta application — in parallel.
//!
//! The GPU primal step is equivalent to the CPU primal step up to
//! floating-point tolerance: for a given stamped system it solves the same
//! 6x6 system with LDL^T and applies the same delta update
//! (`position += dx_lin`, `orientation = quat_add_vec3(orientation, dx_ang)`).

use crate::maths::{Mat3, Quat, Vec3};
use crate::solver::BodySystem;
use futures::executor::block_on;
use std::sync::mpsc;
use wgpu::*;

/// Number of `vec4` slots each body's stamped system occupies in the input
/// buffer. See the layout documented on [`WGSL`].
const SLOTS_PER_BODY: u32 = 14;
/// Number of `vec4` slots each body's result occupies in the output buffer.
const OUT_SLOTS_PER_BODY: u32 = 2;
/// Bytes per `vec4<f32>`.
const BYTES_PER_VEC4: u32 = 16;

/// The compute shader for the GPU primal step.
///
/// Each body is processed by one workgroup (workgroup size `1x1x1`). The input
/// buffer holds, for body `i`, `SLOTS_PER_BODY` (14) consecutive `vec4` slots:
///
/// ```text
///   0:    (mass, 0, 0, 0)
///   1:    position       (x, y, z, 0)
///   2:    orientation    (x, y, z, w)
///   3-5:  lhs_lin rows   (row 0, row 1, row 2; each (m0, m1, m2, 0))
///   6-8:  lhs_ang rows
///   9-11: lhs_cross rows
///   12:   rhs_lin        (x, y, z, 0)
///   13:   rhs_ang        (x, y, z, 0)
/// ```
///
/// The output buffer holds, for body `i`, `OUT_SLOTS_PER_BODY` (2) consecutive
/// `vec4` slots:
///
/// ```text
///   2i:   new position    (x, y, z, 0)
///   2i+1: new orientation (x, y, z, w)
/// ```
const WGSL: &str = r#"
// Hamilton quaternion product, matching glam's `Quat::mul` (same term order).
fn quat_mul(p: vec4<f32>, q: vec4<f32>) -> vec4<f32> {
    let w = p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z;
    let x = p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y;
    let y = p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x;
    let z = p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w;
    return vec4<f32>(x, y, z, w);
}

@group(0) @binding(0)
// Note: naga 30's WGSL parser uses `read`/`write`/`read_write` (not the spec's
// `read_only`).
var<storage, read> systems: array<vec4<f32>>;
@group(0) @binding(1)
var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    let base = idx * 14;

    let mass = systems[base].x;
    let position = systems[base + 1].xyz;
    let orientation = systems[base + 2];

    // Static / kinematic bodies get no update (copy state through unchanged).
    // (WGSL forbids assigning to swizzles, so write whole vec4 elements.)
    if (mass <= 0.0) {
        out[idx * 2] = vec4<f32>(position.x, position.y, position.z, 0.0);
        out[idx * 2 + 1] = orientation;
        return;
    }

    // Extract the lower triangle of lhs_lin / lhs_ang and the full lhs_cross.
    let a11 = systems[base + 3].x;
    let a21 = systems[base + 4].x;
    let a22 = systems[base + 4].y;
    let a31 = systems[base + 5].x;
    let a32 = systems[base + 5].y;
    let a33 = systems[base + 5].z;
    let a41 = systems[base + 9].x;
    let a42 = systems[base + 9].y;
    let a43 = systems[base + 9].z;
    let a44 = systems[base + 6].x;
    let a51 = systems[base + 10].x;
    let a52 = systems[base + 10].y;
    let a53 = systems[base + 10].z;
    let a54 = systems[base + 7].x;
    let a55 = systems[base + 7].y;
    let a61 = systems[base + 11].x;
    let a62 = systems[base + 11].y;
    let a63 = systems[base + 11].z;
    let a64 = systems[base + 8].x;
    let a65 = systems[base + 8].y;
    let a66 = systems[base + 8].z;

    // The right-hand side is negated (matches the CPU: solve(..., -rhs_lin, -rhs_ang)).
    let b_lin = -systems[base + 12].xyz;
    let b_ang = -systems[base + 13].xyz;

    // Step 1: LDL^T decomposition (mirrors maths::solve exactly).
    let l21 = a21 / a11;
    let l31 = a31 / a11;
    let l41 = a41 / a11;
    let l51 = a51 / a11;
    let l61 = a61 / a11;
    let d1 = a11;
    let d2 = a22 - l21 * l21 * d1;
    let l32 = (a32 - l21 * l31 * d1) / d2;
    let l42 = (a42 - l21 * l41 * d1) / d2;
    let l52 = (a52 - l21 * l51 * d1) / d2;
    let l62 = (a62 - l21 * l61 * d1) / d2;
    let d3 = a33 - (l31 * l31 * d1 + l32 * l32 * d2);
    let l43 = (a43 - l31 * l41 * d1 - l32 * l42 * d2) / d3;
    let l53 = (a53 - l31 * l51 * d1 - l32 * l52 * d2) / d3;
    let l63 = (a63 - l31 * l61 * d1 - l32 * l62 * d2) / d3;
    let d4 = a44 - (l41 * l41 * d1 + l42 * l42 * d2 + l43 * l43 * d3);
    let l54 = (a54 - l41 * l51 * d1 - l42 * l52 * d2 - l43 * l53 * d3) / d4;
    let l64 = (a64 - l41 * l61 * d1 - l42 * l62 * d2 - l43 * l63 * d3) / d4;
    let d5 = a55 - (l51 * l51 * d1 + l52 * l52 * d2 + l53 * l53 * d3 + l54 * l54 * d4);
    let l65 = (a65 - l51 * l61 * d1 - l52 * l62 * d2 - l53 * l63 * d3 - l54 * l64 * d4) / d5;
    let d6 = a66 - (l61 * l61 * d1 + l62 * l62 * d2 + l63 * l63 * d3 + l64 * l64 * d4 + l65 * l65 * d5);

    // Step 2: forward substitution: L y = b.
    let y1 = b_lin.x;
    let y2 = b_lin.y - l21 * y1;
    let y3 = b_lin.z - l31 * y1 - l32 * y2;
    let y4 = b_ang.x - l41 * y1 - l42 * y2 - l43 * y3;
    let y5 = b_ang.y - l51 * y1 - l52 * y2 - l53 * y3 - l54 * y4;
    let y6 = b_ang.z - l61 * y1 - l62 * y2 - l63 * y3 - l64 * y4 - l65 * y5;

    // Step 3: diagonal solve: D z = y.
    let z1 = y1 / d1;
    let z2 = y2 / d2;
    let z3 = y3 / d3;
    let z4 = y4 / d4;
    let z5 = y5 / d5;
    let z6 = y6 / d6;

    // Step 4: backward substitution: L^T x = z.
    let x_ang_2 = z6;
    let x_ang_1 = z5 - l65 * x_ang_2;
    let x_ang_0 = z4 - l54 * x_ang_1 - l64 * x_ang_2;
    let x_lin_2 = z3 - l43 * x_ang_0 - l53 * x_ang_1 - l63 * x_ang_2;
    let x_lin_1 = z2 - l32 * x_lin_2 - l42 * x_ang_0 - l52 * x_ang_1 - l62 * x_ang_2;
    let x_lin_0 = z1 - l21 * x_lin_1 - l31 * x_lin_2 - l41 * x_ang_0 - l51 * x_ang_1 - l61 * x_ang_2;

    // Apply the delta (Eq. 4): position += dx_lin,
    // orientation = quat_add_vec3(orientation, dx_ang).
    let dx_lin = vec3<f32>(x_lin_0, x_lin_1, x_lin_2);
    let dx_ang = vec3<f32>(x_ang_0, x_ang_1, x_ang_2);
    let q = vec4<f32>(dx_ang.x, dx_ang.y, dx_ang.z, 0.0);
    let new_orientation = normalize(orientation + quat_mul(q, orientation) * 0.5);
    let new_position = position + dx_lin;

    out[idx * 2] = vec4<f32>(new_position.x, new_position.y, new_position.z, 0.0);
    out[idx * 2 + 1] = new_orientation;
}
"#;

/// A GPU backend that runs the primal solve + delta application for all
/// bodies in parallel.
///
/// It is created from the first available Vulkan adapter. The expensive
/// per-body 6x6 LDL^T solve and the delta application run on the GPU; the
/// force stamping (which builds the [`BodySystem`]s) runs on the CPU.
pub struct Gpu {
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    bg_layout: BindGroupLayout,
}

impl Gpu {
    /// Create a GPU backend using the first available Vulkan adapter.
    ///
    /// Returns an error if no Vulkan adapter is available, or if a device
    /// cannot be requested from it (e.g. no working Vulkan driver).
    pub fn new() -> Result<Self, String> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::VULKAN,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapters = block_on(instance.enumerate_adapters(Backends::VULKAN));
        let adapter = adapters
            .into_iter()
            .next()
            .ok_or_else(|| "no Vulkan adapter available".to_string())?;
        let (device, queue) = block_on(adapter.request_device(&DeviceDescriptor::default()))
            .map_err(|e| format!("failed to request device: {e}"))?;

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("avbd-gpu-primal"),
            source: ShaderSource::Wgsl(WGSL.into()),
        });

        let bg_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("avbd-gpu-primal-bg-layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("avbd-gpu-primal-pl"),
            bind_group_layouts: &[Some(&bg_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("avbd-gpu-primal-pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bg_layout,
        })
    }

    /// Run the primal step (solve + delta application) for all bodies in
    /// parallel on the GPU.
    ///
    /// `systems` is the per-body stamped linear system, in body order (see
    /// [`crate::solver::Solver::stamp_body_systems`]). Returns the updated
    /// (position, orientation) of each body after the solve and delta
    /// application, in body order. Static bodies (mass <= 0) are returned
    /// unchanged.
    pub fn primal_step(&self, systems: &[BodySystem]) -> Vec<(Vec3, Quat)> {
        let n = systems.len();
        if n == 0 {
            return Vec::new();
        }
        let out_bytes = n as u64 * OUT_SLOTS_PER_BODY as u64 * BYTES_PER_VEC4 as u64;

        // Build the input buffer contents (14 vec4 per body).
        let mut data: Vec<f32> = Vec::with_capacity(n * SLOTS_PER_BODY as usize * 4);
        for s in systems {
            data.extend_from_slice(&[s.mass, 0.0, 0.0, 0.0]);
            data.extend_from_slice(&[s.position.x, s.position.y, s.position.z, 0.0]);
            data.extend_from_slice(&[
                s.orientation.x,
                s.orientation.y,
                s.orientation.z,
                s.orientation.w,
            ]);
            push_mat3(&mut data, &s.lhs_lin);
            push_mat3(&mut data, &s.lhs_ang);
            push_mat3(&mut data, &s.lhs_cross);
            data.extend_from_slice(&[s.rhs_lin.x, s.rhs_lin.y, s.rhs_lin.z, 0.0]);
            data.extend_from_slice(&[s.rhs_ang.x, s.rhs_ang.y, s.rhs_ang.z, 0.0]);
        }
        let bytes: Vec<u8> = data.into_iter().flat_map(|f| f.to_le_bytes()).collect();

        let input = self.device.create_buffer(&BufferDescriptor {
            label: Some("avbd-gpu-primal-input"),
            size: bytes.len() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&input, 0, &bytes);

        let out = self.device.create_buffer(&BufferDescriptor {
            label: Some("avbd-gpu-primal-out"),
            size: out_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("avbd-gpu-primal-staging"),
            size: out_bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("avbd-gpu-primal-bg"),
            layout: &self.bg_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer(input.as_entire_buffer_binding()),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer(out.as_entire_buffer_binding()),
                },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("avbd-gpu-primal-encoder"),
        });
        {
            let mut cp = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("avbd-gpu-primal-cp"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(n as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, Some(out_bytes));
        let cb = encoder.finish();
        self.queue.submit([cb]);

        // Block until the dispatch + copy has completed.
        self.device.poll(PollType::wait_indefinitely()).unwrap();

        // Read the output buffer back (the map callback only fires after a poll).
        let (mtx, mrx) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        staging.map_async(MapMode::Read, 0..out_bytes, move |res| {
            mtx.send(res).ok();
        });
        self.device.poll(PollType::wait_indefinitely()).unwrap();
        mrx.recv().unwrap().unwrap();

        let view = staging.get_mapped_range(0..out_bytes).unwrap();
        let src: &[u8] = &view;

        let mut result: Vec<(Vec3, Quat)> = Vec::with_capacity(n);
        let mut off = 0;
        for _ in 0..n {
            let position = Vec3::new(
                f32::from_le_bytes(src[off..off + 4].try_into().unwrap()),
                f32::from_le_bytes(src[off + 4..off + 8].try_into().unwrap()),
                f32::from_le_bytes(src[off + 8..off + 12].try_into().unwrap()),
            );
            off += 16;
            let orientation = Quat::from_xyzw(
                f32::from_le_bytes(src[off..off + 4].try_into().unwrap()),
                f32::from_le_bytes(src[off + 4..off + 8].try_into().unwrap()),
                f32::from_le_bytes(src[off + 8..off + 12].try_into().unwrap()),
                f32::from_le_bytes(src[off + 12..off + 16].try_into().unwrap()),
            );
            off += 16;
            result.push((position, orientation));
        }
        result
    }
}

/// Append a 3x3 matrix (row-major, one `vec4` per row, padded with 0) to
/// `data`, matching the input-buffer layout documented on [`WGSL`].
fn push_mat3(data: &mut Vec<f32>, m: &Mat3) {
    for r in 0..3 {
        let row = m.row(r);
        data.push(row[0]);
        data.push(row[1]);
        data.push(row[2]);
        data.push(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::force::Force;
    use crate::forces::spring::Spring;
    use crate::maths::solve;
    use crate::solver::Solver;

    /// Build a small scene: a static ground, three stacked dynamic boxes linked
    /// by springs, and one free-floating box. This exercises the cross terms
    /// (springs), the static-body skip path (ground), and a non-trivial body
    /// count for the parallel dispatch.
    fn build_scene() -> (Vec<RigidBody>, Vec<Box<dyn Force>>) {
        // A static ground (density 0 -> mass 0) far from the dynamic stack.
        let ground = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 0.0, 0.5, Vec3::new(10.0, 1.0, 10.0), Vec3::ZERO);
        let mut bodies = vec![ground];
        // Three stacked dynamic boxes (mass 1 each), 1.5 apart vertically.
        for i in 1..4 {
            bodies.push(RigidBody::new(
                Vec3::new(1.0, 1.0, 1.0),
                1.0,
                0.5,
                Vec3::new(0.0, i as f32 * 1.5 + 1.0, 0.0),
                Vec3::ZERO,
            ));
        }
        // A free-floating box to exercise an isolated (single-body) system.
        bodies.push(RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::new(5.0, 5.0, 5.0),
            Vec3::ZERO,
        ));
        let mut forces: Vec<Box<dyn Force>> = Vec::new();
        // Rest length 1.0 against the 1.5 m spacing: the springs are stretched,
        // so they contribute a non-zero force and Hessian (exercises the
        // cross terms), not just the inertial correction.
        forces.push(Box::new(Spring::new(
            &bodies, 1, 2, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0,
        )));
        forces.push(Box::new(Spring::new(
            &bodies, 2, 3, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0,
        )));
        (bodies, forces)
    }

    /// Set up the inertial positions so the primal right-hand side is
    /// non-trivial (mirrors [`crate::solver`]'s `compute_inertial_position`).
    fn setup_inertial(solver: &mut Solver) {
        let dt = solver.dt;
        let gravity = solver.gravity;
        for body in solver.bodies.iter_mut() {
            if body.mass > 0.0 {
                body.velocity = Vec3::new(0.5, -0.3, 0.2);
                body.angular_velocity = Vec3::new(0.1, -0.1, 0.05);
                body.inertial_lin =
                    body.position + body.velocity * dt + Vec3::new(0.0, gravity, 0.0) * (dt * dt);
                // quat_add_vec3(orientation, angular_velocity * dt), inlined.
                let q = Quat::from_xyzw(
                    body.angular_velocity.x * dt,
                    body.angular_velocity.y * dt,
                    body.angular_velocity.z * dt,
                    0.0,
                );
                body.inertial_ang = (body.orientation + q * body.orientation * 0.5).normalize();
            }
        }
    }

    /// The CPU per-body primal result: solve the stamped system and apply the
    /// delta (the exact computation the CPU solver performs in the primal loop).
    fn cpu_delta(
        system: &BodySystem,
    ) -> (Vec3, Quat) {
        if system.mass <= 0.0 {
            return (system.position, system.orientation);
        }
        let (dx_lin, dx_ang) = solve(
            system.lhs_lin,
            system.lhs_ang,
            system.lhs_cross,
            -system.rhs_lin,
            -system.rhs_ang,
        );
        let position = system.position + dx_lin;
        let q = Quat::from_xyzw(dx_ang.x, dx_ang.y, dx_ang.z, 0.0);
        let orientation = (system.orientation + q * system.orientation * 0.5).normalize();
        (position, orientation)
    }

    /// The GPU primal step (solve + delta application) must match the CPU
    /// primal step for the same stamped systems.
    #[test]
    fn gpu_primal_step_matches_cpu() {
        let (bodies, forces) = build_scene();
        let mut solver = Solver::new(bodies, forces);
        // Initialize the forces so they carry their cached state.
        for force in solver.forces.iter_mut() {
            force.initialize(&solver.params, &solver.bodies);
        }
        setup_inertial(&mut solver);

        // Stamp the per-body systems (the shared CPU/GPU input).
        let systems = solver.stamp_body_systems();

        // Create the GPU (skip the test if no Vulkan device is available).
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("Skipping GPU test: {e}");
                return;
            }
        };

        // Run the GPU primal step.
        let gpu_states = gpu.primal_step(&systems);
        assert_eq!(gpu_states.len(), systems.len());

        // Compare against the CPU per-body result, and check finiteness.
        let mut max_pos_diff = 0.0f32;
        let mut max_ang_diff = 0.0f32;
        let mut max_delta = 0.0f32;
        for (i, system) in systems.iter().enumerate() {
            let (cpu_pos, cpu_orient) = cpu_delta(system);
            let (gpu_pos, gpu_orient) = gpu_states[i];

            // Both must be finite (no GPU blowup).
            assert!(gpu_pos.is_finite(), "GPU position non-finite for body {i}");
            assert!(gpu_orient.is_finite(), "GPU orientation non-finite for body {i}");

            max_pos_diff = f32::max(max_pos_diff, (cpu_pos - gpu_pos).length());
            max_ang_diff = f32::max(max_ang_diff, (cpu_orient - gpu_orient).length());

            // The delta should be non-trivial for the dynamic bodies (guards
            // against the test passing vacuously on zero systems).
            if system.mass > 0.0 {
                let d = (cpu_pos - system.position).length();
                max_delta = f32::max(max_delta, d);
            }
        }

        // The GPU must match the CPU to floating-point tolerance.
        assert!(max_pos_diff < 1e-5, "max position difference = {max_pos_diff}");
        assert!(max_ang_diff < 1e-5, "max orientation difference = {max_ang_diff}");

        // Confirm the solve produced a real (non-zero) update.
        assert!(max_delta > 1e-6, "deltas are all zero; test is not exercising the solve");
    }

    /// The GPU primal step must leave static bodies (mass <= 0) unchanged.
    #[test]
    fn gpu_primal_step_leaves_static_bodies_unchanged() {
        let (bodies, forces) = build_scene();
        let mut solver = Solver::new(bodies, forces);
        for force in solver.forces.iter_mut() {
            force.initialize(&solver.params, &solver.bodies);
        }
        setup_inertial(&mut solver);

        let systems = solver.stamp_body_systems();
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("Skipping GPU test: {e}");
                return;
            }
        };

        let gpu_states = gpu.primal_step(&systems);

        // The ground (body 0) is static: it must be returned exactly unchanged.
        let (ground_pos, ground_orient) = gpu_states[0];
        assert!(
            (ground_pos - systems[0].position).length() < 1e-9,
            "static body position changed"
        );
        assert!(
            (ground_orient - systems[0].orientation).length() < 1e-9,
            "static body orientation changed"
        );
    }
}
