use cad_values::Vec3;

use super::*;

/// The GPU, or `None` with a note when the machine has no adapter (CI runners without a GPU),
/// unless a GPU is required ([`test_env`]). A device that cannot build the pipeline fails the
/// test: that is a shader the device rejects (as D3D12's FXC once did), not a missing GPU.
fn gpu() -> Option<TessGpu> {
    match TessGpu::headless(test_env::policy()) {
        Ok(g) => {
            eprintln!("GPU: {}", g.adapter_name());
            Some(g)
        }
        Err(e @ GpuError::Pipeline(_)) => panic!("{e}"),
        Err(e) => {
            test_env::skip_unless_required(test_env::required(), &e);
            None
        }
    }
}

fn ok<T, E: std::fmt::Debug>(r: std::result::Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}

/// Several scopes catch errors: running out of memory is reported in preference to the validation
/// errors a refused buffer causes (#4791), and `buffer_init` pads like `create_buffer_init`.
#[test]
fn out_of_memory_is_reported_before_secondary_validation_errors() {
    let validation = || wgpu::Error::Validation { source: "invalid buffer".into(), description: "invalid buffer".into() };
    let oom = || wgpu::Error::OutOfMemory { source: "refused".into() };
    let picked = preferred_error([validation(), oom()]).map(|e| describe_error(&e));
    assert_eq!(picked.as_deref(), Some("GPU out of memory"));
    let picked = preferred_error([validation()]).map(|e| describe_error(&e));
    assert!(picked.is_some_and(|m| m.contains("invalid buffer")));
    assert!(preferred_error([]).is_none());
    let Ok((_, device, _)) = open_headless(test_env::policy()) else { return };
    let buffer = buffer_init(&device, "test", &[1, 2, 3], wgpu::BufferUsages::VERTEX);
    assert_eq!(buffer.map(|b| b.size()).map_err(|e| e.to_string()), Ok(wgpu::COPY_BUFFER_ALIGNMENT));
}

/// Error scopes an early return drops pop last-pushed first, as wgpu requires: a buffer the
/// device refused between the push and the pop (the GPU cull's `?`) panicked wgpu with
/// "Mismatched pop_error_scope" and failed a save (#24983).
#[test]
fn error_scopes_dropped_by_an_early_return_pop_in_order() {
    let Ok((_, device, _)) = open_headless(test_env::policy()) else { return };
    let caller = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let refused = || -> Option<wgpu::Buffer> {
        let _scopes = error_scopes(&device);
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE;
        drop(device.create_buffer(&wgpu::BufferDescriptor { label: Some("refused"), size: 16, usage, mapped_at_creation: false }));
        None
    };
    assert!(refused().is_none());
    let error = popped(caller.pop());
    assert!(error.is_none(), "the dropped scopes keep the error from the caller's: {error:?}");
}

/// [`buffer_write`]'s buffer holds what it was given, padded with zeros to whole words as
/// [`buffer_init`]'s is, in the command buffers submitted after it.
#[test]
fn a_buffer_written_through_the_queue_holds_its_contents_padded() {
    let Ok((_, device, queue)) = open_headless(test_env::policy()) else { return };
    for contents in [&[][..], &[7][..], &[1, 2, 3, 4][..], &[1, 2, 3, 4, 5, 6][..]] {
        let buffer = ok(buffer_write(&device, &queue, "test", contents, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC));
        let mut want = contents.to_vec();
        want.resize(contents.len().div_ceil(4).max(1) * 4, 0);
        assert_eq!(buffer.size(), want.len() as u64);
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &read, 0, buffer.size());
        queue.submit([encoder.finish()]);
        read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert_eq!(ok(read.slice(..).get_mapped_range()).to_vec(), want, "{contents:?}");
    }
}

/// A buffer the device does not make is an error, as [`buffer_init`]'s is, whatever it was to hold:
/// the scene upload then keeps the previous picture.
#[test]
fn a_buffer_the_device_refuses_is_an_error_when_written() {
    let Ok((_, device, queue)) = open_headless(test_env::policy()) else { return };
    let limit = device.limits().max_buffer_size;
    // Only where asking for too much takes little memory here.
    let Some(size) = usize::try_from(limit).ok().filter(|l| *l <= 512 << 20).and_then(|l| l.checked_add(4)) else { return };
    let contents = vec![0; size];
    assert!(buffer_write(&device, &queue, "test", &contents, wgpu::BufferUsages::VERTEX).is_err());
    // The device goes on making buffers.
    assert!(buffer_write(&device, &queue, "test", &[1, 2, 3, 4], wgpu::BufferUsages::VERTEX).is_ok());
}

#[test]
fn the_hlsl_for_fxc_has_no_arrays_fxc_must_unroll_loops_for() {
    use naga::back::hlsl;
    let module = ok(naga::front::wgsl::parse_str(SHADER));
    let info = ok(naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default()).validate(&module));
    let options = hlsl::Options {
        shader_model: hlsl::ShaderModel::V5_1,
        force_loop_bounding: true,
        restrict_indexing: true,
        fake_missing_bindings: true,
        ..Default::default()
    };
    let pipeline = hlsl::PipelineOptions::default();
    let mut out = String::new();
    ok(hlsl::Writer::new(&mut out, &options, &pipeline).write(&module, &info, None));
    assert!(out.contains("void main("), "{out}");
    // Struct members that are arrays: `float n0_[8];` inside a `struct ... { };`.
    let mut in_struct = false;
    for line in out.lines() {
        let l = line.trim();
        if l.starts_with("struct ") && !l.ends_with(';') {
            in_struct = true;
        } else if l.starts_with("};") {
            in_struct = false;
        } else if in_struct {
            assert!(!l.contains('['), "an array inside a struct: {l}");
        }
        assert!(!l.contains("]["), "a two-dimensional array: {l}");
    }
}

/// A display plan as a kernel other than solidcore could give one: owned surfaces read through
/// [`DisplayPlan`], so these tests need no kernel crate.
#[derive(Clone, Debug, Default)]
struct Plan {
    surfaces: Vec<Surface>,
    faces: Vec<FacePlan>,
}

/// An owned surface of a [`Plan`].
#[derive(Clone, Debug)]
enum Surface {
    Plane { origin: Vec3, du: Vec3, dv: Vec3 },
    Nurbs { degree: [usize; 2], knots: [Vec<f64>; 2], count: [usize; 2], ctrl: Vec<[f64; 4]> },
}

impl Surface {
    /// The unit square of the XY plane.
    fn xy() -> Surface {
        Surface::Plane { origin: Vec3::ZERO, du: Vec3::X, dv: Vec3::Y }
    }
}

impl DisplayPlan for Plan {
    fn surface_count(&self) -> usize {
        self.surfaces.len()
    }
    fn surface(&self, i: usize) -> Option<PlanSurface<'_>> {
        Some(match self.surfaces.get(i)? {
            Surface::Plane { origin, du, dv } => PlanSurface::Plane { origin: *origin, du: *du, dv: *dv },
            Surface::Nurbs { degree, knots, count, ctrl } => {
                PlanSurface::Nurbs { degree: *degree, knots: [&knots[0], &knots[1]], count: *count, ctrl, closed: [false, false], flat: None }
            }
        })
    }
    fn faces(&self) -> &[FacePlan] {
        &self.faces
    }
    fn edges(&self) -> &[Vec<Vec3>] {
        &[]
    }
    fn edge_faces(&self) -> &[Vec<u32>] {
        &[]
    }
}

fn check_empty_tessellation(gpu: &TessGpu, plan: &Plan) {
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let evaluated = ok(gpu.evaluate(plan));
    assert!(evaluated.positions.is_empty());
    assert!(evaluated.normals.is_empty());
    assert!(evaluated.triangles.is_empty());

    let mesh = ok(gpu.prepare(plan));
    assert_eq!(mesh.vertex_count, 0);
    assert_eq!(mesh.index_count, 0);
    assert!(mesh._inputs[1].size() >= std::mem::size_of::<[u32; SURFACE_WORDS]>() as u64);
    assert!(mesh._inputs[2].size() >= std::mem::size_of::<f32>() as u64);
    assert!(mesh.parameters.size() >= std::mem::size_of::<[u32; VERTEX_WORDS]>() as u64);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    gpu.record(&mut encoder, &mesh);
    gpu.queue.submit([encoder.finish()]);
    ok(gpu.device.poll(wgpu::PollType::wait_indefinitely()));
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");
}

#[test]
fn tessellation_without_vertices_does_not_dispatch() {
    let Some(gpu) = gpu() else { return };
    let plan = Plan { surfaces: vec![Surface::xy()], faces: vec![FacePlan { surface: Some(0), ..Default::default() }] };
    check_empty_tessellation(&gpu, &plan);
}

#[test]
fn tessellation_without_surfaces_does_not_dispatch() {
    let Some(gpu) = gpu() else { return };
    check_empty_tessellation(&gpu, &Plan::default());
}

#[test]
fn a_regular_nurbs_patch_keeps_its_normal_with_nearly_parallel_tangents() {
    let Some(gpu) = gpu() else { return };
    let mut plan = Plan::default();
    for rise in [5e-7, 1e-24] {
        let surface = plan.surfaces.len() as u32;
        plan.surfaces.push(Surface::Nurbs {
            degree: [1, 1],
            knots: [vec![0.0, 0.0, 1.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]],
            count: [2, 2],
            ctrl: vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, rise, 1.0], [2.0, 0.0, rise, 1.0]],
        });
        plan.faces.push(FacePlan { face: surface, surface: Some(surface), uv: vec![[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]], ..Default::default() });
    }
    let mesh = ok(gpu.evaluate(&plan));
    assert_eq!(mesh.normals.len(), 6);
    for normal in mesh.normals {
        assert!(normal.x.abs() < 1e-5 && (normal.y + 1.0).abs() < 1e-5 && normal.z.abs() < 1e-5, "{normal:?}");
    }
}

#[test]
fn a_regular_boundary_normal_survives_large_inward_spacing() {
    let Some(gpu) = gpu() else { return };
    let mut plan = Plan::default();
    for offset in [0.0, 1e6] {
        let id = plan.surfaces.len() as u32;
        plan.surfaces.push(Surface::Nurbs {
            degree: [1, 1],
            knots: [vec![0.0, 0.0, 1.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]],
            count: [2, 2],
            ctrl: vec![[offset, 0.0, 0.0, 1.0], [offset + 1.0, 0.0, 0.0, 1.0], [offset, 1.0, 0.0, 1.0], [offset + 1.0, 1.0, 1e6, 1.0]],
        });
        plan.faces.push(FacePlan { face: id, surface: Some(id), uv: vec![[0.0, 0.0]], ..Default::default() });
    }
    let mesh = ok(gpu.evaluate(&plan));
    assert_eq!(mesh.normals.len(), 2);
    for normal in mesh.normals {
        assert!(normal.x.abs() < 1e-6 && normal.y.abs() < 1e-6 && (normal.z - 1.0).abs() < 1e-6, "{normal:?}");
    }
}

#[test]
fn plan_validation_matches_the_packing_refusals() {
    let plan = Plan { surfaces: vec![Surface::xy()], faces: vec![FacePlan { face: 7, surface: Some(0), ..Default::default() }] };
    assert!(validate_plan(&plan).is_ok());
    assert!(PackedPlans::of(&[&plan]).is_ok());
    for reason in ["pole", "fixed", "missing surface"] {
        let mut refused = plan.clone();
        let face = &mut refused.faces[0];
        match reason {
            "pole" => face.poles.push(cad_mesh::PoleNode { node: 0, rule: cad_mesh::PoleRule::Averaged }),
            "fixed" => face.surface = None,
            _ => face.surface = Some(1),
        }
        let check = validate_plan(&refused).unwrap_err();
        let packed = PackedPlans::of(&[&refused]).unwrap_err();
        assert_eq!(check.to_string(), packed.to_string(), "{reason}");
        match reason {
            "pole" => assert!(matches!(check, GpuError::PoleNodes { face: 7 })),
            "fixed" => assert!(matches!(check, GpuError::Unsupported(_))),
            _ => assert!(matches!(check, GpuError::Failed(_))),
        }
    }
}

/// The window device's request (`window_device_request`) on top of egui-wgpu's stock one: an
/// adapter that meets the stock limits gets them unchanged, the request never asks for more than
/// the adapter offers, and the device opens with it.
#[test]
fn the_window_device_request_fits_the_adapter_and_opens() {
    let Ok((adapter, _, _)) = open_headless(test_env::policy()) else { return };
    let offered = adapter.limits();
    // egui-wgpu 0.37's own default request for this adapter.
    let base_limits =
        if adapter.get_info().backend == wgpu::Backend::Gl { wgpu::Limits::downlevel_webgl2_defaults() } else { wgpu::Limits::default() };
    let stock = wgpu::Limits { max_texture_dimension_2d: 8192, ..base_limits };
    let base = wgpu::DeviceDescriptor { label: Some("egui wgpu device"), required_limits: stock.clone(), ..Default::default() };
    let request = window_device_request(&adapter, base);
    assert!(request.required_limits.check_limits(&offered), "asks for no more than the adapter offers");
    if stock.check_limits(&offered) {
        assert_eq!(request.required_limits, stock, "an adapter that meets the stock limits gets them as they are");
    }
    assert_eq!(
        request.required_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES),
        adapter.features().contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    );
    assert_eq!(request.required_features.contains(FLOAT_DEPTH_STENCIL), adapter.features().contains(FLOAT_DEPTH_STENCIL));
    let (device, _) = ok(pollster::block_on(adapter.request_device(&request)));
    if adapter.features().contains(FLOAT_DEPTH_STENCIL) {
        let depth = depth_format(&device, true);
        assert_eq!(depth, wgpu::TextureFormat::Depth32FloatStencil8);
        assert!(view::reversed_depth(Some(depth)));
    }
}

/// The curvature map's per-pixel evaluation (`view/exact.wgsl`) gives the exact curvature (the
/// kernel's `EvalSurface::curvature`: the largest principal one in magnitude, from the
/// fundamental forms), here from an f64 point evaluation by the Cox–de Boor recursion and central
/// differences, on a rational, doubly curved patch far from the origin (a ship's stern, 200 m
/// along): the control points taken relative to their window keep f32's digits.
#[test]
fn the_curvature_map_evaluates_the_surface_as_the_cpu_does() {
    let Some(gpu) = gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);
    if device.limits().max_storage_buffers_per_shader_stage < 4 {
        eprintln!("skipping: no storage buffers");
        return;
    }
    // Degree 3 × 2, 5 × 4 control points, weights off 1, a dome with a crease-free ridge.
    let (nu, nv) = (5usize, 4usize);
    let origin = [200_000.0, 50_000.0, 10_000.0];
    let mut ctrl = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            let (x, y) = (i as f64 * 3000.0, j as f64 * 2500.0);
            let z = 900.0 * ((i as f64 - 2.0).powi(2) * 0.4 + (j as f64 - 1.5).powi(2) * 0.7) + 250.0 * (i * j) as f64;
            let w = 1.0 + 0.15 * ((i + 2 * j) % 3) as f64;
            ctrl.push([(x + origin[0]) * w, (y + origin[1]) * w, (z + origin[2]) * w, w]);
        }
    }
    let knots_u = vec![0.0, 0.0, 0.0, 0.0, 4000.0, 9000.0, 9000.0, 9000.0, 9000.0];
    let knots_v = vec![0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0];
    let point = |u: f64, v: f64| nurbs_point([3, 2], [&knots_u, &knots_v], [nu, nv], &ctrl, u, v);
    let surface = cad_mesh::plan::Surface::Nurbs {
        degree: [3, 2],
        knots: [knots_u.clone(), knots_v.clone()],
        count: [nu, nv],
        ctrl: ctrl.clone(),
        closed: [false, false],
        flat: None,
    };
    let plan = cad_mesh::plan::TessPlan { surfaces: vec![surface], ..Default::default() };
    let packed = ok(pack(&[&plan]));
    let mut q: Vec<[f32; 2]> = Vec::new();
    for a in 0..9 {
        for b in 0..9 {
            q.push([9000.0 * (a as f32 + 0.5) / 9.0, (b as f32 + 0.5) / 9.0]);
        }
    }
    let source = format!(
        "{}\n{}\n{}\n{}",
        crate::view::SHADER,
        crate::pbr::SOURCE,
        crate::view::EXACT_SHADER,
        "@group(3) @binding(2) var<storage, read> ex_q: array<vec2<f32>>;
@group(3) @binding(3) var<storage, read_write> ex_k: array<f32>;
@compute @workgroup_size(1)
fn ex_test(@builtin(global_invocation_id) g: vec3<u32>) { ex_k[g.x] = ex_curvature(ex_q[g.x], 0u); }"
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("ex_test"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = |v: Vec<u32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    use wgpu::util::DeviceExt;
    let storage = |contents: Vec<u8>, usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &contents, usage });
    let surfaces = storage(bytes(packed.surfaces.clone()), wgpu::BufferUsages::STORAGE);
    let data = storage(bytes(packed.data.iter().map(|x| x.to_bits()).collect()), wgpu::BufferUsages::STORAGE);
    let params = storage(bytes(q.iter().flat_map(|p| [p[0].to_bits(), p[1].to_bits()]).collect()), wgpu::BufferUsages::STORAGE);
    let size = (q.len() * 4) as u64;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(3),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: surfaces.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: data.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
        ],
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(3, &bind, &[]);
        pass.dispatch_workgroups(q.len() as u32, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([enc.finish()]);
    read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    ok(device.poll(wgpu::PollType::wait_indefinitely()));
    let got: Vec<f32> = ok(read.slice(..).get_mapped_range()).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let mut worst = 0.0f64;
    for (p, k) in q.iter().zip(&got) {
        let want = curvature(&point, f64::from(p[0]), f64::from(p[1]), [1.0, 1e-3]);
        assert!(want > 0.0, "a doubly curved patch: {want} at {p:?}");
        let err = (f64::from(*k) - want).abs() / want;
        worst = worst.max(err);
        assert!(err < 1e-3, "GPU {k} against CPU {want} at {p:?}");
    }
    eprintln!("worst relative difference {worst:.2e}");
}

/// A rational tensor B-spline's point at `(u, v)` (control point `(i, j)` is `ctrl[j·count[0] + i]`,
/// homogeneous), by the Cox–de Boor recursion.
fn nurbs_point(degree: [usize; 2], knots: [&[f64]; 2], count: [usize; 2], ctrl: &[[f64; 4]], u: f64, v: f64) -> [f64; 3] {
    fn basis(knots: &[f64], p: usize, i: usize, t: f64) -> f64 {
        if p == 0 {
            return if knots[i] <= t && t < knots[i + 1] { 1.0 } else { 0.0 };
        }
        let ratio = |a: f64, b: f64| if b == 0.0 { 0.0 } else { a / b };
        ratio(t - knots[i], knots[i + p] - knots[i]) * basis(knots, p - 1, i, t)
            + ratio(knots[i + p + 1] - t, knots[i + p + 1] - knots[i + 1]) * basis(knots, p - 1, i + 1, t)
    }
    let mut h = [0.0; 4];
    for j in 0..count[1] {
        let bv = basis(knots[1], degree[1], j, v);
        for i in 0..count[0] {
            let w = basis(knots[0], degree[0], i, u) * bv;
            for (a, c) in h.iter_mut().zip(ctrl[j * count[0] + i]) {
                *a += w * c;
            }
        }
    }
    [h[0] / h[3], h[1] / h[3], h[2] / h[3]]
}

/// The largest principal curvature in magnitude at `(u, v)` from the fundamental forms, with the
/// partials by central differences of steps `step`.
fn curvature(point: &dyn Fn(f64, f64) -> [f64; 3], u: f64, v: f64, step: [f64; 2]) -> f64 {
    let [hu, hv] = step;
    let at = |du: f64, dv: f64| point(u + du * hu, v + dv * hv);
    let comb = |terms: &[(f64, [f64; 3])], scale: f64| {
        let mut out = [0.0; 3];
        for (k, p) in terms {
            for (o, x) in out.iter_mut().zip(p) {
                *o += k * x / scale;
            }
        }
        out
    };
    let c = at(0.0, 0.0);
    let su = comb(&[(1.0, at(1.0, 0.0)), (-1.0, at(-1.0, 0.0))], 2.0 * hu);
    let sv = comb(&[(1.0, at(0.0, 1.0)), (-1.0, at(0.0, -1.0))], 2.0 * hv);
    let suu = comb(&[(1.0, at(1.0, 0.0)), (-2.0, c), (1.0, at(-1.0, 0.0))], hu * hu);
    let svv = comb(&[(1.0, at(0.0, 1.0)), (-2.0, c), (1.0, at(0.0, -1.0))], hv * hv);
    let suv = comb(&[(1.0, at(1.0, 1.0)), (-1.0, at(1.0, -1.0)), (-1.0, at(-1.0, 1.0)), (1.0, at(-1.0, -1.0))], 4.0 * hu * hv);
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = [su[1] * sv[2] - su[2] * sv[1], su[2] * sv[0] - su[0] * sv[2], su[0] * sv[1] - su[1] * sv[0]];
    let len = dot(cross, cross).sqrt();
    let n = cross.map(|x| x / len);
    let (e, f, g) = (dot(su, su), dot(su, sv), dot(sv, sv));
    let (l, m, nn) = (dot(suu, n), dot(suv, n), dot(svv, n));
    let det = e * g - f * f;
    let gauss = (l * nn - m * m) / det;
    let mean = (e * nn - 2.0 * f * m + g * l) / (2.0 * det);
    mean.abs() + (mean * mean - gauss).max(0.0).sqrt()
}
