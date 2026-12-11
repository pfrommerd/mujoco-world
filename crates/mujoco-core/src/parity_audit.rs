use crate::{Assets, Model, State, StateMask, mjb_bundle::File, native, view::DataView};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::CStr,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant, SystemTime},
};

const UPSTREAM_COMMIT: &str = "4ed093a9f06b170bd1564942fa37e1bb907d93e3";
const MANIFEST: &str = include_str!("../tests/fixtures/parity/manifest.tsv");
const REPROS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/parity/repros");
const CHECKPOINTS: [usize; 4] = [0, 1, 10, 100];
const STAGES: [&str; 8] = [
    "native source",
    "Rust source",
    "metadata",
    "native MJB to Rust",
    "Rust MJB to native",
    "Rust source trajectory",
    "native MJB trajectory",
    "Rust MJB trajectory",
];

fn root(group: &str) -> PathBuf {
    let path = match group {
        "upstream" => PathBuf::from(env::var_os("MUJOCO_PARITY_UPSTREAM").unwrap()).join("model"),
        "release" => PathBuf::from(env::var_os("MUJOCO_PARITY_RELEASE").unwrap()),
        "repro" => REPROS.into(),
        _ => panic!("unknown parity group {group}"),
    };
    path.canonicalize()
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn files(root: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for item in fs::read_dir(root).unwrap() {
        let item = item.unwrap();
        let kind = item.file_type().unwrap();
        if kind.is_dir() {
            paths.extend(files(&item.path()));
        } else if kind.is_file() {
            paths.push(item.path());
        }
    }
    paths
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap()
        .components()
        .map(|component| component.as_os_str().to_str().unwrap())
        .collect::<Vec<_>>()
        .join("/")
}

fn pinned_models() -> PathBuf {
    let upstream = root("upstream");
    let commit = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&upstream)
        .output()
        .unwrap();
    assert!(commit.status.success());
    assert_eq!(
        String::from_utf8(commit.stdout).unwrap().trim(),
        UPSTREAM_COMMIT
    );
    let status = Command::new("git")
        .args(["status", "--porcelain", "--", "."])
        .current_dir(&upstream)
        .output()
        .unwrap();
    assert!(
        status.status.success() && status.stdout.is_empty(),
        "upstream model checkout has changes"
    );
    upstream
}

#[test]
#[ignore = "requires the pinned upstream model checkout and MuJoCo 4.0.1 library"]
fn compiled_model_layouts() {
    use crate::backends::native::Model as NativeModel;
    let upstream = pinned_models();
    let repros = root("repro");
    let release = env::var_os("MUJOCO_PARITY_RELEASE").map(|_| root("release"));
    let read_assets = |base: &Path, directory: &Path| {
        files(directory)
            .into_iter()
            .map(|path| (relative(base, &path), fs::read(path).unwrap()))
            .collect::<Assets>()
    };
    let upstream_assets = read_assets(&upstream, &upstream);
    let repro_assets = read_assets(&repros, &repros);
    macro_rules! check_advance {
        ($data:ident, $stage:expr, $phase:expr, $timestep:expr, $advance:expr) => {{
            use crate::WarningKind::{BadAcceleration, BadControl, BadPosition, BadVelocity};
            let stage = $stage;
            let phase = $phase;
            let expected_time = $data.time() + $timestep;
            let warnings = [BadPosition, BadVelocity, BadAcceleration, BadControl];
            let previous_counts = warnings.map(|kind| $data.warning(kind).count);
            ($advance).map_err(|error| format!("{stage} {phase}: {error}"))?;
            for (kind, previous) in warnings.into_iter().zip(previous_counts) {
                let warning = $data.warning(kind);
                if warning.count != previous {
                    return Err(format!(
                        "{} {phase}: {kind:?} warning at component {}",
                        stage, warning.last_info
                    ));
                }
            }
            let time = $data.time();
            if !time.is_finite() || (time - expected_time).abs() > 1e-12 {
                return Err(format!("{} {phase}: expected time {expected_time}, got {time}", stage));
            }
            let state = $data.state(StateMask::PHYSICS);
            let constraint_force = $data.qfrc_constraint();
            let rows = $data.efc_force().len();
            let diagnostics = $data.constraint_rows();
            if rows != $data.nefc() || diagnostics.len() != rows {
                return Err(format!(
                    "{stage} {phase}: inconsistent constraint row counts, nefc={}, forces={rows}, diagnostics={}",
                    $data.nefc(), diagnostics.len()
                ));
            }
            for (index, row) in diagnostics.iter().enumerate() {
                if [
                    row.position_error, row.velocity, row.reference_acceleration,
                    row.regularizer, row.inverse_regularizer, row.impedance, row.friction_loss,
                ].iter().any(|value| !value.is_finite()) {
                    return Err(format!("{stage} {phase}: nonfinite diagnostics for constraint row {index}"));
                }
                use crate::ConstraintSource::*;
                if let FrictionlessContact(id) | PyramidalContact(id) | EllipticContact(id) = row.source
                    && !$data.contact_row_range(id).is_some_and(|range| range.contains(&index))
                {
                    return Err(format!("{stage} {phase}: constraint row {index} is outside contact {id}'s rows"));
                }
            }
            for id in 0..$data.ncon() {
                if $data.contact(id).is_none() {
                    return Err(format!("{stage} {phase}: contact {id} is missing"));
                }
                if let Some(range) = $data.contact_row_range(id)
                    && (range.is_empty() || range.end > rows)
                {
                    return Err(format!("{stage} {phase}: contact {id} has out-of-range rows {range:?}"));
                }
                if $data.contact_force(id).iter().any(|value| !value.is_finite()) {
                    return Err(format!("{stage} {phase}: contact {id} has nonfinite force"));
                }
            }
            for (name, values) in [
                ("physics state", state.as_slice()),
                ("acceleration", $data.qacc()),
                ("activation derivatives", $data.act_dot()),
                ("fluid forces", $data.qfrc_fluid()),
                ("actuator forces", $data.actuator_force()),
                ("generalized constraint force", constraint_force.as_slice()),
                ("sensor outputs", $data.sensordata()),
                ("scalar constraint forces", $data.efc_force()),
            ] {
                if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                    return Err(format!("{} {phase}: nonfinite {name} at component {index}", stage));
                }
            }
        }};
    }
    macro_rules! check_step {
        ($model:expr, $layout:expr, $stage:literal) => {{
            let model = &$model;
            let mut data = model
                .make_data()
                .map_err(|error| format!("{}: {error}", $stage))?;
            let layout = $layout;
            for (component, expected) in [
                (State::Time, 1),
                (State::Position, layout.count("nq")),
                (State::Velocity, layout.count("nv")),
                (State::Activation, layout.count("na")),
                (State::History, layout.count("nhistory")),
                (State::Warmstart, layout.count("nv")),
                (State::Control, layout.count("nu")),
                (State::AppliedForce, layout.count("nv")),
                (State::AppliedBodyWrench, 6 * layout.count("nbody")),
                (State::EqualityActive, layout.count("neq")),
                (State::MocapPosition, 3 * layout.count("nmocap")),
                (State::MocapQuaternion, 4 * layout.count("nmocap")),
                (State::UserData, layout.count("nuserdata")),
                (State::Plugin, layout.count("npluginstate")),
                (State::Plastic, layout.count("nplastic")),
            ] {
                let actual = data.state_size(component);
                if actual != expected {
                    return Err(format!(
                        "{}: {component:?} state has {actual} entries, expected {expected}",
                        $stage
                    ));
                }
            }
            let actuators: Vec<_> = (0..)
                .map_while(|id| model.actuator_info(id).map(|actuator| (id, actuator)))
                .collect();
            for phase in ["at reset", "with perturbed actuator inputs"] {
                if phase == "with perturbed actuator inputs" {
                    if actuators.is_empty() {
                        break;
                    }
                    for (id, actuator) in &actuators {
                        let inputs = data
                            .ctrl_mut()
                            .get_mut(actuator.controls.clone())
                            .ok_or_else(|| {
                                format!("{}: actuator {id} control range is invalid", $stage)
                            })?;
                        if actuator.control_limits.len() != inputs.len() {
                            return Err(format!(
                                "{}: actuator {id} control limit count is invalid",
                                $stage
                            ));
                        }
                        if model.actuator_input_name(*id, 0) == Some("qw") {
                            let [w, x, y, z] = inputs else {
                                return Err(format!(
                                    "{}: actuator {id} quaternion input width is invalid",
                                    $stage
                                ));
                            };
                            let q = nalgebra::Quaternion::new(*w, *x, *y, *z);
                            let orientation = nalgebra::UnitQuaternion::try_new(q, 1e-15)
                                .unwrap_or_else(nalgebra::UnitQuaternion::identity);
                            let delta = nalgebra::UnitQuaternion::from_scaled_axis(
                                nalgebra::Vector3::new(0.01, -0.005, 0.0025),
                            );
                            let perturbed = orientation * delta;
                            let q = perturbed.quaternion();
                            inputs.copy_from_slice(&[q.w, q.i, q.j, q.k]);
                        } else {
                            for (index, (control, &limits)) in
                                inputs.iter_mut().zip(&actuator.control_limits).enumerate()
                            {
                                let delta = 0.01 / (index + 1) as f64;
                                *control = limits.map_or(*control + delta, |[low, high]| {
                                    if *control + delta <= high {
                                        (*control + delta).max(low)
                                    } else {
                                        (*control - delta).clamp(low, high)
                                    }
                                });
                            }
                        }
                    }
                }
                check_advance!(data, $stage, phase, model.timestep(), data.step());
            }
            let signature = StateMask::INTEGRATION;
            let checkpoint = data.state(signature);
            for subset in [StateMask::PHYSICS, StateMask::FULL_PHYSICS, StateMask::USER] {
                let extracted = data
                    .extract_state(&checkpoint, signature, subset)
                    .map_err(|error| format!("{}: extracting state: {error}", $stage))?;
                if extracted != data.state(subset) {
                    return Err(format!(
                        "{}: extracted state differs for {subset:?}",
                        $stage
                    ));
                }
            }
            // Restore into freshly reset data so an omitted state write cannot
            // pass the round-trip check by leaving the original values in place.
            data.reset();
            if data.time() != 0.0 {
                return Err(format!("{}: reset left time at {}", $stage, data.time()));
            }
            data.set_state(signature, &checkpoint)
                .map_err(|error| format!("{}: restoring integration state: {error}", $stage))?;
            if data.state(signature) != checkpoint {
                return Err(format!("{}: restored integration state differs", $stage));
            }
            check_advance!(
                data,
                $stage,
                "split step after restoring state",
                model.timestep(),
                data.step1().and_then(|()| data.step2())
            );

            // Use the same reset configuration for all four loading paths.
            // A small, nonzero acceleration exercises the inertia term as
            // well as the bias and constraint forces.
            data.reset();
            let physics = data.state(StateMask::PHYSICS);
            let acceleration_before = data.qacc().to_vec();
            let acceleration: Vec<_> = (0..data.qvel().len())
                .map(|dof| 0.01 * (1 + dof % 7) as f64)
                .collect();
            let force = data
                .inverse_dynamics(&acceleration)
                .map_err(|error| format!("{}: inverse dynamics at reset: {error}", $stage))?;
            if force.len() != acceleration.len() {
                return Err(format!(
                    "{}: inverse dynamics returned {} forces for {} DOFs",
                    $stage,
                    force.len(),
                    acceleration.len()
                ));
            }
            if let Some(dof) = force.iter().position(|force| !force.is_finite()) {
                return Err(format!("{}: nonfinite inverse force at DOF {dof}", $stage));
            }
            if data.state(StateMask::PHYSICS) != physics || data.qacc() != acceleration_before {
                return Err(format!(
                    "{}: inverse dynamics changed the input physics state",
                    $stage
                ));
            }
        }};
    }
    let mut failures = Vec::new();
    let mut checked = 0;
    for row in MANIFEST.lines().skip(1) {
        let mut fields = row.split('\t');
        let group = fields.next().unwrap();
        let entry = fields.next().unwrap();
        let release_assets;
        let assets = match group {
            "upstream" => &upstream_assets,
            "repro" => &repro_assets,
            "release" => {
                let Some(release) = &release else { continue };
                let directory = release.join(entry.split_once('/').unwrap().0);
                release_assets = read_assets(release, &directory);
                &release_assets
            }
            _ => unreachable!("Unknown parity group {group}"),
        };
        checked += 1;
        let check = || -> Result<(), String> {
            let bytes = &assets[entry];
            let native_model = NativeModel::from_bytes(entry, bytes, assets)?;
            let rust_model = Model::from_bytes(entry, bytes, assets)?;
            let reference = native_model.to_hermetic_mjb()?;
            let rust = rust_model.to_hermetic_mjb()?;
            compiled_layout(&reference, &rust).map_err(|e| format!("Rust source: {e}"))?;
            let imported = Model::from_bytes("native.mjb", &reference, &Assets::new())?;
            compiled_layout(&reference, &imported.to_hermetic_mjb()?)
                .map_err(|e| format!("native MJB to Rust: {e}"))?;
            let exported = NativeModel::from_bytes("rust.mjb", &rust, &Assets::new())?;
            compiled_layout(&reference, &exported.to_hermetic_mjb()?)
                .map_err(|e| format!("Rust MJB to native: {e}"))?;

            let layout = File::read(&reference)?;
            check_step!(native_model, &layout, "native source");
            check_step!(rust_model, &layout, "Rust source");
            check_step!(imported, &layout, "native MJB to Rust");
            check_step!(exported, &layout, "Rust MJB to native");
            Ok(())
        };
        if let Err(error) = check() {
            failures.push(format!("{group}/{entry}: {error}"));
        }
    }
    assert!(checked > 0);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    println!(
        "Verified compiled layout, finite stepping and inverse dynamics for {checked} source models and both MJB transfer directions"
    );
}

fn name_at(file: &File<'_>, field: &str, index: usize) -> Result<String, String> {
    let address = file.int(field, index)?;
    if address < 0 {
        return Ok(String::new());
    }
    let names = file.arrays["names"]
        .get(address as usize..)
        .ok_or_else(|| format!("{field}[{index}]: invalid name address {address}"))?;
    CStr::from_bytes_until_nul(names)
        .map(|name| name.to_string_lossy().into_owned())
        .map_err(|error| error.to_string())
}

fn compiled_layout(reference: &[u8], candidate: &[u8]) -> Result<(), String> {
    let native = File::read(reference)?;
    let rust = File::read(candidate)?;
    use crate::mjb_layout::*;
    for (name, offset, count) in [
        ("timestep", OPT_timestep, 1),
        ("impratio", OPT_impratio, 1),
        ("tolerance", OPT_tolerance, 1),
        ("ls_tolerance", OPT_ls_tolerance, 1),
        ("noslip_tolerance", OPT_noslip_tolerance, 1),
        ("ccd_tolerance", OPT_ccd_tolerance, 1),
        ("sleep_tolerance", OPT_sleep_tolerance, 1),
        ("gravity", OPT_gravity, 3),
        ("wind", OPT_wind, 3),
        ("magnetic", OPT_magnetic, 3),
        ("density", OPT_density, 1),
        ("viscosity", OPT_viscosity, 1),
        ("o_margin", OPT_o_margin, 1),
        ("o_solref", OPT_o_solref, 2),
        ("o_solimp", OPT_o_solimp, 5),
        ("o_friction", OPT_o_friction, 5),
    ] {
        for component in 0..count {
            let start = offset + 8 * component;
            let value = |file: &File<'_>| {
                f64::from_le_bytes(file.options[start..start + 8].try_into().unwrap())
            };
            let expected = value(&native);
            let actual = value(&rust);
            let tolerance = 1e-12 * expected.abs().max(actual.abs());
            if !expected.is_finite() || !actual.is_finite() || (expected - actual).abs() > tolerance
            {
                return Err(format!(
                    "option {name}[{component}]: native {expected}, Rust {actual}"
                ));
            }
        }
    }
    for (name, offset) in [
        ("integrator", OPT_integrator),
        ("cone", OPT_cone),
        ("jacobian", OPT_jacobian),
        ("solver", OPT_solver),
        ("iterations", OPT_iterations),
        ("ls_iterations", OPT_ls_iterations),
        ("noslip_iterations", OPT_noslip_iterations),
        ("ccd_iterations", OPT_ccd_iterations),
        ("disableflags", OPT_disableflags),
        ("enableflags", OPT_enableflags),
        ("disableactuator", OPT_disableactuator),
        ("sdf_initpoints", OPT_sdf_initpoints),
        ("sdf_iterations", OPT_sdf_iterations),
    ] {
        let value = |file: &File<'_>| {
            i32::from_le_bytes(file.options[offset..offset + 4].try_into().unwrap())
        };
        let expected = value(&native);
        let actual = value(&rust);
        if expected != actual {
            return Err(format!("option {name}: native {expected}, Rust {actual}"));
        }
    }
    for (name, offset) in [
        ("gravcomp", FLG_GRAVCOMP),
        ("surfacevel", FLG_SURFACE_VELOCITY),
        ("adhesion", FLG_ADHESION),
    ] {
        let expected = native.options[offset];
        let actual = rust.options[offset];
        if expected != actual {
            return Err(format!(
                "compiled {name} flag: native {expected}, Rust {actual}"
            ));
        }
    }
    for field in [
        "numeric_data",
        "tuple_objprm",
        "body_user",
        "jnt_user",
        "geom_user",
        "site_user",
        "cam_user",
        "tendon_user",
        "actuator_user",
        "sensor_user",
        "cam_pos",
        "cam_quat",
        "cam_poscom0",
        "cam_pos0",
        "cam_mat0",
        "cam_fovy",
        "body_pos",
        "body_quat",
        "body_ipos",
        "body_mass",
        "body_gravcomp",
        "jnt_pos",
        "jnt_axis",
        "geom_pos",
        "geom_quat",
        "geom_size",
        "site_pos",
        "site_quat",
        "site_size",
        "qpos0",
        "qpos_spring",
        "key_time",
        "key_qpos",
        "key_qvel",
        "key_act",
        "key_mpos",
        "key_mquat",
        "key_ctrl",
        "key_plastic",
        "geom_solmix",
        "geom_solref",
        "geom_solimp",
        "geom_friction",
        "geom_margin",
        "geom_gap",
        "geom_surfacevel",
        "hfield_size",
        "geom_fluid",
        "geom_adhesion",
        "flex_radius",
        "flex_edgestiffness",
        "flex_edgedamping",
        "flex_damping",
        "flex_yield",
        "flex_stiffness",
        "flex_bending",
        "flex_solmix",
        "flex_solref",
        "flex_solimp",
        "flex_friction",
        "flex_margin",
        "flex_gap",
        "pair_solref",
        "pair_solreffriction",
        "pair_solimp",
        "pair_margin",
        "pair_gap",
        "pair_adhesion",
        "pair_friction",
        "jnt_solref",
        "jnt_solimp",
        "jnt_stiffness",
        "jnt_stiffnesspoly",
        "jnt_springyield",
        "jnt_range",
        "jnt_actfrcrange",
        "jnt_margin",
        "dof_solref",
        "dof_solimp",
        "dof_frictionloss",
        "dof_armature",
        "dof_damping",
        "dof_dampingpoly",
        "actuator_cranklength",
        "actuator_dynprm",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_actrange",
        "actuator_delay",
        "actuator_damping",
        "actuator_dampingpoly",
        "actuator_armature",
        "actuator_forcerange",
        "actuator_ctrlrange",
        "actuator_gear",
        "sensor_cutoff",
        "sensor_noise",
        "sensor_delay",
        "sensor_interval",
        "eq_solref",
        "eq_solimp",
        "eq_data",
        "wrap_prm",
        "tendon_lengthspring",
        "tendon_solref_lim",
        "tendon_solimp_lim",
        "tendon_solref_fri",
        "tendon_solimp_fri",
        "tendon_range",
        "tendon_actfrcrange",
        "tendon_margin",
        "tendon_stiffness",
        "tendon_stiffnesspoly",
        "tendon_damping",
        "tendon_dampingpoly",
        "tendon_armature",
        "tendon_frictionloss",
        "tendon_springyield",
    ] {
        let expected = native.arrays[field];
        let actual = rust.arrays[field];
        if expected.len() != actual.len() {
            return Err(format!(
                "{field}: native {} bytes, Rust {} bytes",
                expected.len(),
                actual.len()
            ));
        }
        let quaternion = matches!(
            field,
            "body_quat" | "geom_quat" | "site_quat" | "key_mquat" | "cam_quat"
        );
        let decode = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().unwrap());
        let mut sign = 1.;
        for (index, (expected, actual)) in expected
            .chunks_exact(8)
            .zip(actual.chunks_exact(8))
            .enumerate()
        {
            if quaternion && index % 4 == 0 {
                let start = index * 8;
                let expected = native.arrays[field][start..start + 32].chunks_exact(8);
                let actual = rust.arrays[field][start..start + 32].chunks_exact(8);
                let dot = expected
                    .zip(actual)
                    .map(|(a, b)| decode(a) * decode(b))
                    .sum::<f64>();
                sign = if dot < 0. { -1. } else { 1. };
            }
            let expected = decode(expected);
            let actual = sign * decode(actual);
            let relative_tolerance = 1e-12 * expected.abs().max(actual.abs());
            // Values transformed into compiled frames can pick up roundoff near zero.
            let tolerance = match field {
                "geom_surfacevel"
                | "qpos0"
                | "qpos_spring"
                | "key_qpos"
                | "key_mpos"
                | "key_mquat"
                | "eq_data"
                | "tendon_lengthspring"
                | "body_pos"
                | "body_quat"
                | "body_ipos"
                | "jnt_pos"
                | "jnt_axis"
                | "geom_pos"
                | "geom_quat"
                | "geom_size"
                | "site_pos"
                | "site_quat"
                | "site_size"
                | "cam_pos"
                | "cam_quat"
                | "cam_poscom0"
                | "cam_pos0"
                | "cam_mat0" => relative_tolerance.max(1e-14),
                "flex_stiffness" | "flex_bending" => relative_tolerance.max(1e-11),
                _ => relative_tolerance,
            };
            if !expected.is_finite() || !actual.is_finite() || (expected - actual).abs() > tolerance
            {
                return Err(format!(
                    "{field}[{index}]: native {expected}, Rust {actual}"
                ));
            }
        }
    }
    for field in ["cam_sensorsize", "cam_intrinsic", "hfield_data"] {
        let expected = native.arrays[field];
        let actual = rust.arrays[field];
        if expected.len() != actual.len() {
            return Err(format!(
                "{field}: native {} bytes, Rust {} bytes",
                expected.len(),
                actual.len()
            ));
        }
        for (index, (expected, actual)) in expected
            .chunks_exact(4)
            .zip(actual.chunks_exact(4))
            .enumerate()
        {
            let expected = f32::from_le_bytes(expected.try_into().unwrap());
            let actual = f32::from_le_bytes(actual.try_into().unwrap());
            let tolerance = if field == "hfield_data" {
                2. * f32::EPSILON
            } else {
                0.
            };
            if !expected.is_finite() || !actual.is_finite() || (expected - actual).abs() > tolerance
            {
                return Err(format!(
                    "{field}[{index}]: native {expected}, Rust {actual}"
                ));
            }
        }
    }
    let named = [
        ("nbody", "body"),
        ("njnt", "jnt"),
        ("ngeom", "geom"),
        ("nsite", "site"),
        ("ncam", "cam"),
        ("nlight", "light"),
        ("nflex", "flex"),
        ("nmesh", "mesh"),
        ("nskin", "skin"),
        ("nhfield", "hfield"),
        ("ntex", "tex"),
        ("nmat", "mat"),
        ("npair", "pair"),
        ("nexclude", "exclude"),
        ("neq", "eq"),
        ("ntendon", "tendon"),
        ("nactuator", "actuator"),
        ("nsensor", "sensor"),
        ("nnumeric", "numeric"),
        ("ntext", "text"),
        ("ntuple", "tuple"),
        ("nkey", "key"),
    ];
    for field in [
        "nq",
        "nv",
        "nu",
        "na",
        "nout",
        "nmocap",
        "ntree",
        "nsensordata",
        "nuser_body",
        "nuser_jnt",
        "nuser_geom",
        "nuser_site",
        "nuser_cam",
        "nuser_tendon",
        "nuser_actuator",
        "nuser_sensor",
        "nnumericdata",
        "ntupledata",
        "nuserdata",
        "nhistory",
        "nplastic",
        "nplugin",
        "npluginstate",
        "nflexnode",
        "nflexvert",
        "nflexelem",
        "nmeshvert",
        "nmeshface",
        "nhfielddata",
        "ntexdata",
    ]
    .into_iter()
    .chain(named.map(|(count, _)| count))
    {
        if native.count(field) != rust.count(field) {
            return Err(format!(
                "{field}: native {}, Rust {}",
                native.count(field),
                rust.count(field)
            ));
        }
    }
    // The same tensor can have different principal-axis bases, especially
    // when two principal moments are equal.
    let inertia = |file: &File<'_>, body: usize| {
        use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
        let read = |field, index| {
            let start = 8 * index;
            f64::from_le_bytes(file.arrays[field][start..start + 8].try_into().unwrap())
        };
        let [w, x, y, z] = std::array::from_fn(|axis| read("body_iquat", 4 * body + axis));
        let moments = Vector3::from(std::array::from_fn(|axis| {
            read("body_inertia", 3 * body + axis)
        }));
        let basis = UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)).to_rotation_matrix();
        basis.matrix() * Matrix3::from_diagonal(&moments) * basis.matrix().transpose()
    };
    // The world body has no inertia.
    for body in 1..native.count("nbody") {
        let expected = inertia(&native, body);
        let actual = inertia(&rust, body);
        let scale = expected.norm().max(actual.norm());
        let discrepancy = (expected - actual).norm();
        if !discrepancy.is_finite() || discrepancy > 1e-9 * scale {
            let name = name_at(&native, "name_bodyadr", body)?;
            return Err(format!(
                "body[{body}] {name:?} inertia: tensor error {discrepancy}, scale {scale}"
            ));
        }
    }
    for (count, object) in named {
        let field = format!("name_{object}adr");
        for index in 0..native.count(count) {
            let a = name_at(&native, &field, index)?;
            let b = name_at(&rust, &field, index)?;
            if a != b {
                return Err(format!("{object}[{index}] name: native {a:?}, Rust {b:?}"));
            }
        }
    }
    let text = |file: &File<'_>, index| -> Result<Vec<u8>, String> {
        let start = usize::try_from(file.int("text_adr", index)?)
            .map_err(|_| format!("Invalid text address at {index}"))?;
        let length = usize::try_from(file.int("text_size", index)?)
            .map_err(|_| format!("Invalid text size at {index}"))?;
        let data = file.arrays["text_data"]
            .get(start..start.saturating_add(length))
            .ok_or_else(|| format!("Invalid text range at {index}"))?;
        Ok(CStr::from_bytes_with_nul(data)
            .map_err(|error| format!("Invalid text at {index}: {error}"))?
            .to_bytes()
            .to_vec())
    };
    for index in 0..native.count("ntext") {
        let name = name_at(&native, "name_textadr", index)?;
        let expected = text(&native, index)?;
        let actual = text(&rust, index)?;
        let matches = if name == crate::mjb_bundle::PLUGIN_TEXT {
            let json = |bytes: &[u8]| {
                serde_json::from_slice::<serde_json::Value>(bytes)
                    .map_err(|error| format!("{name}: {error}"))
            };
            json(&expected)? == json(&actual)?
        } else {
            expected == actual
        };
        if !matches {
            return Err(format!("text[{index}] {name:?} differs"));
        }
    }
    let plugins = |file: &File<'_>| -> Result<Vec<(String, i32)>, String> {
        let mut anonymous = 0;
        let mut instances = Vec::new();
        let mut address = 0;
        for index in 0..file.count("nplugin") {
            let name = name_at(file, "name_pluginadr", index)?;
            let start = file.int("plugin_stateadr", index)?;
            let size = file.int("plugin_statenum", index)?;
            if start != address || size < 0 {
                return Err(format!("Invalid plugin state range at instance {index}"));
            }
            address = address
                .checked_add(size)
                .ok_or("Plugin state size overflow")?;
            instances.push((
                crate::builtin_plugins::instance_key(&name, &mut anonymous),
                size,
            ));
        }
        if address as usize != file.count("npluginstate") {
            return Err(format!("Plugin state ranges cover {address} entries"));
        }
        Ok(instances)
    };
    let expected_plugins = plugins(&native)?;
    let actual_plugins = plugins(&rust)?;
    let keyed = |instances: &[(String, i32)]| instances.iter().cloned().collect::<BTreeMap<_, _>>();
    if keyed(&expected_plugins) != keyed(&actual_plugins) {
        return Err(format!(
            "Plugin states differ: native {expected_plugins:?}, Rust {actual_plugins:?}"
        ));
    }
    let binding = |file: &File<'_>, instances: &[(String, i32)], field, index| {
        let id = file.int(field, index)?;
        if id == -1 {
            return Ok(None);
        }
        instances
            .get(id as usize)
            .map(|(name, _)| Some(name.clone()))
            .ok_or_else(|| format!("Invalid {field}[{index}] plugin instance {id}"))
    };
    for (field, count) in [
        ("body_plugin", "nbody"),
        ("geom_plugin", "ngeom"),
        ("actuator_plugin", "nactuator"),
        ("sensor_plugin", "nsensor"),
    ] {
        for index in 0..native.count(count) {
            let expected = binding(&native, &expected_plugins, field, index)?;
            let actual = binding(&rust, &actual_plugins, field, index)?;
            if expected != actual {
                return Err(format!(
                    "{field}[{index}]: native {expected:?}, Rust {actual:?}"
                ));
            }
        }
    }
    // These addresses define the packed generalized-coordinate order used by
    // the solver and by every state vector. A metadata pass that checks only
    // object counts and names can otherwise miss two different DOF layouts.
    for field in [
        "numeric_adr",
        "numeric_size",
        "tuple_adr",
        "tuple_size",
        "tuple_objtype",
        "tuple_objid",
        "body_parentid",
        "body_rootid",
        "body_weldid",
        "body_jntadr",
        "body_jntnum",
        "body_mocapid",
        "body_dofadr",
        "body_dofnum",
        "body_treeid",
        "hfield_nrow",
        "hfield_ncol",
        "hfield_adr",
        "geom_bodyid",
        "geom_type",
        "geom_dataid",
        "geom_contype",
        "geom_conaffinity",
        "geom_condim",
        "geom_group",
        "geom_priority",
        "pair_geom1",
        "pair_geom2",
        "pair_dim",
        "pair_signature",
        "exclude_signature",
        "flex_condim",
        "flex_priority",
        "flex_selfcollide",
        "flex_activelayers",
        "flex_passive",
        "flex_cellnum",
        "flex_nodenum",
        "flex_vertnum",
        "flex_edgenum",
        "flex_elemnum",
        "flex_nodeadr",
        "flex_vertadr",
        "flex_edgeadr",
        "flex_elemadr",
        "flex_elemdataadr",
        "flex_elemedgeadr",
        "flex_shelldataadr",
        "flex_shellnum",
        "flex_nodebodyid",
        "flex_vertbodyid",
        "flex_vertcell",
        "flex_edge",
        "flex_edgeflap",
        "flex_elem",
        "flex_elemedge",
        "flex_elemlayer",
        "flex_shell",
        "flex_plasticmode",
        "flex_contype",
        "flex_conaffinity",
        "flex_edgeequality",
        "flex_interp",
        "flex_dim",
        "cam_mode",
        "cam_bodyid",
        "cam_targetbodyid",
        "cam_projection",
        "cam_resolution",
        "cam_output",
        "site_bodyid",
        "site_type",
        "site_group",
        "flex_group",
        "tendon_group",
        "tendon_treenum",
        "tendon_treeid",
        "tendon_adr",
        "tendon_num",
        "wrap_type",
        "wrap_objid",
        "eq_type",
        "eq_obj1id",
        "eq_obj2id",
        "eq_objtype",
        "eq_active0",
        "tendon_limited",
        "tendon_actfrclimited",
        "jnt_bodyid",
        "dof_parentid",
        "jnt_limited",
        "jnt_actfrclimited",
        "jnt_type",
        "jnt_qposadr",
        "jnt_dofadr",
        "dof_bodyid",
        "dof_jntid",
        "dof_treeid",
        "tree_sleep_policy",
        "jnt_group",
        // The same total sizes can hide reordered controller inputs, outputs,
        // activation states, or sensors sampled at a different stage.
        "actuator_trntype",
        "actuator_trnid",
        "actuator_dyntype",
        "actuator_gaintype",
        "actuator_biastype",
        "actuator_ctrladr",
        "actuator_ctrlnum",
        "actuator_ctrlspec",
        "actuator_outadr",
        "actuator_outnum",
        "actuator_actadr",
        "actuator_actnum",
        "actuator_historyadr",
        "actuator_history",
        "actuator_group",
        "actuator_actlimited",
        "actuator_actearly",
        "actuator_forcelimited",
        "actuator_ctrllimited",
        "sensor_type",
        "sensor_datatype",
        "sensor_needstage",
        "sensor_objtype",
        "sensor_objid",
        "sensor_reftype",
        "sensor_refid",
        "sensor_dim",
        "sensor_adr",
        "sensor_historyadr",
        "sensor_history",
        "sensor_intprm",
    ] {
        let expected = native
            .arrays
            .get(field)
            .ok_or_else(|| format!("native MJB has no {field} array"))?;
        let actual = rust
            .arrays
            .get(field)
            .ok_or_else(|| format!("Rust MJB has no {field} array"))?;
        if expected != actual {
            let width = if matches!(
                field,
                "eq_active0"
                    | "tendon_limited"
                    | "tendon_actfrclimited"
                    | "jnt_limited"
                    | "jnt_actfrclimited"
                    | "actuator_actlimited"
                    | "actuator_actearly"
                    | "actuator_forcelimited"
                    | "actuator_ctrllimited"
            ) {
                1
            } else {
                4
            };
            let first = expected
                .chunks_exact(width)
                .zip(actual.chunks_exact(width))
                .position(|(a, b)| a != b)
                .unwrap_or(expected.len().min(actual.len()) / width);
            let value = |bytes: &[u8]| {
                let data = bytes.get(first * width..(first + 1) * width)?;
                Some(if width == 1 {
                    i32::from(data[0])
                } else {
                    i32::from_le_bytes(data.try_into().unwrap())
                })
            };
            return Err(format!(
                "{field}[{first}]: native {:?}, Rust {:?}",
                value(expected),
                value(actual)
            ));
        }
    }
    Ok(())
}

fn metadata(reference: &[u8], candidate: &[u8]) -> Result<(), String> {
    compiled_layout(reference, candidate)?;
    let native = File::read(reference)?;
    let rust = File::read(candidate)?;
    let polygons = |file: &File<'_>, mesh: usize| -> Result<Vec<Vec<i32>>, String> {
        let start = usize::try_from(file.int("mesh_polyadr", mesh)?)
            .map_err(|_| format!("mesh_polyadr[{mesh}]: invalid address"))?;
        let count = usize::try_from(file.int("mesh_polynum", mesh)?)
            .map_err(|_| format!("mesh_polynum[{mesh}]: invalid count"))?;
        if start > file.count("nmeshpoly") || count > file.count("nmeshpoly") - start {
            return Err(format!("mesh polygon range for mesh {mesh}"));
        }
        (start..start + count)
            .map(|polygon| {
                let address = usize::try_from(file.int("mesh_polyvertadr", polygon)?)
                    .map_err(|_| format!("mesh_polyvertadr[{polygon}]: invalid address"))?;
                let count = usize::try_from(file.int("mesh_polyvertnum", polygon)?)
                    .map_err(|_| format!("mesh_polyvertnum[{polygon}]: invalid count"))?;
                if address > file.count("nmeshpolyvert")
                    || count > file.count("nmeshpolyvert") - address
                {
                    return Err(format!("mesh polygon vertex range at polygon {polygon}"));
                }
                (address..address + count)
                    .map(|vertex| file.int("mesh_polyvert", vertex))
                    .collect()
            })
            .collect()
    };
    for mesh in 0..native.count("nmesh") {
        let expected = polygons(&native, mesh)?;
        let actual = polygons(&rust, mesh)?;
        if expected != actual {
            let polygon = expected
                .iter()
                .zip(&actual)
                .position(|(a, b)| a != b)
                .unwrap_or(expected.len().min(actual.len()));
            return Err(format!(
                "mesh[{mesh}] polygon[{polygon}] vertices: native {:?}, Rust {:?}",
                expected.get(polygon),
                actual.get(polygon)
            ));
        }
    }
    for field in [
        "mesh_vert",
        "mesh_graph",
        "mesh_graphadr",
        "mesh_extrema",
        "mesh_polynormal",
        "mesh_polyvert",
        "mesh_polyvertadr",
        "mesh_polyvertnum",
        "mesh_polymap",
        "mesh_polymapadr",
        "mesh_polymapnum",
    ] {
        let expected = native.arrays.get(field);
        let actual = rust.arrays.get(field);
        if expected == actual {
            continue;
        }
        if field == "mesh_polynormal" {
            let max_difference = expected.zip(actual).and_then(|(expected, actual)| {
                (expected.len() == actual.len()).then(|| {
                    expected
                        .chunks_exact(8)
                        .zip(actual.chunks_exact(8))
                        .enumerate()
                        .map(|(index, (expected, actual))| {
                            let decode =
                                |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().unwrap());
                            let native = decode(expected);
                            let rust = decode(actual);
                            (index, native, rust, (native - rust).abs())
                        })
                        .max_by(|left, right| left.3.total_cmp(&right.3))
                })?
            });
            if max_difference.is_some_and(|(_, _, _, difference)| difference <= 1e-11) {
                continue;
            }
            return Err(format!(
                "{field} differs beyond 1e-11: native {} bytes, Rust {} bytes, max item {:?}",
                expected.map_or(0, |bytes| bytes.len()),
                actual.map_or(0, |bytes| bytes.len()),
                max_difference
            ));
        }
        if expected != actual {
            let first_difference = expected.zip(actual).and_then(|(expected, actual)| {
                expected
                    .iter()
                    .zip(actual.iter())
                    .position(|(expected, actual)| expected != actual)
            });
            return Err(format!(
                "{field} differs: native {} bytes, Rust {} bytes, first differing 32-bit item {:?}",
                expected.map_or(0, |bytes| bytes.len()),
                actual.map_or(0, |bytes| bytes.len()),
                first_difference
            ));
        }
    }
    Ok(())
}

fn mesh_polygon_sets(file: &File<'_>, mesh: usize) -> Result<Vec<Vec<i32>>, String> {
    let first = file.int("mesh_polyadr", mesh)? as usize;
    let count = file.int("mesh_polynum", mesh)? as usize;
    (first..first + count)
        .map(|polygon| {
            let first = file.int("mesh_polyvertadr", polygon)? as usize;
            let count = file.int("mesh_polyvertnum", polygon)? as usize;
            let mut vertices = (first..first + count)
                .map(|index| file.int("mesh_polyvert", index))
                .collect::<Result<Vec<_>, _>>()?;
            vertices.sort_unstable();
            Ok(vertices)
        })
        .collect()
}

fn mesh_graph_faces(file: &File<'_>, mesh: usize) -> Result<Vec<[i32; 3]>, String> {
    let address = file.int("mesh_graphadr", mesh)?;
    if address < 0 {
        return Ok(Vec::new());
    }
    let address = address as usize;
    let graph = &file.arrays["mesh_graph"];
    let read =
        |index: usize| i32::from_le_bytes(graph[index * 4..index * 4 + 4].try_into().unwrap());
    let vertices = read(address) as usize;
    let faces = read(address + 1) as usize;
    let first = address + 2 + 3 * vertices + 3 * faces;
    (0..faces)
        .map(|face| {
            Ok([
                read(first + 3 * face),
                read(first + 3 * face + 1),
                read(first + 3 * face + 2),
            ])
        })
        .collect()
}

fn compare(field: &str, reference: &[f64], candidate: &[f64]) -> Result<(), String> {
    if reference.len() != candidate.len() {
        return Err(format!(
            "{field} length: native {}, candidate {}",
            reference.len(),
            candidate.len()
        ));
    }
    for (index, (&a, &b)) in reference.iter().zip(candidate).enumerate() {
        let limit = 1e-7 + 1e-6 * a.abs().max(b.abs());
        if !a.is_finite() || !b.is_finite() || (a - b).abs() > limit {
            return Err(format!(
                "{field}[{index}]: native {a:.12e}, candidate {b:.12e}"
            ));
        }
    }
    Ok(())
}

fn compare_contact_geometry(reference: &[f64], candidate: &[f64]) -> Result<(), String> {
    const CONTACT_WIDTH: usize = 9;
    if reference.len() != candidate.len() {
        return Err(format!(
            "contact geometry length: native {}, candidate {}",
            reference.len(),
            candidate.len()
        ));
    }
    if reference.len() % CONTACT_WIDTH != 0 {
        return Err(format!(
            "invalid contact geometry record length {}",
            reference.len()
        ));
    }
    for (index, (native, rust)) in reference
        .chunks_exact(CONTACT_WIDTH)
        .zip(candidate.chunks_exact(CONTACT_WIDTH))
        .enumerate()
    {
        if native[0..2] != rust[0..2] {
            return Err(format!(
                "contact[{index}] geom pair: native {:?}, candidate {:?}",
                &native[0..2],
                &rust[0..2]
            ));
        }
        for (field, range) in [("position", 2..5), ("normal", 5..8), ("distance", 8..9)] {
            for axis in 0..range.len() {
                let native_value = native[range.start + axis];
                let rust_value = rust[range.start + axis];
                let matches = native_value.is_finite()
                    && rust_value.is_finite()
                    && (native_value - rust_value).abs()
                        <= 1e-12 + 1e-12 * native_value.abs().max(rust_value.abs());
                if !matches {
                    return Err(format!(
                        "contact[{index}].{field}[{axis}]: native {native_value:.17e}, candidate {rust_value:.17e}"
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod contact_geometry_comparison_tests {
    use super::compare_contact_geometry;

    #[test]
    fn contact_comparison_uses_tight_position_and_normal_tolerances() {
        let reference = [3., 4., 0.1, 0.2, 0.3, 0., -0.2, 0.9, -0.01];
        assert_eq!(compare_contact_geometry(&reference, &reference), Ok(()));

        let mut candidate = reference;
        candidate[2] += 1e-14;
        assert_eq!(compare_contact_geometry(&reference, &candidate), Ok(()));
        candidate = reference;
        candidate[6] = f64::from_bits(candidate[6].to_bits() + 1);
        assert_eq!(compare_contact_geometry(&reference, &candidate), Ok(()));
        candidate[6] = -0.20000000001;
        assert!(compare_contact_geometry(&reference, &candidate).is_err());
    }
}

fn largest_difference(field: &str, reference: &[f64], candidate: &[f64]) -> String {
    if reference.len() != candidate.len() {
        return format!("{field} length {} vs {}", reference.len(), candidate.len());
    }
    let (index, a, b) = reference
        .iter()
        .zip(candidate)
        .enumerate()
        .max_by(|(_, (a1, b1)), (_, (a2, b2))| (**a1 - **b1).abs().total_cmp(&(**a2 - **b2).abs()))
        .map(|(index, (&a, &b))| (index, a, b))
        .unwrap_or((0, 0., 0.));
    format!(
        "{field}[{index}] native {a:.12e}, candidate {b:.12e}, abs_diff {:.3e}",
        (a - b).abs()
    )
}

trait Trial {
    fn state(&self, state: State) -> Vec<f64>;
    fn spatial_dof_trace(&self) -> Vec<f64>;
    fn rne_bias_trace(&self) -> Vec<f64>;
    fn rne_input_trace(&self) -> Vec<f64>;
    fn rne_acceleration_trace(&self) -> Vec<f64>;
    fn set_state(&mut self, state: State, values: &[f64]) -> Result<(), String>;
    fn control(&mut self, controls: &[f64]) -> Result<(), String>;
    fn readouts(&self) -> [(&'static str, &[f64]); 3];
    fn smooth_acceleration_trace(&self) -> &[f64];
    fn generalized_constraint_force_trace(&self) -> Vec<f64>;
    fn smooth_force_components_trace(&self) -> Vec<f64>;
    fn rod_chain_force_components_trace(&self) -> Vec<f64>;
    fn mass_matrix_trace(&self) -> Vec<f64>;
    fn crb_mass_matrix_probe(&self) -> Vec<f64>;
    fn effective_metric_product_trace(&self, vector: &[f64]) -> Vec<f64>;
    fn effective_pcg_product_trace(&self, vector: &[f64]) -> Vec<f64>;
    fn effective_metric_rhs_trace(&self) -> Vec<f64>;
    fn folded_flex_trace(&self) -> Vec<usize>;
    fn effective_preconditioner_trace(&mut self, rhs: &[f64]) -> Vec<f64>;
    fn qh_solve_trace(&self, rhs: &[f64]) -> Vec<f64>;
    fn effective_preconditioner_inverse_trace(&mut self) -> Vec<f64>;
    fn constraint_force_trace(&self) -> &[f64];
    fn constraint_jacobian_trace(&self) -> Vec<f64>;
    fn constraint_reference_trace(&self) -> Vec<f64>;
    fn constraint_residual_trace(&self) -> Vec<f64>;
    fn constraint_position_velocity_trace(&self) -> (Vec<f64>, Vec<f64>);
    fn constraint_impedance_trace(&self) -> Vec<f64>;
    fn constraint_metric_diagonal_trace(&self) -> Vec<f64>;
    fn discrete_metric_diagonal_trace(&self) -> Vec<f64>;
    fn effective_metric_diagonal_trace(&self) -> Vec<f64>;
    fn discrete_metric_base_trace(&self) -> Vec<f64>;
    fn discrete_flex_diagonal_trace(&self) -> Vec<f64>;
    fn discrete_qh_diagonal_trace(&self) -> Vec<f64>;
    fn plastic_trace(&self) -> Vec<f64>;
    fn dof_axis_trace(&self) -> Vec<f64>;
    fn rod_chain_weights_trace(&mut self, flex: usize) -> Vec<f64>;
    fn rod_chain_frame_trace(&mut self, flex: usize) -> Vec<f64>;
    fn rod_chain_angles_trace(&self, flex: usize) -> Vec<f64>;
    fn discrete_flex_metric_trace(&self) -> Vec<(usize, usize, f64)>;
    fn body_inverse_weight_trace(&self) -> Vec<f64>;
    fn reference_factor_trace(&self) -> Vec<f64>;
    fn reference_factor_input_trace(&self) -> Vec<f64>;
    fn reference_factor_input_layout_trace(&self) -> Vec<usize>;
    fn body_mass_trace(&self) -> Vec<f64>;
    fn body_simple_trace(&self) -> Vec<u8>;
    fn compiled_body_inertia_trace(&self) -> Vec<f64>;
    fn body_transform_trace(&self, body: usize) -> Vec<f64>;
    fn geom_local_pose_trace(&self, geom: usize) -> Vec<f64>;
    fn geom_world_position_trace(&self, geom: usize) -> [f64; 3];
    fn body_names_trace(&self) -> Vec<String>;
    fn geom_body_ids_trace(&self) -> Vec<usize>;
    fn constraint_diagonal_trace(&self) -> Vec<f64>;
    fn constraint_regularizer_trace(&self) -> Vec<f64>;
    fn noslip_delassus_trace(&self) -> Vec<f64>;
    fn noslip_rhs_trace(&self) -> Vec<f64>;
    fn noslip_whitened_trace(&self) -> Vec<f64>;
    fn noslip_factor_trace(&self) -> Vec<f64>;
    fn constraint_metadata_trace(&self) -> Vec<String>;
    fn contact_geom_transform_trace(&self) -> Vec<f64>;
    fn contact_geom_quaternion_trace(&self) -> Vec<f64>;
    fn contact_geometry_trace(&self) -> Vec<f64>;
    fn flex_position_trace(&self) -> Vec<f64>;
    fn narrowphase_witness_trace(&self, geoms: [usize; 2]) -> Vec<f64>;
    fn ccd_contacts_trace(&self, geoms: [usize; 2], max_contacts: usize) -> Vec<f64>;
    fn contact_hessians_trace(&self) -> Vec<(usize, usize, Vec<f64>)>;
    fn contact_geom_names_trace(&self) -> Vec<String>;
    fn solver_iterations_trace(&self) -> Vec<u32>;
    fn solver_improvement_trace(&self) -> Vec<Vec<f64>>;
    fn newton_direction_trace(&self) -> Vec<(usize, f64)>;
    fn newton_terms_trace(
        &self,
    ) -> (
        Vec<(usize, f64)>,
        Vec<(usize, f64)>,
        Vec<(usize, f64)>,
        Vec<(usize, f64)>,
        Vec<(usize, f64)>,
    );
    fn primal_newton_terms_trace(
        &mut self,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    fn cg_preconditioner_factor_trace(&self) -> Vec<f64>;
    fn ipc_trace_state(&self) -> (Vec<f64>, Vec<i32>);
    fn set_ipc_trace_state(&mut self, multiplier: &[f64], age: &[i32]);
    fn contact_records(&self) -> Vec<crate::view::ContactRecord>;
    fn forward(&mut self) -> Result<(), String>;
    fn step(&mut self) -> Result<(), String>;
}

macro_rules! trial {
    ($data:ty, $control:expr, $advance:expr, $contacts:expr, $folded_flex:expr, $flex_positions:expr, $ccd:expr, $generalized_force:expr, $contact_hessians:expr, $effective_metric:expr, $effective_rhs:expr, $effective_pcg:expr, $effective_preconditioner:expr, $set_ipc_state:expr, $newton_direction:expr, $newton_terms:expr, $primal_newton_terms:expr) => {
        impl Trial for $data {
            fn state(&self, state: State) -> Vec<f64> {
                self.state(state)
            }
            fn spatial_dof_trace(&self) -> Vec<f64> {
                <$data>::spatial_dof_trace(self)
            }
            fn rne_bias_trace(&self) -> Vec<f64> {
                <$data>::rne_bias_trace(self)
            }
            fn rne_input_trace(&self) -> Vec<f64> {
                <$data>::rne_input_trace(self)
            }
            fn rne_acceleration_trace(&self) -> Vec<f64> {
                <$data>::rne_acceleration_trace(self)
            }
            fn set_state(&mut self, state: State, values: &[f64]) -> Result<(), String> {
                <$data>::set_state(self, state, values)
            }
            fn control(&mut self, controls: &[f64]) -> Result<(), String> {
                $control(self, controls)
            }
            fn readouts(&self) -> [(&'static str, &[f64]); 3] {
                [
                    ("qacc", self.qacc()),
                    ("sensordata", self.sensordata()),
                    ("actuator_force", self.actuator_force()),
                ]
            }
            fn smooth_acceleration_trace(&self) -> &[f64] {
                self.smooth_acceleration_trace()
            }
            fn generalized_constraint_force_trace(&self) -> Vec<f64> {
                $generalized_force(self)
            }
            fn smooth_force_components_trace(&self) -> Vec<f64> {
                <$data>::smooth_force_components_trace(self)
            }
            fn rod_chain_force_components_trace(&self) -> Vec<f64> {
                <$data>::rod_chain_force_components_trace(self)
            }
            fn mass_matrix_trace(&self) -> Vec<f64> {
                <$data>::mass_matrix_trace(self)
            }
            fn crb_mass_matrix_probe(&self) -> Vec<f64> {
                <$data>::crb_mass_matrix_probe(self)
            }
            fn effective_metric_product_trace(&self, vector: &[f64]) -> Vec<f64> {
                $effective_metric(self, vector)
            }
            fn effective_metric_rhs_trace(&self) -> Vec<f64> {
                $effective_rhs(self)
            }
            fn effective_pcg_product_trace(&self, vector: &[f64]) -> Vec<f64> {
                $effective_pcg(self, vector)
            }
            fn effective_preconditioner_trace(&mut self, rhs: &[f64]) -> Vec<f64> {
                $effective_preconditioner(self, rhs)
            }
            fn qh_solve_trace(&self, rhs: &[f64]) -> Vec<f64> {
                <$data>::qh_solve_trace(self, rhs)
            }
            fn effective_preconditioner_inverse_trace(&mut self) -> Vec<f64> {
                <$data>::effective_preconditioner_inverse_trace(self)
            }
            fn folded_flex_trace(&self) -> Vec<usize> {
                $folded_flex(self)
            }
            fn constraint_force_trace(&self) -> &[f64] {
                self.constraint_force_trace()
            }
            fn constraint_jacobian_trace(&self) -> Vec<f64> {
                <$data>::constraint_jacobian_trace(self)
            }
            fn constraint_reference_trace(&self) -> Vec<f64> {
                <$data>::constraint_reference_trace(self)
            }
            fn constraint_residual_trace(&self) -> Vec<f64> {
                <$data>::constraint_residual_trace(self)
            }
            fn constraint_position_velocity_trace(&self) -> (Vec<f64>, Vec<f64>) {
                <$data>::constraint_position_velocity_trace(self)
            }
            fn constraint_impedance_trace(&self) -> Vec<f64> {
                <$data>::constraint_impedance_trace(self)
            }
            fn constraint_metric_diagonal_trace(&self) -> Vec<f64> {
                <$data>::constraint_metric_diagonal_trace(self)
            }
            fn discrete_metric_diagonal_trace(&self) -> Vec<f64> {
                <$data>::discrete_metric_diagonal_trace(self)
            }
            fn effective_metric_diagonal_trace(&self) -> Vec<f64> {
                <$data>::effective_metric_diagonal_trace(self)
            }
            fn discrete_metric_base_trace(&self) -> Vec<f64> {
                <$data>::discrete_metric_base_trace(self).to_vec()
            }
            fn discrete_flex_diagonal_trace(&self) -> Vec<f64> {
                <$data>::discrete_flex_diagonal_trace(self).to_vec()
            }
            fn discrete_qh_diagonal_trace(&self) -> Vec<f64> {
                <$data>::discrete_qh_diagonal_trace(self)
            }
            fn plastic_trace(&self) -> Vec<f64> {
                <$data>::plastic_trace(self)
            }
            fn dof_axis_trace(&self) -> Vec<f64> {
                <$data>::dof_axis_trace(self)
            }
            fn rod_chain_weights_trace(&mut self, flex: usize) -> Vec<f64> {
                <$data>::rod_chain_weights_trace(self, flex)
            }
            fn rod_chain_frame_trace(&mut self, flex: usize) -> Vec<f64> {
                <$data>::rod_chain_frame_trace(self, flex)
            }
            fn rod_chain_angles_trace(&self, flex: usize) -> Vec<f64> {
                <$data>::rod_chain_angles_trace(self, flex)
            }
            fn discrete_flex_metric_trace(&self) -> Vec<(usize, usize, f64)> {
                <$data>::discrete_flex_metric_trace(self)
            }
            fn body_inverse_weight_trace(&self) -> Vec<f64> {
                <$data>::body_inverse_weight_trace(self)
            }
            fn reference_factor_trace(&self) -> Vec<f64> {
                <$data>::reference_factor_trace(self)
            }
            fn reference_factor_input_trace(&self) -> Vec<f64> {
                <$data>::reference_factor_input_trace(self)
            }
            fn reference_factor_input_layout_trace(&self) -> Vec<usize> {
                <$data>::reference_factor_input_layout_trace(self)
            }
            fn body_mass_trace(&self) -> Vec<f64> {
                <$data>::body_mass_trace(self)
            }
            fn body_simple_trace(&self) -> Vec<u8> {
                <$data>::body_simple_trace(self)
            }
            fn compiled_body_inertia_trace(&self) -> Vec<f64> {
                <$data>::compiled_body_inertia_trace(self)
            }
            fn body_transform_trace(&self, body: usize) -> Vec<f64> {
                <$data>::body_transform_trace(self, body)
            }
            fn geom_local_pose_trace(&self, geom: usize) -> Vec<f64> {
                <$data>::geom_local_pose_trace(self, geom)
            }
            fn geom_world_position_trace(&self, geom: usize) -> [f64; 3] {
                <$data>::geom_world_position_trace(self, geom)
            }
            fn body_names_trace(&self) -> Vec<String> {
                <$data>::body_names_trace(self)
            }
            fn geom_body_ids_trace(&self) -> Vec<usize> {
                <$data>::geom_body_ids_trace(self)
            }
            fn constraint_diagonal_trace(&self) -> Vec<f64> {
                <$data>::constraint_diagonal_trace(self)
            }
            fn constraint_regularizer_trace(&self) -> Vec<f64> {
                <$data>::constraint_regularizer_trace(self)
            }
            fn noslip_delassus_trace(&self) -> Vec<f64> {
                <$data>::noslip_delassus_trace(self).to_vec()
            }
            fn noslip_rhs_trace(&self) -> Vec<f64> {
                <$data>::noslip_rhs_trace(self)
            }
            fn noslip_whitened_trace(&self) -> Vec<f64> {
                <$data>::noslip_whitened_trace(self)
            }
            fn noslip_factor_trace(&self) -> Vec<f64> {
                <$data>::noslip_factor_trace(self)
            }
            fn constraint_metadata_trace(&self) -> Vec<String> {
                <$data>::constraint_metadata_trace(self)
            }
            fn contact_geom_transform_trace(&self) -> Vec<f64> {
                <$data>::contact_geom_transform_trace(self)
            }
            fn contact_geom_quaternion_trace(&self) -> Vec<f64> {
                <$data>::contact_geom_quaternion_trace(self)
            }
            fn contact_geometry_trace(&self) -> Vec<f64> {
                self.contact_geometry_trace()
            }
            fn flex_position_trace(&self) -> Vec<f64> {
                $flex_positions(self)
            }
            fn narrowphase_witness_trace(&self, geoms: [usize; 2]) -> Vec<f64> {
                <$data>::narrowphase_witness_trace(self, geoms)
            }
            fn ccd_contacts_trace(&self, geoms: [usize; 2], max_contacts: usize) -> Vec<f64> {
                $ccd(self, geoms, max_contacts)
            }
            fn contact_hessians_trace(&self) -> Vec<(usize, usize, Vec<f64>)> {
                $contact_hessians(self)
            }
            fn contact_geom_names_trace(&self) -> Vec<String> {
                self.contact_geom_names_trace()
            }
            fn solver_iterations_trace(&self) -> Vec<u32> {
                self.solver_iterations_trace()
            }
            fn solver_improvement_trace(&self) -> Vec<Vec<f64>> {
                self.solver_improvement_trace()
            }
            fn newton_direction_trace(&self) -> Vec<(usize, f64)> {
                $newton_direction(self)
            }
            fn newton_terms_trace(
                &self,
            ) -> (
                Vec<(usize, f64)>,
                Vec<(usize, f64)>,
                Vec<(usize, f64)>,
                Vec<(usize, f64)>,
                Vec<(usize, f64)>,
            ) {
                $newton_terms(self)
            }
            fn primal_newton_terms_trace(
                &mut self,
            ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
                $primal_newton_terms(self)
            }
            fn cg_preconditioner_factor_trace(&self) -> Vec<f64> {
                <$data>::cg_preconditioner_factor_trace(self).to_vec()
            }
            fn contact_records(&self) -> Vec<crate::view::ContactRecord> {
                $contacts(self)
            }
            fn ipc_trace_state(&self) -> (Vec<f64>, Vec<i32>) {
                self.ipc_trace_state()
            }
            fn set_ipc_trace_state(&mut self, multiplier: &[f64], age: &[i32]) {
                $set_ipc_state(self, multiplier, age)
            }
            fn forward(&mut self) -> Result<(), String> {
                $advance(self.forward())
            }
            fn step(&mut self) -> Result<(), String> {
                $advance(self.step())
            }
        }
    };
}
trial!(
    crate::Data,
    |data: &mut crate::Data, ctrl: &[f64]| data.set_state(State::Control, ctrl),
    |result| result,
    |data: &crate::Data| DataView::contacts(data),
    |_| Vec::new(),
    |data: &crate::Data| data.flex_position_trace(),
    |_, _, _| Vec::new(),
    |data: &crate::Data| data.generalized_constraint_force_trace().to_vec(),
    |data: &crate::Data| data.contact_hessians_trace(),
    |data: &crate::Data, vector: &[f64]| data.effective_metric_product_trace(vector),
    |data: &crate::Data| data.effective_metric_rhs_trace(),
    |data: &crate::Data, vector: &[f64]| data.effective_pcg_product_trace(vector),
    |data: &mut crate::Data, rhs: &[f64]| data.effective_preconditioner_trace(rhs),
    |data: &mut crate::Data, multiplier, age| data.set_ipc_trace_state(multiplier, age),
    |data: &crate::Data| {
        #[cfg(feature = "rust-engine")]
        {
            data.newton_dof_trace()
                .into_iter()
                .zip(data.newton_direction_trace())
                .collect()
        }
        #[cfg(not(feature = "rust-engine"))]
        {
            Vec::new()
        }
    },
    |data: &crate::Data| {
        #[cfg(feature = "rust-engine")]
        {
            let dofs = data.newton_dof_trace();
            let zip = |values: Vec<f64>| dofs.iter().copied().zip(values).collect();
            let row_gradients = data.newton_row_gradient_trace();
            (
                zip(data.newton_momentum_trace()),
                zip(data.newton_smooth_force_trace()),
                zip(data.newton_constraint_gradient_trace()),
                data.newton_row_indices_trace()
                    .into_iter()
                    .map(|row| (row, row_gradients[row]))
                    .collect(),
                data.newton_row_residual_trace().to_vec(),
            )
        }
        #[cfg(not(feature = "rust-engine"))]
        {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        }
    },
    |_: &mut crate::Data| {
        (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    }
);
trial!(
    native::Data,
    |data: &mut native::Data, ctrl: &[f64]| data.set_state(State::Control, ctrl),
    |()| Ok(()),
    |data: &native::Data| data.contact_records(),
    |data: &native::Data| data.folded_flex_trace(),
    |data: &native::Data| data.flex_position_trace(),
    |data: &native::Data, geoms, max_contacts| data.ccd_contacts_trace(geoms, max_contacts),
    |data: &native::Data| data.generalized_constraint_force_trace().to_vec(),
    |data: &native::Data| data.contact_hessians_trace(),
    |data: &native::Data, vector: &[f64]| data.effective_metric_product_trace(vector),
    |data: &native::Data| data.effective_metric_rhs_trace(),
    |data: &native::Data, vector: &[f64]| data.effective_pcg_product_trace(vector),
    |data: &mut native::Data, rhs: &[f64]| data.effective_preconditioner_trace(rhs),
    |_: &mut native::Data, _: &[f64], _: &[i32]| {},
    |_: &native::Data| Vec::new(),
    |_: &native::Data| (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
    |data: &mut native::Data| data.primal_newton_terms_trace()
);

trial!(
    crate::backends::native::Data,
    |data: &mut crate::backends::native::Data, ctrl: &[f64]| data.set_state(State::Control, ctrl),
    |result| result,
    |data: &crate::backends::native::Data| DataView::contacts(data),
    |data: &crate::backends::native::Data| data.folded_flex_trace(),
    |data: &crate::backends::native::Data| data.flex_position_trace(),
    |data: &crate::backends::native::Data, geoms, max_contacts| {
        data.ccd_contacts_trace(geoms, max_contacts)
    },
    |data: &crate::backends::native::Data| data.generalized_constraint_force_trace().to_vec(),
    |data: &crate::backends::native::Data| data.contact_hessians_trace(),
    |data: &crate::backends::native::Data, vector: &[f64]| {
        data.effective_metric_product_trace(vector)
    },
    |data: &crate::backends::native::Data| data.effective_metric_rhs_trace(),
    |data: &crate::backends::native::Data, vector: &[f64]| {
        data.effective_pcg_product_trace(vector)
    },
    |data: &mut crate::backends::native::Data, rhs: &[f64]| {
        data.effective_preconditioner_trace(rhs)
    },
    |_: &mut crate::backends::native::Data, _: &[f64], _: &[i32]| {},
    |_: &crate::backends::native::Data| Vec::new(),
    |_: &crate::backends::native::Data| {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
    },
    |data: &mut crate::backends::native::Data| data.primal_newton_terms_trace()
);

trait Reference {
    fn make_trial(&self) -> Result<impl Trial, String>;
}

impl Reference for std::rc::Rc<native::Model> {
    fn make_trial(&self) -> Result<impl Trial, String> {
        self.make_data()
    }
}

impl Reference for crate::backends::native::Model {
    fn make_trial(&self) -> Result<impl Trial, String> {
        self.make_data()
    }
}

fn trajectory(reference: &impl Reference, mut candidate: impl Trial) -> Result<(), String> {
    // Allocate a fresh reference for each path so each starts at the same reset state.
    let mut native = reference.make_trial()?;
    native.forward()?;
    candidate.forward()?;
    if env::var_os("MUJOCO_PARITY_TRACE_STATE_BITS").is_some() {
        for (state, name) in [
            (State::Position, "qpos"),
            (State::Velocity, "qvel"),
            (State::Warmstart, "warmstart"),
        ] {
            let native_state = native.state(state);
            let candidate_state = candidate.state(state);
            let differences = native_state
                .iter()
                .zip(&candidate_state)
                .enumerate()
                .filter(|(_, (native, candidate))| native.to_bits() != candidate.to_bits())
                .take(16)
                .map(|(index, (native, candidate))| {
                    (
                        index,
                        native,
                        candidate,
                        (native - candidate).abs(),
                        native.to_bits().abs_diff(candidate.to_bits()),
                    )
                })
                .collect::<Vec<_>>();
            if !differences.is_empty() {
                println!("PARITY_STATE_BITS\t{name}\t{differences:?}");
            }
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_CONTACT_COUNTS").is_some() {
        let native_names = native.contact_geom_names_trace();
        let candidate_names = candidate.contact_geom_names_trace();
        let native_geometry = native.contact_geometry_trace();
        let candidate_geometry = candidate.contact_geometry_trace();
        let counts = |names: &[String]| {
            let mut counts = BTreeMap::<(String, String), usize>::new();
            for pair in names.chunks_exact(2) {
                *counts
                    .entry((pair[0].clone(), pair[1].clone()))
                    .or_default() += 1;
            }
            counts
        };
        let native_counts = counts(&native_names);
        let candidate_counts = counts(&candidate_names);
        println!(
            "PARITY_CONTACT_COUNTS\tnative {}\tcandidate {}",
            native_names.len() / 2,
            candidate_names.len() / 2
        );
        for geom in 0..13 {
            println!(
                "PARITY_CONTACT_GEOM_WORLD\t{geom}\tnative={:?}\tcandidate={:?}",
                native.geom_world_position_trace(geom),
                candidate.geom_world_position_trace(geom)
            );
        }
        for pair in native_counts
            .keys()
            .chain(candidate_counts.keys())
            .collect::<BTreeSet<_>>()
        {
            let native = native_counts.get(pair).copied().unwrap_or(0);
            let candidate = candidate_counts.get(pair).copied().unwrap_or(0);
            if native != candidate {
                println!(
                    "PARITY_CONTACT_PAIR_COUNT\t{pair:?}\tnative {native}\tcandidate {candidate}"
                );
            }
        }
        let indices = |geometry: &[f64]| {
            let mut counts = BTreeMap::<(usize, usize), usize>::new();
            for contact in geometry.chunks_exact(9) {
                *counts
                    .entry((contact[0] as usize, contact[1] as usize))
                    .or_default() += 1;
            }
            counts
        };
        let native_indices = indices(&native_geometry);
        let candidate_indices = indices(&candidate_geometry);
        for pair in native_indices
            .keys()
            .chain(candidate_indices.keys())
            .collect::<BTreeSet<_>>()
        {
            let native = native_indices.get(pair).copied().unwrap_or(0);
            let candidate = candidate_indices.get(pair).copied().unwrap_or(0);
            if native != candidate {
                println!(
                    "PARITY_CONTACT_GEOM_INDEX_COUNT\t{pair:?}\tnative {native}\tcandidate {candidate}"
                );
            }
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_NEWTON_DIRECTION").is_some() {
        let direction = candidate.newton_direction_trace();
        let rust_terms = candidate.newton_terms_trace();
        let mut gradient_probe = reference.make_trial()?;
        gradient_probe.forward()?;
        let (
            native_momentum,
            native_smooth,
            native_constraint,
            native_gradient,
            native_row_gradient,
            native_row_residual,
        ) = gradient_probe.primal_newton_terms_trace();
        for row in 0..native_row_gradient
            .len()
            .min(native_row_residual.len())
            .min(6)
        {
            let rust_gradient = rust_terms
                .3
                .iter()
                .find(|(index, _)| *index == row)
                .map(|(_, value)| *value)
                .unwrap_or_default();
            let rust_residual = rust_terms
                .4
                .iter()
                .find(|(index, _)| *index == row)
                .map(|(_, value)| *value)
                .unwrap_or_default();
            println!(
                "PARITY_NEWTON_ROW_DETAIL\t{row}\tnative_gradient={:.17e}\tRust_gradient={rust_gradient:.17e}\tnative_residual={:.17e}\tRust_residual={rust_residual:.17e}",
                native_row_gradient[row], native_row_residual[row]
            );
        }
        if !rust_terms.0.is_empty() {
            let term_delta = |native: &[f64], rust: &[(usize, f64)], sign: f64| {
                rust.iter()
                    .map(|(dof, value)| (native[*dof] - sign * value).abs())
                    .fold(0.0_f64, f64::max)
            };
            let momentum_delta = term_delta(&native_momentum, &rust_terms.0, 1.);
            let smooth_delta = term_delta(&native_smooth, &rust_terms.1, 1.);
            let constraint_delta = term_delta(&native_constraint, &rust_terms.2, -1.);
            let gradient = rust_terms
                .0
                .iter()
                .zip(&rust_terms.1)
                .zip(&rust_terms.2)
                .map(|(((dof, momentum), (_, smooth)), (_, constraint))| {
                    (*dof, momentum - smooth + constraint)
                })
                .collect::<Vec<_>>();
            let differences = gradient
                .iter()
                .map(|(dof, value)| (native_gradient[*dof] - value).abs())
                .collect::<Vec<_>>();
            let gradient_delta = differences.iter().copied().fold(0.0_f64, f64::max);
            let row_differences = rust_terms
                .3
                .iter()
                .map(|(row, rust)| (native_row_gradient[*row] - rust).abs())
                .collect::<Vec<_>>();
            if env::var_os("MUJOCO_PARITY_TRACE_NEWTON_ROWS").is_some() {
                let native_metadata = native.constraint_metadata_trace();
                let rust_row_gradient = rust_terms.3.iter().copied().collect::<BTreeMap<_, _>>();
                let rust_row_residual = rust_terms.4.iter().copied().collect::<BTreeMap<_, _>>();
                let mut rows = rust_terms
                    .3
                    .iter()
                    .map(|(row, value)| (*row, (native_row_gradient[*row] - value).abs()))
                    .collect::<Vec<_>>();
                rows.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (row, delta) in rows.into_iter().take(12) {
                    println!(
                        "PARITY_NEWTON_ROW_DELTA\t{row}\tdelta={delta:.17e}\tgradient={:.17e}/{:.17e}\tresidual={:.17e}/{:.17e}\tmetadata={:?}",
                        native_row_gradient[row],
                        rust_row_gradient[&row],
                        native_row_residual[row],
                        rust_row_residual.get(&row).copied().unwrap_or_default(),
                        native_metadata.get(row)
                    );
                }
                let native_jacobian = native.constraint_jacobian_trace();
                let rust_jacobian = candidate.constraint_jacobian_trace();
                let nv = candidate.state(State::Velocity).len();
                if native_jacobian.len() == rust_jacobian.len() && nv > 0 {
                    let mut dofs = rust_terms
                        .2
                        .iter()
                        .map(|(dof, value)| (*dof, (native_constraint[*dof] + value).abs()))
                        .collect::<Vec<_>>();
                    dofs.sort_by(|a, b| b.1.total_cmp(&a.1));
                    if let Some(&(dof, total_delta)) = dofs.first() {
                        let native_metadata = native.constraint_metadata_trace();
                        let mut contributions = rust_terms
                            .3
                            .iter()
                            .map(|(row, rust_row)| {
                                let native_value =
                                    -native_jacobian[row * nv + dof] * native_row_gradient[*row];
                                let rust_value = rust_jacobian[row * nv + dof] * rust_row;
                                (
                                    *row,
                                    native_value,
                                    rust_value,
                                    (native_value + rust_value).abs(),
                                )
                            })
                            .collect::<Vec<_>>();
                        contributions.sort_by(|a, b| b.3.total_cmp(&a.3));
                        println!(
                            "PARITY_NEWTON_DOF_CONSTRAINT\t{dof}\ttotal_delta={total_delta:.17e}\trows={:?}",
                            contributions
                                .into_iter()
                                .take(12)
                                .map(|(row, native_value, rust_value, delta)| (
                                    row,
                                    native_value,
                                    rust_value,
                                    delta,
                                    native_jacobian[row * nv + dof],
                                    rust_jacobian[row * nv + dof],
                                    native_row_gradient[row],
                                    rust_row_gradient.get(&row).copied().unwrap_or_default(),
                                    native_metadata.get(row)
                                ))
                                .collect::<Vec<_>>()
                        );
                    }
                }
                let native_names = native.contact_geom_names_trace();
                let native_geometry = native.contact_geometry_trace();
                let rust_names = candidate.contact_geom_names_trace();
                let rust_geometry = candidate.contact_geometry_trace();
                for contact in [32, 33, 36, 37] {
                    println!(
                        "PARITY_NEWTON_CONTACT_GEOM\t{contact}\tnative_name={:?}\tnative={:?}\tRust_name={:?}\tRust={:?}",
                        native_names.get(contact),
                        native_geometry.get(contact * 9..contact * 9 + 9),
                        rust_names.get(contact),
                        rust_geometry.get(contact * 9..contact * 9 + 9)
                    );
                }
            }
            let row_delta = row_differences.iter().copied().fold(0.0_f64, f64::max);
            let row_index = row_differences
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(index, _)| rust_terms.3[index].0)
                .unwrap_or(0);
            let row_gradient_residual_native = native_row_residual[row_index];
            let row_gradient_residual_rust = rust_terms
                .4
                .iter()
                .find(|(row, _)| *row == row_index)
                .map(|(_, value)| *value)
                .unwrap_or_default();
            let residual_differences = rust_terms
                .4
                .iter()
                .map(|(row, rust)| (native_row_residual[*row] - rust).abs())
                .collect::<Vec<_>>();
            let residual_delta = residual_differences.iter().copied().fold(0.0_f64, f64::max);
            let residual_index = residual_differences
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(index, _)| rust_terms.4[index].0)
                .unwrap_or(0);
            let max_index = differences
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(index, _)| index)
                .unwrap_or(0);
            println!(
                "PARITY_NEWTON_TERMS\tmomentum={momentum_delta:.17e}\tsmooth={smooth_delta:.17e}\tconstraint={constraint_delta:.17e}\tgradient={gradient_delta:.17e}\tdof={}\tnative={:.17e}\tRust={:.17e}\trow_gradient={row_delta:.17e}\trow={}\tnative={:.17e}\tRust={:.17e}\tthat_row_residual_delta={:.17e}\tnative={:.17e}\tRust={:.17e}\tmax_row_residual={residual_delta:.17e}\trow={residual_index}\tnative={:.17e}\tRust={:.17e}",
                gradient[max_index].0,
                native_gradient[gradient[max_index].0],
                gradient[max_index].1,
                row_index,
                native_row_gradient[row_index],
                rust_terms
                    .3
                    .iter()
                    .find(|(row, _)| *row == row_index)
                    .map(|(_, value)| *value)
                    .unwrap_or_default(),
                (row_gradient_residual_native - row_gradient_residual_rust).abs(),
                row_gradient_residual_native,
                row_gradient_residual_rust,
                native_row_residual[residual_index],
                rust_terms
                    .4
                    .iter()
                    .find(|(row, _)| *row == residual_index)
                    .map(|(_, value)| *value)
                    .unwrap_or_default()
            );
            let nv = candidate.state(State::Velocity).len();
            let native_jacobian = native.constraint_jacobian_trace();
            let rust_jacobian = candidate.constraint_jacobian_trace();
            if native_jacobian.len() == rust_jacobian.len() && nv > 0 {
                let (native_jacobian_ref, rust_jacobian_ref) = (&native_jacobian, &rust_jacobian);
                let max_jacobian = rust_terms
                    .3
                    .iter()
                    .flat_map(|(row, _)| {
                        (0..nv).map(move |column| {
                            let index = row * nv + column;
                            (index, native_jacobian_ref[index], rust_jacobian_ref[index])
                        })
                    })
                    .max_by(|(_, a, b), (_, c, d)| (a - b).abs().total_cmp(&(c - d).abs()));
                if let Some((index, native_value, rust_value)) = max_jacobian {
                    let row = index / nv;
                    let column = index % nv;
                    let native_metadata = native.constraint_metadata_trace();
                    let rust_metadata = candidate.constraint_metadata_trace();
                    let rust_row_gradient = rust_terms
                        .3
                        .iter()
                        .find(|(candidate_row, _)| *candidate_row == row)
                        .map(|(_, value)| *value)
                        .unwrap_or_default();
                    println!(
                        "PARITY_NEWTON_JACOBIAN_MAX\trow={row}\tcolumn={column}\tnative={native_value:.17e}\tRust={rust_value:.17e}\tnative_metadata={:?}\tRust_metadata={:?}\tnative_row_gradient={:.17e}\tRust_row_gradient={rust_row_gradient:.17e}\tgradient_contribution_delta={:.17e}",
                        native_metadata.get(row),
                        rust_metadata.get(row),
                        native_row_gradient[row],
                        (native_value * native_row_gradient[row] - rust_value * rust_row_gradient)
                            .abs()
                    );
                }
            }
        }
        if !direction.is_empty() {
            let native_step = native.readouts()[0]
                .1
                .iter()
                .zip(native.smooth_acceleration_trace())
                .map(|(acceleration, smooth)| acceleration - smooth)
                .collect::<Vec<_>>();
            let candidate_step = candidate.readouts()[0]
                .1
                .iter()
                .zip(candidate.smooth_acceleration_trace())
                .map(|(acceleration, smooth)| acceleration - smooth)
                .collect::<Vec<_>>();
            let native_warmstart = native.state(State::Warmstart);
            let candidate_warmstart = candidate.state(State::Warmstart);
            let native_warmstart_step = native.readouts()[0]
                .1
                .iter()
                .zip(&native_warmstart)
                .map(|(acceleration, warmstart)| acceleration - warmstart)
                .collect::<Vec<_>>();
            let candidate_warmstart_step = candidate.readouts()[0]
                .1
                .iter()
                .zip(&candidate_warmstart)
                .map(|(acceleration, warmstart)| acceleration - warmstart)
                .collect::<Vec<_>>();
            let direction_norm = direction
                .iter()
                .map(|(_, value)| value * value)
                .sum::<f64>();
            let projection = |step: &[f64]| {
                direction
                    .iter()
                    .map(|(dof, value)| step[*dof] * value)
                    .sum::<f64>()
                    / direction_norm
            };
            let native_alpha = projection(&native_step);
            let candidate_alpha = projection(&candidate_step);
            let native_warmstart_alpha = projection(&native_warmstart_step);
            let candidate_warmstart_alpha = projection(&candidate_warmstart_step);
            let native_direction_residual = direction
                .iter()
                .map(|(dof, value)| (native_step[*dof] - native_alpha * value).abs())
                .fold(0.0_f64, f64::max);
            let native_warmstart_residual = direction
                .iter()
                .map(|(dof, value)| {
                    (native_warmstart_step[*dof] - native_warmstart_alpha * value).abs()
                })
                .fold(0.0_f64, f64::max);
            let native_island_step = direction
                .iter()
                .map(|(dof, _)| native_step[*dof])
                .collect::<Vec<_>>();
            let candidate_island_step = direction
                .iter()
                .map(|(dof, _)| candidate_step[*dof])
                .collect::<Vec<_>>();
            println!(
                "PARITY_NEWTON_DIRECTION\tdofs={}..{}\tsmooth_base_alpha={native_alpha:.17e}/{candidate_alpha:.17e}\twarmstart_base_alpha={native_warmstart_alpha:.17e}/{candidate_warmstart_alpha:.17e}\tnative_step_residual={native_direction_residual:.17e}\tnative_warmstart_residual={native_warmstart_residual:.17e}\taccepted_step_delta={}",
                direction.first().unwrap().0,
                direction.last().unwrap().0,
                largest_difference(
                    "accepted Newton step",
                    &native_island_step,
                    &candidate_island_step
                )
            );
        } else {
            println!(
                "PARITY_NEWTON_DIRECTION\tno captured Rust Newton direction ({} entries)",
                direction.len()
            );
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_CG_FACTOR").is_some() {
        let native_factor = native.cg_preconditioner_factor_trace();
        let candidate_factor = candidate.cg_preconditioner_factor_trace();
        println!(
            "PARITY_CG_FACTOR\t{}",
            largest_difference("qH/qLD", &native_factor, &candidate_factor)
        );
        if let Some((index, (&native_value, &candidate_value))) = native_factor
            .iter()
            .zip(&candidate_factor)
            .enumerate()
            .find(|(_, (native, candidate))| native.to_bits() != candidate.to_bits())
        {
            let nv = native.state(State::Velocity).len();
            let location = if index >= nv * nv {
                format!("qHDiagInv[{}]", index - nv * nv)
            } else {
                format!("qH[{},{}]", index / nv, index % nv)
            };
            println!(
                "PARITY_CG_FACTOR_FIRST\t{location}\tindex={index}\tnative={native_value:.17e}\tRust={candidate_value:.17e}"
            );
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_FLEX_METRIC").is_some() {
        let native_metric = native.discrete_flex_metric_trace();
        let candidate_metric = candidate.discrete_flex_metric_trace();
        let native_by_coordinate: BTreeMap<_, _> = native_metric
            .iter()
            .map(|&(row, column, value)| ((row, column), value))
            .collect();
        let candidate_by_coordinate: BTreeMap<_, _> = candidate_metric
            .iter()
            .map(|&(row, column, value)| ((row, column), value))
            .collect();
        let coordinates: BTreeSet<_> = native_by_coordinate
            .keys()
            .chain(candidate_by_coordinate.keys())
            .copied()
            .collect();
        let differences: Vec<_> = coordinates
            .into_iter()
            .filter_map(|coordinate| {
                let native = native_by_coordinate.get(&coordinate).copied().unwrap_or(0.);
                let candidate = candidate_by_coordinate
                    .get(&coordinate)
                    .copied()
                    .unwrap_or(0.);
                (native.to_bits() != candidate.to_bits()).then_some((
                    coordinate,
                    native,
                    candidate,
                    (native - candidate).abs(),
                ))
            })
            .collect();
        let max_abs_difference = differences
            .iter()
            .map(|(_, _, _, delta)| *delta)
            .fold(0.0_f64, f64::max);
        println!(
            "PARITY_FLEX_METRIC\tnative_entries={}\tRust_entries={}\tfirst_mismatch={:?}\tdiffering_values={}\tmax_abs_difference={max_abs_difference:.17e}",
            native_metric.len(),
            candidate_metric.len(),
            differences.first().map(|(coordinate, ..)| coordinate),
            differences.len()
        );
        assert!(
            differences.is_empty(),
            "assembled flex stiffness differs from upstream: {differences:?}"
        );
        for ((row, column), native, candidate, delta) in differences.iter().take(12) {
            println!(
                "PARITY_FLEX_METRIC_DIFF\t({row},{column})\tnative={native:.17e}\tRust={candidate:.17e}\tabs_diff={delta:.3e}"
            );
        }
        let mut largest_differences = differences.clone();
        largest_differences.sort_by(|a, b| b.3.total_cmp(&a.3));
        for ((row, column), native, candidate, delta) in largest_differences.iter().take(8) {
            println!(
                "PARITY_FLEX_METRIC_LARGEST\t({row},{column})\tnative={native:.17e}\tRust={candidate:.17e}\tabs_diff={delta:.3e}"
            );
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_CONE_HESSIAN").is_some() {
        for (id, dimension, hessian) in native.contact_hessians_trace() {
            println!("PARITY_NATIVE_CONTACT_HESSIAN\t{id}\t{dimension}\t{hessian:?}");
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_FOLDED").is_some() {
        println!("PARITY_NATIVE_FOLDED\t{:?}", native.folded_flex_trace());
    }
    if env::var_os("MUJOCO_PARITY_TRACE_EVERY_STEP").is_some() {
        println!(
            "PARITY_PREFLIGHT\t{}",
            largest_difference("qacc", native.readouts()[0].1, candidate.readouts()[0].1)
        );
        let native_body_weights = native.body_inverse_weight_trace();
        let candidate_body_weights = candidate.body_inverse_weight_trace();
        println!(
            "PARITY_BODY_INVWEIGHT\t{}",
            largest_difference(
                "body_invweight0",
                &native_body_weights,
                &candidate_body_weights
            )
        );
        println!(
            "PARITY_DISCRETE_METRIC_DIAGONAL\t{}",
            largest_difference(
                "efm_sdiag",
                &native.discrete_metric_diagonal_trace(),
                &candidate.discrete_metric_diagonal_trace()
            )
        );
        if env::var_os("MUJOCO_PARITY_TRACE_REFERENCE_FACTOR").is_some() {
            let native_input = native.reference_factor_input_trace();
            let candidate_input = candidate.reference_factor_input_trace();
            println!(
                "PARITY_REFERENCE_FACTOR_INPUT\t{}",
                largest_difference("sparse M input", &native_input, &candidate_input)
            );
            if let Some((index, (native, rust_value))) = native_input
                .iter()
                .zip(&candidate_input)
                .enumerate()
                .find(|(_, (native, rust_value))| native.to_bits() != rust_value.to_bits())
            {
                println!(
                    "PARITY_REFERENCE_FACTOR_INPUT_FIRST\tindex={index}\trow_col={:?}\tnative={native:.17e}\tRust={rust_value:.17e}\tlengths={}/{}",
                    candidate
                        .reference_factor_input_layout_trace()
                        .get(index * 2..index * 2 + 2),
                    native_input.len(),
                    candidate_input.len()
                );
            }
            let native_factor = native.reference_factor_trace();
            let candidate_factor = candidate.reference_factor_trace();
            println!(
                "PARITY_REFERENCE_FACTOR\t{}",
                largest_difference("qLD + qLDiagInv", &native_factor, &candidate_factor)
            );
            if let Some((index, (native, candidate))) = native_factor
                .iter()
                .zip(&candidate_factor)
                .enumerate()
                .find(|(_, (native, candidate))| native.to_bits() != candidate.to_bits())
            {
                println!(
                    "PARITY_REFERENCE_FACTOR_FIRST\tindex={index}\tnative={native:.17e}\tRust={candidate:.17e}\tlengths={}/{}",
                    native_factor.len(),
                    candidate_factor.len()
                );
            }
        }
        if env::var_os("MUJOCO_PARITY_TRACE_CRB_PROBE").is_some() {
            let native_mass = native.mass_matrix_trace();
            let runtime_mass = candidate.mass_matrix_trace();
            let crb_mass = candidate.crb_mass_matrix_probe();
            println!(
                "PARITY_CRB_MASS_PROBE\t{}",
                largest_difference("native CRB mass", &native_mass, &crb_mass)
            );
            println!(
                "PARITY_CRB_VS_RUNTIME_MASS\t{}",
                largest_difference("Rust CRB vs runtime mass", &crb_mass, &runtime_mass)
            );
            if native_mass.len() == crb_mass.len() && native_mass.len() == runtime_mass.len() {
                let index = (0..native_mass.len())
                    .max_by(|&a, &b| {
                        (native_mass[a] - runtime_mass[a])
                            .abs()
                            .total_cmp(&(native_mass[b] - runtime_mass[b]).abs())
                    })
                    .unwrap_or(0);
                println!(
                    "PARITY_CRB_MASS_AT_RUNTIME_MAX\tindex={index}\tnative={:.17e}\tRust_runtime={:.17e}\tRust_CRB={:.17e}",
                    native_mass[index], runtime_mass[index], crb_mass[index]
                );
            }
        }
        let native_body_names = native.body_names_trace();
        let candidate_body_names = candidate.body_names_trace();
        let native_body_masses = native.body_mass_trace();
        let candidate_body_masses = candidate.body_mass_trace();
        let native_body_simple = native.body_simple_trace();
        let candidate_body_simple = candidate.body_simple_trace();
        let native_compiled_inertia = native.compiled_body_inertia_trace();
        let candidate_compiled_inertia = candidate.compiled_body_inertia_trace();
        if env::var_os("MUJOCO_PARITY_TRACE_REFERENCE_FACTOR").is_some() {
            let body = 1;
            let start = body * 12;
            let end = (start + 12).min(native_compiled_inertia.len());
            println!(
                "PARITY_REFERENCE_BODY1_INERTIA\tnative={:?}\tRust={:?}",
                &native_compiled_inertia[start..end],
                &candidate_compiled_inertia[start..end]
            );
        }
        println!(
            "PARITY_COMPILED_BODY_INERTIA\t{}",
            largest_difference(
                "compiled body inertial frame [ipos, iquat, inertia, mass, root]",
                &native_compiled_inertia,
                &candidate_compiled_inertia
            )
        );
        if let Some((index, delta)) = native_compiled_inertia
            .iter()
            .zip(&candidate_compiled_inertia)
            .enumerate()
            .map(|(index, (a, b))| (index, (a - b).abs()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            const FIELD: [&str; 12] = [
                "ipos.x",
                "ipos.y",
                "ipos.z",
                "iquat.w",
                "iquat.x",
                "iquat.y",
                "iquat.z",
                "inertia.x",
                "inertia.y",
                "inertia.z",
                "mass",
                "root",
            ];
            let body = index / FIELD.len();
            println!(
                "PARITY_COMPILED_BODY_INERTIA_MAX\tbody {body} native_name {:?} candidate_name {:?} field {} native {:.17e} candidate {:.17e} abs_diff {:.3e}",
                native_body_names.get(body),
                candidate_body_names.get(body),
                FIELD[index % FIELD.len()],
                native_compiled_inertia[index],
                candidate_compiled_inertia[index],
                delta
            );
        }
        let mut body_weight_deltas = native_body_weights
            .iter()
            .zip(&candidate_body_weights)
            .enumerate()
            .map(|(index, (a, b))| (index, (a - b).abs()))
            .collect::<Vec<_>>();
        body_weight_deltas.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (index, delta) in body_weight_deltas.into_iter().take(8) {
            let body = index / 2;
            println!(
                "PARITY_BODY_INVWEIGHT_ENTRY\tbody {body} native_name {:?} candidate_name {:?} {}\tnative {:.17e}\tcandidate {:.17e}\tabs_diff {:.3e}",
                native_body_names.get(body),
                candidate_body_names.get(body),
                if index % 2 == 0 {
                    "translation"
                } else {
                    "rotation"
                },
                native_body_weights[index],
                candidate_body_weights[index],
                delta
            );
        }
        let mut body_mass_deltas = native_body_masses
            .iter()
            .zip(&candidate_body_masses)
            .enumerate()
            .map(|(body, (a, b))| (body, (a - b).abs()))
            .collect::<Vec<_>>();
        body_mass_deltas.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (body, delta) in body_mass_deltas.into_iter().take(8) {
            println!(
                "PARITY_BODY_MASS\tbody {body} native_name {:?} candidate_name {:?}\tnative {:.17e}\tcandidate {:.17e}\tabs_diff {:.3e}",
                native_body_names.get(body),
                candidate_body_names.get(body),
                native_body_masses[body],
                candidate_body_masses[body],
                delta
            );
        }
        for (body, (&native_simple, &candidate_simple)) in native_body_simple
            .iter()
            .zip(&candidate_body_simple)
            .enumerate()
        {
            if native_simple != candidate_simple {
                println!(
                    "PARITY_BODY_SIMPLE\tbody {body} native_name {:?} candidate_name {:?}\tnative {native_simple}\tcandidate {candidate_simple}",
                    native_body_names.get(body),
                    candidate_body_names.get(body)
                );
            }
        }
        println!(
            "PARITY_SOLVER_ITERATIONS\tnative {:?}\tcandidate {:?}",
            native.solver_iterations_trace(),
            candidate.solver_iterations_trace()
        );
        let native_improvements = native.solver_improvement_trace();
        let candidate_improvements = candidate.solver_improvement_trace();
        for (island, (native, candidate)) in native_improvements
            .iter()
            .zip(&candidate_improvements)
            .enumerate()
        {
            let first = native
                .iter()
                .zip(candidate)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            let max_delta = native
                .iter()
                .zip(candidate)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let first_values = first.map(|index| (native[index], candidate[index]));
            println!(
                "PARITY_SOLVER_IMPROVEMENT\tisland {island}\tnative {}\tcandidate {}\tfirst unequal {first:?} {first_values:?}\tmax delta {max_delta:.3e}",
                native.len(),
                candidate.len()
            );
        }
        println!(
            "PARITY_SMOOTH\t{}",
            largest_difference(
                "qacc_smooth",
                native.smooth_acceleration_trace(),
                candidate.smooth_acceleration_trace()
            )
        );
        let effective_probe = native.smooth_acceleration_trace().to_vec();
        let native_effective = native.effective_metric_product_trace(&effective_probe);
        let candidate_effective = candidate.effective_metric_product_trace(&effective_probe);
        println!(
            "PARITY_EFFECTIVE_OPERATOR\t{}",
            largest_difference("(M+K)qacc_smooth", &native_effective, &candidate_effective)
        );
        if env::var_os("MUJOCO_PARITY_TRACE_FLEX_METRIC").is_some()
            && let Some((index, (&native_value, &candidate_value))) = native_effective
                .iter()
                .zip(&candidate_effective)
                .enumerate()
                .find(|(_, (native, candidate))| native.to_bits() != candidate.to_bits())
        {
            println!(
                "PARITY_EFFECTIVE_OPERATOR_FIRST\tdof={index}\tnative={native_value:.17e}\tRust={candidate_value:.17e}"
            );
        }
        let native_pcg_product = native.effective_pcg_product_trace(&effective_probe);
        let candidate_pcg_product = candidate.effective_pcg_product_trace(&effective_probe);
        println!(
            "PARITY_EFFECTIVE_PCG_OPERATOR\t{}",
            largest_difference(
                "PCG A*qacc_smooth",
                &native_pcg_product,
                &candidate_pcg_product
            )
        );
        if env::var_os("MUJOCO_PARITY_TRACE_FLEX_METRIC").is_some()
            && let Some((index, (&native_value, &candidate_value))) = native_pcg_product
                .iter()
                .zip(&candidate_pcg_product)
                .enumerate()
                .find(|(_, (native, candidate))| native.to_bits() != candidate.to_bits())
        {
            println!(
                "PARITY_EFFECTIVE_PCG_OPERATOR_FIRST\tdof={index}\tnative={native_value:.17e}\tRust={candidate_value:.17e}"
            );
        }
        if env::var_os("MUJOCO_PARITY_TRACE_FLEX_METRIC").is_some() {
            let probe = (0..effective_probe.len())
                .map(|index| match index % 7 {
                    0 => 1.0e8,
                    1 => 1.,
                    2 => -1.0e8,
                    3 => -1.,
                    4 => 1.0e-8,
                    5 => -1.0e-8,
                    _ => (index as f64 * 0.618_033_988_749_894_8).sin(),
                })
                .collect::<Vec<_>>();
            let native_product = native.effective_metric_product_trace(&probe);
            let candidate_product = candidate.effective_pcg_product_trace(&probe);
            let first = native_product
                .iter()
                .zip(&candidate_product)
                .position(|(native, candidate)| native.to_bits() != candidate.to_bits());
            let max_delta = native_product
                .iter()
                .zip(&candidate_product)
                .map(|(native, candidate)| (native - candidate).abs())
                .fold(0.0_f64, f64::max);
            println!(
                "PARITY_EFFECTIVE_PCG_SENSITIVE_PROBE\tfirst_mismatch={first:?}\tmax_delta={max_delta:.17e}"
            );
            if let Some(index) = first {
                println!(
                    "PARITY_EFFECTIVE_PCG_SENSITIVE_FIRST\tdof={index}\tnative={:.17e}\tRust={:.17e}",
                    native_product[index], candidate_product[index]
                );
            }
        }
        let native_rhs = native.effective_metric_rhs_trace();
        let candidate_rhs = candidate.effective_metric_rhs_trace();
        println!(
            "PARITY_EFFECTIVE_RHS\t{}",
            largest_difference("qfrc_eff", &native_rhs, &candidate_rhs)
        );
        if env::var_os("MUJOCO_PARITY_TRACE_FLEX_METRIC").is_some() {
            let norm_squared =
                |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>();
            println!(
                "PARITY_EFFECTIVE_RHS_NORM2\tnative={:.17e}\tRust={:.17e}\tmjMINVAL=1.00000000000000008e-15",
                norm_squared(&native_rhs),
                norm_squared(&candidate_rhs)
            );
        }
        let native_preconditioned = native.effective_preconditioner_trace(&native_rhs);
        let candidate_preconditioned = candidate.effective_preconditioner_trace(&native_rhs);
        println!(
            "PARITY_EFFECTIVE_PRECONDITIONER\t{}",
            largest_difference(
                "effPrec(qfrc_eff)",
                &native_preconditioned,
                &candidate_preconditioned
            )
        );
        println!(
            "PARITY_EFFECTIVE_PRECONDITIONER_VALUES\tnative {:?}\tcandidate {:?}",
            native_preconditioned, candidate_preconditioned
        );
        if env::var_os("MUJOCO_PARITY_TRACE_PRECONDITIONER_INVERSE").is_some() {
            let native_inverse = native.effective_preconditioner_inverse_trace();
            let candidate_inverse = candidate.effective_preconditioner_inverse_trace();
            println!(
                "PARITY_EFFECTIVE_PRECONDITIONER_INVERSE\t{}",
                largest_difference("effPrec basis matrix", &native_inverse, &candidate_inverse)
            );
        }
        let native_smooth_force = native.smooth_force_components_trace();
        let candidate_smooth_force = candidate.smooth_force_components_trace();
        let nv = native.state(State::Velocity).len();
        for (index, name) in ["bias", "passive", "applied", "actuator"]
            .iter()
            .enumerate()
        {
            let start = index * nv;
            let end = start + nv;
            println!(
                "PARITY_SMOOTH_FORCE_{name}\t{}",
                largest_difference(
                    name,
                    &native_smooth_force[start..end],
                    &candidate_smooth_force[start..end]
                )
            );
        }
        println!(
            "PARITY_MASS_MATRIX\t{}",
            largest_difference(
                "qM",
                &native.mass_matrix_trace(),
                &candidate.mass_matrix_trace()
            )
        );
        println!(
            "PARITY_CONSTRAINT_FORCE\t{}",
            largest_difference(
                "efc_force",
                native.constraint_force_trace(),
                candidate.constraint_force_trace()
            )
        );
        let native_residual = native.constraint_residual_trace();
        let candidate_residual = candidate.constraint_residual_trace();
        println!(
            "PARITY_CONSTRAINT_RESIDUAL\t{}",
            largest_difference("Jqacc-aref", &native_residual, &candidate_residual)
        );
        if let Some((row, delta)) = native_residual
            .iter()
            .zip(&candidate_residual)
            .enumerate()
            .map(|(row, (a, b))| (row, (a - b).abs()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            println!(
                "PARITY_CONSTRAINT_RESIDUAL_ROW\t{row}\tmax delta {delta:.3e}\tnative {:.17e}\tcandidate {:.17e}",
                native_residual[row], candidate_residual[row]
            );
        }
        let native_generalized_force = native.generalized_constraint_force_trace();
        let candidate_generalized_force = candidate.generalized_constraint_force_trace();
        println!(
            "PARITY_GENERALIZED_CONSTRAINT_FORCE\t{}",
            largest_difference(
                "qfrc_constraint",
                &native_generalized_force,
                &candidate_generalized_force
            )
        );
        let native_forces = native.constraint_force_trace();
        let candidate_forces = candidate.constraint_force_trace();
        if let Ok(rows) = env::var("MUJOCO_PARITY_TRACE_CONSTRAINT_ROWS") {
            let native_reference = native.constraint_reference_trace();
            let candidate_reference = candidate.constraint_reference_trace();
            let native_metadata = native.constraint_metadata_trace();
            let candidate_metadata = candidate.constraint_metadata_trace();
            let native_diagonal = native.constraint_diagonal_trace();
            let candidate_diagonal = candidate.constraint_diagonal_trace();
            let native_regularizer = native.constraint_regularizer_trace();
            let candidate_regularizer = candidate.constraint_regularizer_trace();
            let native_metric = native.constraint_metric_diagonal_trace();
            let candidate_metric = candidate.constraint_metric_diagonal_trace();
            let native_impedance = native.constraint_impedance_trace();
            let candidate_impedance = candidate.constraint_impedance_trace();
            for row in rows
                .split(',')
                .filter_map(|value| value.trim().parse::<usize>().ok())
            {
                println!(
                    "PARITY_DETAIL_CONSTRAINT_ROW\t{row}\tnative metadata={:?} force={:?} residual={:?} aref={:?} impedance={:?} R={:?} D={:?} diagA={:?}\tcandidate metadata={:?} force={:?} residual={:?} aref={:?} impedance={:?} R={:?} D={:?} diagA={:?}",
                    native_metadata.get(row),
                    native_forces.get(row),
                    native_residual.get(row),
                    native_reference.get(row),
                    native_impedance.get(row),
                    native_regularizer.get(row),
                    native_diagonal.get(row),
                    native_metric.get(row),
                    candidate_metadata.get(row),
                    candidate_forces.get(row),
                    candidate_residual.get(row),
                    candidate_reference.get(row),
                    candidate_impedance.get(row),
                    candidate_regularizer.get(row),
                    candidate_diagonal.get(row),
                    candidate_metric.get(row)
                );
            }
        }
        if env::var_os("MUJOCO_PARITY_TRACE_NEWTON").is_some() {
            println!(
                "PARITY_TRACE_FORCE_HEAD\tnative {:?}\tcandidate {:?}",
                &native_forces[..native_forces.len().min(8)],
                &candidate_forces[..candidate_forces.len().min(8)]
            );
        }
        if let Some(index) = native_forces
            .iter()
            .zip(candidate_forces)
            .enumerate()
            .max_by(|(_, (a, b)), (_, (c, d))| (*a - *b).abs().total_cmp(&(*c - *d).abs()))
            .map(|(index, _)| index)
        {
            let native_meta = native.constraint_metadata_trace();
            let candidate_meta = candidate.constraint_metadata_trace();
            println!(
                "PARITY_CONSTRAINT_FORCE_ROW\t{index}\tnative {}\tcandidate {}",
                native_meta.get(index).map_or("missing", String::as_str),
                candidate_meta.get(index).map_or("missing", String::as_str)
            );
            println!(
                "PARITY_CONSTRAINT_FORCE_ROW_RESIDUAL\t{index}\tnative {:.17e}\tcandidate {:.17e}\tdelta {:.3e}",
                native_residual[index],
                candidate_residual[index],
                native_residual[index] - candidate_residual[index]
            );
            let nv = native.state(State::Velocity).len();
            let native_jacobian = native.constraint_jacobian_trace();
            let candidate_jacobian = candidate.constraint_jacobian_trace();
            let native_qacc = native.readouts()[0].1;
            let candidate_qacc = candidate.readouts()[0].1;
            let native_row = &native_jacobian[index * nv..(index + 1) * nv];
            let candidate_row = &candidate_jacobian[index * nv..(index + 1) * nv];
            let dot = |a: &[f64], b: &[f64]| {
                let mut lanes = [0.; 4];
                let mut column = 0;
                while column + 4 <= a.len() {
                    for lane in 0..4 {
                        lanes[lane] += a[column + lane] * b[column + lane];
                    }
                    column += 4;
                }
                let mut sum = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
                for i in column..a.len() {
                    sum += a[i] * b[i];
                }
                sum
            };
            println!(
                "PARITY_CONSTRAINT_FORCE_ROW_DECOMPOSE\t{index}\tJnative*qacc_native {:.17e}\tJnative*qacc_rust {:.17e}\tJrust*qacc_native {:.17e}\tJrust*qacc_rust {:.17e}\taref native {:.17e}\taref rust {:.17e}",
                dot(native_row, native_qacc),
                dot(native_row, candidate_qacc),
                dot(candidate_row, native_qacc),
                dot(candidate_row, candidate_qacc),
                native.constraint_reference_trace()[index],
                candidate.constraint_reference_trace()[index]
            );
        }
        let native_contact_geometry = native.contact_geometry_trace();
        let candidate_contact_geometry = candidate.contact_geometry_trace();
        let native_contact_names = native.contact_geom_names_trace();
        let candidate_contact_names = candidate.contact_geom_names_trace();
        let contact_pair_counts = |names: &[String]| {
            let mut counts = BTreeMap::<(String, String), usize>::new();
            for pair in names.chunks_exact(2) {
                *counts
                    .entry((pair[0].clone(), pair[1].clone()))
                    .or_default() += 1;
            }
            counts
        };
        let native_pairs = contact_pair_counts(&native_contact_names);
        let candidate_pairs = contact_pair_counts(&candidate_contact_names);
        println!(
            "PARITY_CONTACT_COUNTS\tnative {}\tcandidate {}",
            native_contact_geometry.len() / 9,
            candidate_contact_geometry.len() / 9
        );
        for pair in native_pairs
            .keys()
            .chain(candidate_pairs.keys())
            .collect::<BTreeSet<_>>()
        {
            let native_count = native_pairs.get(pair).copied().unwrap_or(0);
            let candidate_count = candidate_pairs.get(pair).copied().unwrap_or(0);
            if native_count != candidate_count {
                println!(
                    "PARITY_CONTACT_PAIR_COUNT\t{:?}\tnative {}\tcandidate {}",
                    pair, native_count, candidate_count
                );
            }
        }
        println!(
            "PARITY_CONTACT_GEOMETRY\t{}",
            largest_difference(
                "contact_geometry",
                &native_contact_geometry,
                &candidate_contact_geometry
            )
        );
        println!(
            "PARITY_CONTACT_GEOM_TRANSFORMS\t{}",
            largest_difference(
                "contact_geom_transform",
                &native.contact_geom_transform_trace(),
                &candidate.contact_geom_transform_trace()
            )
        );
        let native_contacts = native_contact_geometry.chunks_exact(9).collect::<Vec<_>>();
        let candidate_contacts = candidate_contact_geometry
            .chunks_exact(9)
            .collect::<Vec<_>>();
        for index in 0..native_contacts.len().max(candidate_contacts.len()) {
            let native = native_contacts.get(index);
            let candidate = candidate_contacts.get(index);
            println!(
                "PARITY_CONTACT\t{index}\t{:?}\t{:?}\t{native:?}\t{candidate:?}",
                native_contact_names.get(2 * index..2 * index + 2),
                candidate_contact_names.get(2 * index..2 * index + 2)
            );
        }
    }
    let controls: Vec<_> = (0..native.state(State::Control).len())
        .map(|index| if index % 2 == 0 { 0.04 } else { -0.04 })
        .collect();
    let checkpoints: Vec<_> = if env::var_os("MUJOCO_PARITY_TRACE_EVERY_STEP").is_some()
        || env::var_os("MUJOCO_PARITY_TRACE_UNTIL").is_some()
    {
        let last = env::var("MUJOCO_PARITY_TRACE_UNTIL")
            .ok()
            .and_then(|step| step.parse::<usize>().ok())
            .unwrap_or(100)
            .min(100);
        (0..=last).collect()
    } else {
        CHECKPOINTS.to_vec()
    };
    let mut previous = 0;
    for checkpoint in checkpoints {
        for step in previous..checkpoint {
            if env::var("MUJOCO_PARITY_TRACE_FORCE_NATIVE_STATE_AT_STEP")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                == Some(step)
            {
                for state in [
                    State::Position,
                    State::Velocity,
                    State::Warmstart,
                    State::Activation,
                    State::Plastic,
                ] {
                    candidate.set_state(state, &native.state(state))?;
                }
                native.forward()?;
                candidate.forward()?;
                if env::var_os("MUJOCO_PARITY_TRACE_NEWTON_DIRECTION").is_some() {
                    let mut gradient_probe = reference.make_trial()?;
                    for state in [
                        State::Position,
                        State::Velocity,
                        State::Warmstart,
                        State::Activation,
                        State::Plastic,
                    ] {
                        gradient_probe.set_state(state, &native.state(state))?;
                    }
                    gradient_probe.forward()?;
                    let (
                        native_momentum,
                        native_smooth,
                        native_constraint,
                        native_gradient,
                        native_row_gradient,
                        native_row_residual,
                    ) = gradient_probe.primal_newton_terms_trace();
                    let rust_terms = candidate.newton_terms_trace();
                    let component_delta = |native: &[f64], rust: &[(usize, f64)], sign: f64| {
                        rust.iter()
                            .map(|(dof, value)| (native[*dof] - sign * value).abs())
                            .fold(0.0_f64, f64::max)
                    };
                    let row_delta = |native: &[f64], rust: &[(usize, f64)]| {
                        rust.iter()
                            .map(|(row, value)| (native[*row] - value).abs())
                            .fold(0.0_f64, f64::max)
                    };
                    let constraint_entry = rust_terms
                        .2
                        .iter()
                        .map(|(dof, value)| (*dof, native_constraint[*dof], -*value))
                        .max_by(|left, right| {
                            (left.1 - left.2)
                                .abs()
                                .total_cmp(&(right.1 - right.2).abs())
                        });
                    println!(
                        "PARITY_FORCED_NEWTON_COMPONENTS\tstep={}\tmomentum={:.17e}\tsmooth={:.17e}\tconstraint={:.17e}\tconstraint_entry={constraint_entry:?}\tgradient={:.17e}\trow_gradient={:.17e}\trow_residual={:.17e}",
                        step + 1,
                        component_delta(&native_momentum, &rust_terms.0, 1.),
                        component_delta(&native_smooth, &rust_terms.1, 1.),
                        component_delta(&native_constraint, &rust_terms.2, -1.),
                        component_delta(
                            &native_gradient,
                            &rust_terms
                                .0
                                .iter()
                                .zip(&rust_terms.1)
                                .zip(&rust_terms.2)
                                .map(|(((dof, momentum), (_, smooth)), (_, constraint))| (
                                    *dof,
                                    momentum - smooth + constraint
                                ))
                                .collect::<Vec<_>>(),
                            1.
                        ),
                        row_delta(&native_row_gradient, &rust_terms.3),
                        row_delta(&native_row_residual, &rust_terms.4),
                    );
                }
                if env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some() {
                    let native_rne = native.rne_input_trace();
                    let candidate_rne = candidate.rne_input_trace();
                    let body_count = native_rne.len() / 16;
                    let cvel_width = body_count * 6;
                    println!(
                        "PARITY_FORCED_RNE_INPUTS\tstep={}\tcvel {}\tcinert {}",
                        step + 1,
                        largest_difference(
                            "cvel",
                            &native_rne[..cvel_width],
                            &candidate_rne[..cvel_width],
                        ),
                        largest_difference(
                            "cinert",
                            &native_rne[cvel_width..],
                            &candidate_rne[cvel_width..],
                        ),
                    );
                    println!(
                        "PARITY_FORCED_RNE_DOF\tstep={}\t{}",
                        step + 1,
                        largest_difference(
                            "cdof",
                            &native.spatial_dof_trace(),
                            &candidate.spatial_dof_trace(),
                        ),
                    );
                    let native_rne_acc = native.rne_acceleration_trace();
                    let candidate_rne_acc = candidate.rne_acceleration_trace();
                    let cacc_difference = native_rne_acc
                        .iter()
                        .zip(&candidate_rne_acc)
                        .enumerate()
                        .max_by(|(_, (a, b)), (_, (c, d))| {
                            (**a - **b).abs().total_cmp(&(**c - **d).abs())
                        })
                        .map(|(index, (a, b))| {
                            let body = index / 6;
                            format!(
                                "entry={index} body={body} names={:?}/{:?} native={a:.17e} Rust={b:.17e}",
                                native.body_names_trace().get(body),
                                candidate.body_names_trace().get(body),
                            )
                        })
                        .unwrap_or_else(|| "no entries".into());
                    println!(
                        "PARITY_FORCED_RNE_ACCEL\tstep={}\t{}",
                        step + 1,
                        cacc_difference,
                    );
                    let rhs = native.effective_metric_rhs_trace();
                    let native_z = native.effective_preconditioner_trace(&rhs);
                    let candidate_z = candidate.effective_preconditioner_trace(&rhs);
                    let native_ap = native.effective_pcg_product_trace(&native_z);
                    let candidate_ap = candidate.effective_pcg_product_trace(&native_z);
                    let native_forces = native.smooth_force_components_trace();
                    let candidate_forces = candidate.smooth_force_components_trace();
                    let native_rod_forces = native.rod_chain_force_components_trace();
                    let candidate_rod_forces = candidate.rod_chain_force_components_trace();
                    let nv = rhs.len();
                    for (component, name) in ["bias", "passive", "applied", "actuator"]
                        .into_iter()
                        .enumerate()
                    {
                        let start = component * nv;
                        let end = start + nv;
                        println!(
                            "PARITY_FORCED_PCG_FORCE\tstep={}\t{} {}",
                            step + 1,
                            name,
                            largest_difference(
                                name,
                                &native_forces[start..end],
                                &candidate_forces[start..end]
                            )
                        );
                    }
                    let native_bias = &native_forces[..nv];
                    println!(
                        "PARITY_FORCED_RNE_BIAS\tstep={}\t{}",
                        step + 1,
                        largest_difference("bias", native_bias, &candidate.rne_bias_trace()),
                    );
                    println!(
                        "PARITY_FORCED_PCG_ROD_FORCE\tstep={}\tdof28 spring={:.17e}/{:.17e} damper={:.17e}/{:.17e}",
                        step + 1,
                        native_rod_forces[28],
                        candidate_rod_forces[28],
                        native_rod_forces[nv + 28],
                        candidate_rod_forces[nv + 28]
                    );
                    println!(
                        "PARITY_FORCED_PCG_STEP\tstep={}\trhs {}\tpreconditioner {}\tA*z {}",
                        step + 1,
                        largest_difference("rhs", &rhs, &candidate.effective_metric_rhs_trace()),
                        largest_difference("z", &native_z, &candidate_z),
                        largest_difference("A*z", &native_ap, &candidate_ap)
                    );
                }
                let (native_lambda, native_age) = native.ipc_trace_state();
                candidate.set_ipc_trace_state(&native_lambda, &native_age);
                let native_flex_positions = native.flex_position_trace();
                let candidate_flex_positions = candidate.flex_position_trace();
                println!(
                    "PARITY_FORCE_NATIVE_STATE\tstep={}\tqpos {}\tqvel {}\tplastic {}\tipc {}\tflex_x {}\tsmooth_qacc {}",
                    step + 1,
                    largest_difference(
                        "qpos",
                        &native.state(State::Position),
                        &candidate.state(State::Position)
                    ),
                    largest_difference(
                        "qvel",
                        &native.state(State::Velocity),
                        &candidate.state(State::Velocity)
                    ),
                    largest_difference(
                        "plastic",
                        &native.state(State::Plastic),
                        &candidate.state(State::Plastic)
                    ),
                    largest_difference(
                        "ipc_lambda",
                        &native_lambda,
                        &candidate.ipc_trace_state().0
                    ),
                    largest_difference("flex_x", &native_flex_positions, &candidate_flex_positions),
                    largest_difference(
                        "smooth_qacc",
                        native.smooth_acceleration_trace(),
                        candidate.smooth_acceleration_trace()
                    )
                );
                println!(
                    "PARITY_FORCED_STATE_FORWARD\tstep={}\tqacc {}\tsmooth {}\tforce {}\tresidual {}\tmetric_diagonal {}\tdiscrete_diagonal {}\titerations {:?}/{:?}",
                    step + 1,
                    largest_difference("qacc", native.readouts()[0].1, candidate.readouts()[0].1),
                    largest_difference(
                        "qacc_smooth",
                        native.smooth_acceleration_trace(),
                        candidate.smooth_acceleration_trace()
                    ),
                    largest_difference(
                        "efc_force",
                        native.constraint_force_trace(),
                        candidate.constraint_force_trace()
                    ),
                    largest_difference(
                        "Jqacc-aref",
                        &native.constraint_residual_trace(),
                        &candidate.constraint_residual_trace()
                    ),
                    largest_difference(
                        "efc_AR_diag",
                        &native.constraint_metric_diagonal_trace(),
                        &candidate.constraint_metric_diagonal_trace()
                    ),
                    largest_difference(
                        "discrete_metric_diag",
                        &native.discrete_metric_diagonal_trace(),
                        &candidate.discrete_metric_diagonal_trace()
                    ),
                    native.solver_iterations_trace(),
                    candidate.solver_iterations_trace()
                );
                let native_improvements = native.solver_improvement_trace();
                let candidate_improvements = candidate.solver_improvement_trace();
                for (island, (native, candidate)) in native_improvements
                    .iter()
                    .zip(&candidate_improvements)
                    .enumerate()
                {
                    let first = native
                        .iter()
                        .zip(candidate)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    let max_delta = native
                        .iter()
                        .zip(candidate)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    println!(
                        "PARITY_FORCED_SOLVER_IMPROVEMENT\tstep={}\tisland {}\tnative {}\tRust {}\tfirst unequal {:?}\tmax delta {:.3e}",
                        step + 1,
                        island,
                        native.len(),
                        candidate.len(),
                        first.map(|index| (index, native[index], candidate[index])),
                        max_delta,
                    );
                }
                let native_mass = native.mass_matrix_trace();
                let candidate_mass = candidate.mass_matrix_trace();
                let mass_differences = native_mass
                    .iter()
                    .zip(&candidate_mass)
                    .enumerate()
                    .filter(|(_, (native, rust))| native.to_bits() != rust.to_bits())
                    .collect::<Vec<_>>();
                println!(
                    "PARITY_FORCED_QM_ULPS\tstep={}\tcount {}\tfirst {:?}",
                    step + 1,
                    mass_differences.len(),
                    mass_differences
                        .iter()
                        .take(12)
                        .map(|(index, (native, rust))| (*index, **native, **rust))
                        .collect::<Vec<_>>()
                );
                println!(
                    "PARITY_FORCED_STATE_MATRIX\tstep={}\tmass {}\tjacobian {}\taref {}\tposition_velocity {}",
                    step + 1,
                    largest_difference("qM", &native_mass, &candidate_mass),
                    largest_difference(
                        "efc_J",
                        &native.constraint_jacobian_trace(),
                        &candidate.constraint_jacobian_trace()
                    ),
                    largest_difference(
                        "efc_aref",
                        &native.constraint_reference_trace(),
                        &candidate.constraint_reference_trace()
                    ),
                    largest_difference(
                        "efc_pos_vel",
                        &native
                            .constraint_position_velocity_trace()
                            .0
                            .into_iter()
                            .chain(native.constraint_position_velocity_trace().1)
                            .collect::<Vec<_>>(),
                        &candidate
                            .constraint_position_velocity_trace()
                            .0
                            .into_iter()
                            .chain(candidate.constraint_position_velocity_trace().1)
                            .collect::<Vec<_>>()
                    )
                );
                println!(
                    "PARITY_FORCED_STATE_CONSTRAINT_PARAMETERS\tstep={}\tregularizer {}\tdiagonal {}\timpedance {}",
                    step + 1,
                    largest_difference(
                        "efc_R",
                        &native.constraint_regularizer_trace(),
                        &candidate.constraint_regularizer_trace()
                    ),
                    largest_difference(
                        "efc_D",
                        &native.constraint_diagonal_trace(),
                        &candidate.constraint_diagonal_trace()
                    ),
                    largest_difference(
                        "efc_impedance",
                        &native.constraint_impedance_trace(),
                        &candidate.constraint_impedance_trace()
                    )
                );
                for (native_id, native_dim, native_hessian) in native.contact_hessians_trace() {
                    println!(
                        "PARITY_FORCED_NATIVE_CONTACT_HESSIAN\tstep={}\tcontact={native_id}\tdim={native_dim}\t{:?}",
                        step + 1,
                        native_hessian
                    );
                }
                let native_aref = native.constraint_reference_trace();
                let candidate_aref = candidate.constraint_reference_trace();
                let (native_position, native_velocity) =
                    native.constraint_position_velocity_trace();
                let (candidate_position, candidate_velocity) =
                    candidate.constraint_position_velocity_trace();
                let native_metadata = native.constraint_metadata_trace();
                let candidate_metadata = candidate.constraint_metadata_trace();
                let mut reported_rows = 0;
                for row in 0..native_aref.len().max(candidate_aref.len()) {
                    let differs = native_aref.get(row).map(|value| value.to_bits())
                        != candidate_aref.get(row).map(|value| value.to_bits())
                        || native_position.get(row).map(|value| value.to_bits())
                            != candidate_position.get(row).map(|value| value.to_bits())
                        || native_velocity.get(row).map(|value| value.to_bits())
                            != candidate_velocity.get(row).map(|value| value.to_bits());
                    if differs && reported_rows < 16 {
                        println!(
                            "PARITY_FORCED_CONSTRAINT_ROW\tstep={}\trow={}\tmetadata={:?}/{:?}\tposition={:?}/{:?}\tvelocity={:?}/{:?}\taref={:?}/{:?}",
                            step + 1,
                            row,
                            native_metadata.get(row),
                            candidate_metadata.get(row),
                            native_position.get(row),
                            candidate_position.get(row),
                            native_velocity.get(row),
                            candidate_velocity.get(row),
                            native_aref.get(row),
                            candidate_aref.get(row)
                        );
                        reported_rows += 1;
                    }
                }
                let effective_probe = native.smooth_acceleration_trace().to_vec();
                println!(
                    "PARITY_FORCED_STATE_EFFECTIVE_OPERATOR\tstep={}\t{}",
                    step + 1,
                    largest_difference(
                        "(M+K)qacc_smooth",
                        &native.effective_metric_product_trace(&effective_probe),
                        &candidate.effective_metric_product_trace(&effective_probe)
                    )
                );
                println!(
                    "PARITY_FORCED_STATE_PCG_OPERATOR\tstep={}\t{}",
                    step + 1,
                    largest_difference(
                        "PCG A*qacc_smooth",
                        &native.effective_pcg_product_trace(&effective_probe),
                        &candidate.effective_pcg_product_trace(&effective_probe)
                    )
                );
                let native_rhs = native.effective_metric_rhs_trace();
                let candidate_rhs = candidate.effective_metric_rhs_trace();
                let candidate_probe = candidate.smooth_acceleration_trace().to_vec();
                let native_residual = native
                    .effective_metric_product_trace(&effective_probe)
                    .into_iter()
                    .zip(&native_rhs)
                    .map(|(product, rhs)| product - rhs)
                    .collect::<Vec<_>>();
                let candidate_residual = candidate
                    .effective_metric_product_trace(&candidate_probe)
                    .into_iter()
                    .zip(&candidate_rhs)
                    .map(|(product, rhs)| product - rhs)
                    .collect::<Vec<_>>();
                let norm =
                    |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>().sqrt();
                println!(
                    "PARITY_FORCED_STATE_EFFECTIVE_RHS\tstep={}\trhs {}\tnative_residual {:.17e}\tcandidate_residual {:.17e}",
                    step + 1,
                    largest_difference("qfrc_eff", &native_rhs, &candidate_rhs),
                    norm(&native_residual),
                    norm(&candidate_residual)
                );
                let native_smooth = native.smooth_force_components_trace();
                let candidate_smooth = candidate.smooth_force_components_trace();
                let nv = native.state(State::Velocity).len();
                for (index, name) in ["bias", "passive", "applied", "actuator"]
                    .into_iter()
                    .enumerate()
                {
                    let start = index * nv;
                    let end = start + nv;
                    println!(
                        "PARITY_FORCED_STATE_SMOOTH_{name}\tstep={}\t{}",
                        step + 1,
                        largest_difference(
                            name,
                            &native_smooth[start..end],
                            &candidate_smooth[start..end]
                        )
                    );
                }
            }
            let collision_trace_step = env::var("MUJOCO_PARITY_TRACE_PRESTEP_AT_STEP")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(1);
            if step == collision_trace_step
                && env::var_os("MUJOCO_PARITY_TRACE_PRESTEP_COLLISION").is_some()
                && let Ok(pair) = env::var("MUJOCO_PARITY_TRACE_CONTACT_PAIR")
                && let Some((first, second)) = pair.split_once(',').and_then(|(first, second)| {
                    Some((first.parse::<usize>().ok()?, second.parse::<usize>().ok()?))
                })
            {
                if env::var_os("MUJOCO_PARITY_TRACE_FORCE_NATIVE_QPOS").is_some() {
                    candidate.set_state(State::Position, &native.state(State::Position))?;
                }
                if env::var_os("MUJOCO_PARITY_TRACE_FORCE_NATIVE_QVEL").is_some() {
                    candidate.set_state(State::Velocity, &native.state(State::Velocity))?;
                }
                if env::var_os("MUJOCO_PARITY_TRACE_FORCE_NATIVE_WARMSTART").is_some() {
                    candidate.set_state(State::Warmstart, &native.state(State::Warmstart))?;
                }
                native.forward()?;
                candidate.forward()?;
                println!(
                    "PARITY_PRESTEP_STATE\tqpos {}\tqvel {}\tqacc {}",
                    largest_difference(
                        "qpos",
                        &native.state(State::Position),
                        &candidate.state(State::Position)
                    ),
                    largest_difference(
                        "qvel",
                        &native.state(State::Velocity),
                        &candidate.state(State::Velocity)
                    ),
                    largest_difference("qacc", native.readouts()[0].1, candidate.readouts()[0].1)
                );
                let trace_pair = |label: &str, trial: &dyn Trial| {
                    println!(
                        "PARITY_PRESTEP_WITNESS\t{label}\t{:?}",
                        trial.narrowphase_witness_trace([first, second])
                    );
                    for (index, contact) in
                        trial.contact_geometry_trace().chunks_exact(9).enumerate()
                    {
                        if contact[0] as usize == first && contact[1] as usize == second {
                            println!("PARITY_PRESTEP_CONTACT\t{label}\t{index}\t{contact:?}");
                        }
                    }
                };
                trace_pair("native", &native);
                trace_pair("candidate", &candidate);
            }
            if step == 0 {
                native.control(&controls)?;
                candidate.control(&controls)?;
                if env::var_os("MUJOCO_PARITY_TRACE_CONTROLLED_FORWARD").is_some() {
                    native.forward()?;
                    candidate.forward()?;
                    let native_rhs = native.effective_metric_rhs_trace();
                    let candidate_rhs = candidate.effective_metric_rhs_trace();
                    let first_rhs_mismatch = native_rhs
                        .iter()
                        .zip(&candidate_rhs)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    let native_preconditioned = native.effective_preconditioner_trace(&native_rhs);
                    let candidate_preconditioned =
                        candidate.effective_preconditioner_trace(&native_rhs);
                    if env::var_os("MUJOCO_PARITY_TRACE_CG_VECTOR").is_some() {
                        let native_diagonal = native.effective_metric_diagonal_trace();
                        let candidate_diagonal = candidate.effective_metric_diagonal_trace();
                        println!(
                            "PARITY_PCG_DIAGONAL\t{}",
                            largest_difference("efm_diag", &native_diagonal, &candidate_diagonal)
                        );
                        for (dof, (&native_value, &rust_value)) in native_diagonal
                            .iter()
                            .zip(&candidate_diagonal)
                            .enumerate()
                            .filter(|(_, (native, rust))| native.to_bits() != rust.to_bits())
                            .take(12)
                        {
                            println!(
                                "PARITY_PCG_DIAGONAL_DIFF\tdof={dof}\tnative={native_value:.17e}\tRust={rust_value:.17e}"
                            );
                        }
                        let native_ap = native.effective_pcg_product_trace(&native_preconditioned);
                        let candidate_ap =
                            candidate.effective_pcg_product_trace(&native_preconditioned);
                        println!(
                            "PARITY_INITIAL_PCG_PRODUCT\t{}",
                            largest_difference("A*z", &native_ap, &candidate_ap)
                        );
                        if let Some((dof, (&native_value, &rust_value))) = native_ap
                            .iter()
                            .zip(&candidate_ap)
                            .enumerate()
                            .find(|(_, (native, rust))| native.to_bits() != rust.to_bits())
                        {
                            println!(
                                "PARITY_INITIAL_PCG_PRODUCT_FIRST\tdof={dof}\tnative={native_value:.17e}\tRust={rust_value:.17e}\tulp_delta={}",
                                native_value.to_bits().abs_diff(rust_value.to_bits())
                            );
                        }
                        let mut operator_differences = Vec::new();
                        for column in 0..native_preconditioned.len() {
                            let mut basis = vec![0.; native_preconditioned.len()];
                            basis[column] = 1.;
                            let native_column = native.effective_pcg_product_trace(&basis);
                            let rust_column = candidate.effective_pcg_product_trace(&basis);
                            for row in 0..basis.len() {
                                let a = native_column[row];
                                let b = rust_column[row];
                                if a.to_bits() != b.to_bits() {
                                    operator_differences.push((row, column, a, b));
                                }
                            }
                        }
                        println!(
                            "PARITY_PCG_OPERATOR_BASIS\tdifferent_entries={}	first={:?}",
                            operator_differences.len(),
                            operator_differences.first()
                        );
                        for (row, column, native_value, rust_value) in
                            operator_differences.iter().take(12)
                        {
                            println!(
                                "PARITY_PCG_OPERATOR_BASIS_DIFF\t({row},{column})\tnative={native_value:.17e}\tRust={rust_value:.17e}"
                            );
                        }
                    }
                    let native_qh_solved = native.qh_solve_trace(&native_rhs);
                    let candidate_qh_solved = candidate.qh_solve_trace(&native_rhs);
                    println!(
                        "PARITY_QH_SOLVE\\t{}",
                        largest_difference("qH solve", &native_qh_solved, &candidate_qh_solved)
                    );
                    for (dof, (native_value, rust_value)) in native_qh_solved
                        .iter()
                        .zip(&candidate_qh_solved)
                        .enumerate()
                        .filter(|(_, (native_value, rust_value))| {
                            native_value.to_bits() != rust_value.to_bits()
                        })
                        .take(8)
                    {
                        println!(
                            "PARITY_QH_SOLVE_DIFF\\tdof={dof}\\tnative={native_value:.17e}\\tRust={rust_value:.17e}"
                        );
                    }
                    let first_preconditioner_mismatch = native_preconditioned
                        .iter()
                        .zip(&candidate_preconditioned)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    if env::var_os("MUJOCO_PARITY_TRACE_QH_COMPONENTS").is_some() {
                        for (dof, (native_value, rust_value)) in native_preconditioned
                            .iter()
                            .zip(&candidate_preconditioned)
                            .enumerate()
                            .filter(|(_, (native_value, rust_value))| {
                                native_value.to_bits() != rust_value.to_bits()
                            })
                            .take(12)
                        {
                            println!(
                                "PARITY_PRECONDITIONER_DIFF\\tdof={dof}\\tnative={native_value:.17e}\\tRust={rust_value:.17e}"
                            );
                        }
                        for dof in 57..76.min(native_preconditioned.len()) {
                            println!(
                                "PARITY_ROD_PRECONDITIONER\\tdof={dof}\\tnative={:.17e}\\tRust={:.17e}",
                                native_preconditioned[dof], candidate_preconditioned[dof]
                            );
                        }
                    }
                    let native_factor = native.cg_preconditioner_factor_trace();
                    let candidate_factor = candidate.cg_preconditioner_factor_trace();
                    let first_factor_mismatch = native_factor
                        .iter()
                        .zip(&candidate_factor)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    let native_diagonal = native.discrete_metric_diagonal_trace();
                    let candidate_diagonal = candidate.discrete_metric_diagonal_trace();
                    let first_diagonal_mismatch = native_diagonal
                        .iter()
                        .zip(&candidate_diagonal)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    let native_mass = native.mass_matrix_trace();
                    let candidate_mass = candidate.mass_matrix_trace();
                    let first_mass_mismatch = native_mass
                        .iter()
                        .zip(&candidate_mass)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    if env::var_os("MUJOCO_PARITY_TRACE_QH_COMPONENTS").is_some() {
                        println!(
                            "PARITY_ROD_STATE\\t{}",
                            largest_difference(
                                "plastic",
                                &native.plastic_trace(),
                                &candidate.plastic_trace()
                            )
                        );
                        println!(
                            "PARITY_ROD_DOF_AXES\\t{}",
                            largest_difference(
                                "dof axes",
                                &native.dof_axis_trace(),
                                &candidate.dof_axis_trace()
                            )
                        );
                        let native_rod_weights = native.rod_chain_weights_trace(0);
                        let candidate_rod_weights = candidate.rod_chain_weights_trace(0);
                        let native_rod_frames = native.rod_chain_frame_trace(0);
                        let candidate_rod_frames = candidate.rod_chain_frame_trace(0);
                        println!(
                            "PARITY_ROD_VERTICES\\t{}",
                            largest_difference(
                                "flex vertex positions",
                                &native.flex_position_trace(),
                                &candidate.flex_position_trace()
                            )
                        );
                        println!(
                            "PARITY_ROD_FRAMES\\t{}",
                            largest_difference(
                                "rod frames",
                                &native_rod_frames,
                                &candidate_rod_frames
                            )
                        );
                        for (index, (native_value, rust_value)) in native_rod_frames
                            .iter()
                            .zip(&candidate_rod_frames)
                            .enumerate()
                        {
                            if native_value.to_bits() != rust_value.to_bits() {
                                println!(
                                    "PARITY_ROD_FRAME_DIFF\\tindex={index}\\tnative={native_value:.17e}\\tRust={rust_value:.17e}"
                                );
                                if index > 40 {
                                    break;
                                }
                            }
                        }
                        let native_rod_angles = native.rod_chain_angles_trace(0);
                        let candidate_rod_angles = candidate.rod_chain_angles_trace(0);
                        println!(
                            "PARITY_ROD_TWIST_ANGLES\\t{}",
                            largest_difference(
                                "rod twist angles",
                                &native_rod_angles,
                                &candidate_rod_angles
                            )
                        );
                        println!(
                            "PARITY_ROD_TWIST_ANGLE_VALUES\\tnative={:?}\\tRust={:?}",
                            &native_rod_angles[..native_rod_angles.len().min(5)],
                            &candidate_rod_angles[..candidate_rod_angles.len().min(5)]
                        );
                        println!(
                            "PARITY_ROD_CHAIN_WEIGHTS\\t{}",
                            largest_difference(
                                "rod-chain Wk/Wd",
                                &native_rod_weights,
                                &candidate_rod_weights
                            )
                        );
                        let rod_weight_diffs = native_rod_weights
                            .iter()
                            .zip(&candidate_rod_weights)
                            .enumerate()
                            .filter_map(|(index, (native_value, rust_value))| {
                                (native_value.to_bits() != rust_value.to_bits()).then_some((
                                    index,
                                    *native_value,
                                    *rust_value,
                                ))
                            })
                            .collect::<Vec<_>>();
                        println!(
                            "PARITY_ROD_CHAIN_WEIGHT_SUMMARY\\tdifferent_values={}/{}",
                            rod_weight_diffs.len(),
                            native_rod_weights.len()
                        );
                        for (index, native_value, rust_value) in rod_weight_diffs.iter().take(8) {
                            println!(
                                "PARITY_ROD_CHAIN_WEIGHT_DIFF\\tindex={index}\\tnative={native_value:.17e}\\tRust={rust_value:.17e}"
                            );
                        }
                        let body_names = native.body_names_trace();
                        let body_transform_diffs = body_names
                            .iter()
                            .enumerate()
                            .filter_map(|(body, name)| {
                                let native_transform = native.body_transform_trace(body);
                                let rust_transform = candidate.body_transform_trace(body);
                                native_transform
                                    .iter()
                                    .zip(&rust_transform)
                                    .any(|(a, b)| a.to_bits() != b.to_bits())
                                    .then(|| {
                                        (
                                            body,
                                            name,
                                            largest_difference(
                                                "body transform",
                                                &native_transform,
                                                &rust_transform,
                                            ),
                                        )
                                    })
                            })
                            .collect::<Vec<_>>();
                        println!(
                            "PARITY_ROD_BODY_TRANSFORM_SUMMARY\\tdiffering_bodies={}/{}",
                            body_transform_diffs.len(),
                            body_names.len()
                        );
                        for (body, name, difference) in body_transform_diffs.iter().take(12) {
                            println!(
                                "PARITY_ROD_BODY_TRANSFORM\\tbody={body}\\tname={name}\\t{difference}"
                            );
                        }
                        let nv = native.state(State::Velocity).len();
                        let native_sdiag = native.discrete_metric_diagonal_trace();
                        let candidate_base = candidate.discrete_metric_base_trace();
                        let native_k = native
                            .discrete_flex_metric_trace()
                            .into_iter()
                            .filter_map(|(row, column, value)| {
                                (row == column).then_some((row, value))
                            })
                            .collect::<BTreeMap<_, _>>();
                        let candidate_k = candidate
                            .discrete_flex_diagonal_trace()
                            .iter()
                            .copied()
                            .enumerate()
                            .collect::<BTreeMap<_, _>>();
                        if env::var_os("MUJOCO_PARITY_TRACE_ROD_K").is_some() {
                            for (&dof, &value) in &candidate_k {
                                if value != 0. {
                                    println!("PARITY_RUST_FLEX_DIAGONAL\t{dof}\t{value:.17e}");
                                }
                            }
                        }
                        let candidate_qh = candidate.discrete_qh_diagonal_trace();
                        let mut differing = Vec::new();
                        for dof in 0..nv {
                            if native_factor[dof * nv + dof].to_bits()
                                == candidate_factor[dof * nv + dof].to_bits()
                            {
                                continue;
                            }
                            let nm = native_mass[dof * nv + dof];
                            let cm = candidate_mass[dof * nv + dof];
                            let nk = native_k.get(&dof).copied().unwrap_or(0.);
                            let ck = candidate_k.get(&dof).copied().unwrap_or(0.);
                            let native_qh = (nm + native_sdiag[dof]) + nk;
                            let rust_qh = candidate_qh[dof];
                            if native_qh.to_bits() != rust_qh.to_bits() {
                                differing.push((
                                    dof,
                                    nm,
                                    native_sdiag[dof],
                                    nk,
                                    native_qh,
                                    cm,
                                    candidate_base[dof],
                                    ck,
                                    rust_qh,
                                ));
                            }
                        }
                        println!(
                            "PARITY_QH_COMPONENT_SUMMARY\tdiffering_diagonals={}",
                            differing.len()
                        );
                        for (dof, nm, ns, nk, nq, cm, cb, ck, cq) in differing.iter().take(16) {
                            println!(
                                "PARITY_QH_COMPONENT\tdof={dof}\tnative_M={nm:.17e}\tnative_sdiag={ns:.17e}\tnative_K={nk:.17e}\tnative_sum={nq:.17e}\tRust_M={cm:.17e}\tRust_base={cb:.17e}\tRust_K={ck:.17e}\tRust_sum={cq:.17e}"
                            );
                        }
                    }
                    println!(
                        "PARITY_CONTROLLED_FORWARD\tqacc {}\tsmooth {}\teffective_rhs_first={first_rhs_mismatch:?}\tpreconditioner_first={first_preconditioner_mismatch:?}\tfactor_first={first_factor_mismatch:?}\tdiagonal_first={first_diagonal_mismatch:?}\tmass_first={first_mass_mismatch:?}\teffective_rhs_norm2={:.17e}\tpreconditioner24={:?}/{:?}\titerations {:?}/{:?}",
                        largest_difference(
                            "qacc",
                            native.readouts()[0].1,
                            candidate.readouts()[0].1
                        ),
                        largest_difference(
                            "qacc_smooth",
                            native.smooth_acceleration_trace(),
                            candidate.smooth_acceleration_trace()
                        ),
                        native_rhs.iter().map(|value| value * value).sum::<f64>(),
                        native_preconditioned.get(24),
                        candidate_preconditioned.get(24),
                        native.solver_iterations_trace(),
                        candidate.solver_iterations_trace()
                    );
                    if env::var_os("MUJOCO_PARITY_TRACE_FLEX_METRIC").is_some() {
                        let native_x = native.smooth_acceleration_trace().to_vec();
                        let rust_x = candidate.smooth_acceleration_trace().to_vec();
                        let native_a_native_x = native.effective_pcg_product_trace(&native_x);
                        let rust_a_native_x = candidate.effective_pcg_product_trace(&native_x);
                        let native_a_rust_x = native.effective_pcg_product_trace(&rust_x);
                        let rust_a_rust_x = candidate.effective_pcg_product_trace(&rust_x);
                        println!(
                            "PARITY_CONTROLLED_OPERATOR_NATIVE_X\t{}",
                            largest_difference(
                                "A_native*x_native vs A_Rust*x_native",
                                &native_a_native_x,
                                &rust_a_native_x
                            )
                        );
                        println!(
                            "PARITY_CONTROLLED_OPERATOR_RUST_X\t{}",
                            largest_difference(
                                "A_native*x_Rust vs A_Rust*x_Rust",
                                &native_a_rust_x,
                                &rust_a_rust_x
                            )
                        );
                        for (label, product, rhs) in [
                            ("native", &native_a_native_x, &native_rhs),
                            ("Rust", &rust_a_rust_x, &candidate_rhs),
                        ] {
                            let max_residual = product
                                .iter()
                                .zip(rhs)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max);
                            println!(
                                "PARITY_CONTROLLED_OPERATOR_RESIDUAL\t{label}\tmax_abs={max_residual:.17e}"
                            );
                        }
                    }
                    if let Some(index) = first_rhs_mismatch {
                        println!(
                            "PARITY_CONTROLLED_FORWARD_RHS_FIRST\tdof={index}\tnative={:.17e}\tRust={:.17e}",
                            native_rhs[index], candidate_rhs[index]
                        );
                    }
                    if let Some(index) = first_preconditioner_mismatch {
                        println!(
                            "PARITY_CONTROLLED_FORWARD_PRECONDITIONER_FIRST\tdof={index}\tnative={:.17e}\tRust={:.17e}",
                            native_preconditioned[index], candidate_preconditioned[index]
                        );
                    }
                    if let Some(index) = first_factor_mismatch {
                        println!(
                            "PARITY_CONTROLLED_FORWARD_FACTOR_FIRST\tindex={index}\tnative={:.17e}\tRust={:.17e}",
                            native_factor[index], candidate_factor[index]
                        );
                    }
                    let factor_mismatches = native_factor
                        .iter()
                        .zip(&candidate_factor)
                        .enumerate()
                        .filter(|(_, (native, rust))| native.to_bits() != rust.to_bits())
                        .collect::<Vec<_>>();
                    let nv = native.state(State::Velocity).len();
                    println!(
                        "PARITY_CONTROLLED_FORWARD_FACTOR_SUMMARY\tdiffering_values={}/{}\tfirst_indices={:?}",
                        factor_mismatches.len(),
                        native_factor.len(),
                        factor_mismatches
                            .iter()
                            .take(12)
                            .map(|(index, _)| *index)
                            .collect::<Vec<_>>()
                    );
                    for (index, (native_value, rust_value)) in
                        factor_mismatches.into_iter().take(12)
                    {
                        let location = if index >= nv * nv {
                            format!("qHDiagInv[{}]", index - nv * nv)
                        } else {
                            format!("qH[{},{}]", index / nv, index % nv)
                        };
                        println!(
                            "PARITY_CONTROLLED_FORWARD_FACTOR_DIFF\t{location}\tnative={:.17e}\tRust={:.17e}",
                            native_value, rust_value
                        );
                    }
                    if let Some(index) = first_diagonal_mismatch {
                        println!(
                            "PARITY_CONTROLLED_FORWARD_DIAGONAL_FIRST\tdof={index}\tnative={:.17e}\tRust={:.17e}",
                            native_diagonal[index], candidate_diagonal[index]
                        );
                    }
                    let factor_layout = candidate.reference_factor_input_layout_trace();
                    let reconstruct_diagonal = |factor: &[f64]| {
                        let inverse = &factor[nv * nv..];
                        let mut diagonal =
                            inverse.iter().map(|value| 1. / value).collect::<Vec<_>>();
                        for row in (0..nv).rev() {
                            for descendant in (row + 1..nv).rev() {
                                let has_column = factor_layout
                                    .chunks_exact(2)
                                    .any(|pair| pair == [descendant, row]);
                                if has_column {
                                    let l = factor[descendant * nv + row];
                                    diagonal[row] += l * l / inverse[descendant];
                                }
                            }
                        }
                        diagonal
                    };
                    let native_reconstructed = reconstruct_diagonal(&native_factor);
                    let candidate_reconstructed = reconstruct_diagonal(&candidate_factor);
                    println!(
                        "PARITY_CONTROLLED_FORWARD_REFACTORED_DIAGONAL\t{}",
                        largest_difference(
                            "native factor reconstructed input",
                            &native_reconstructed,
                            &candidate_reconstructed
                        )
                    );
                    if let Some(index) = native_reconstructed
                        .iter()
                        .zip(&candidate_reconstructed)
                        .position(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        println!(
                            "PARITY_CONTROLLED_FORWARD_REFACTORED_DIAGONAL_FIRST\tdof={index}\tnative={:.17e}\tRust={:.17e}",
                            native_reconstructed[index], candidate_reconstructed[index]
                        );
                    }
                    for (dof, (&native_value, &rust_value)) in native_reconstructed
                        .iter()
                        .zip(&candidate_reconstructed)
                        .enumerate()
                        .filter(|(_, (native, rust))| native.to_bits() != rust.to_bits())
                        .take(8)
                    {
                        println!(
                            "PARITY_CONTROLLED_FORWARD_REFACTORED_DIAGONAL_DIFF\tdof={dof}\tnative={native_value:.17e}\tRust={rust_value:.17e}\tulp_delta={}",
                            native_value.to_bits().abs_diff(rust_value.to_bits())
                        );
                    }
                }
            }
            native.step()?;
            candidate
                .step()
                .map_err(|error| format!("step {}: {error}", step + 1))?;
        }
        if env::var_os("MUJOCO_PARITY_TRACE_EVERY_STEP").is_some() {
            for (state, field) in [
                (State::Position, "qpos"),
                (State::Velocity, "qvel"),
                (State::Activation, "act"),
                (State::Plastic, "plastic"),
            ] {
                println!(
                    "PARITY_TRACE_MAX\t{checkpoint}\t{}",
                    largest_difference(field, &native.state(state), &candidate.state(state))
                );
            }
            for ((field, a), (_, b)) in native.readouts().into_iter().zip(candidate.readouts()) {
                println!(
                    "PARITY_TRACE_MAX\t{checkpoint}\t{}",
                    largest_difference(field, a, b)
                );
            }
            let mut differences = Vec::new();
            for (state, field) in [
                (State::Time, "time"),
                (State::Position, "qpos"),
                (State::Velocity, "qvel"),
                (State::Activation, "act"),
                (State::Plastic, "plastic"),
            ] {
                if let Err(error) = compare(field, &native.state(state), &candidate.state(state)) {
                    differences.push(error);
                }
            }
            for ((field, a), (_, b)) in native.readouts().into_iter().zip(candidate.readouts()) {
                if let Err(error) = compare(field, a, b) {
                    differences.push(error);
                }
            }
            let native_contacts = native.contact_records();
            let candidate_contacts = candidate.contact_records();
            if let Err(error) = compare_contact_geometry(
                &native.contact_geometry_trace(),
                &candidate.contact_geometry_trace(),
            ) {
                let contact = error
                    .strip_prefix("contact[")
                    .and_then(|tail| tail.split_once(']'))
                    .and_then(|(index, _)| index.parse::<usize>().ok());
                if let Some(index) = contact {
                    let native_names = native.contact_geom_names_trace();
                    let candidate_names = candidate.contact_geom_names_trace();
                    differences.push(format!(
                        "{error}; geom pair native {:?}, candidate {:?}",
                        native_names.get(index * 2..index * 2 + 2),
                        candidate_names.get(index * 2..index * 2 + 2),
                    ));
                } else {
                    differences.push(error);
                }
            }
            let (native_lambda, native_age) = native.ipc_trace_state();
            let (candidate_lambda, candidate_age) = candidate.ipc_trace_state();
            if native_lambda.len() != candidate_lambda.len()
                || native_age.len() != candidate_age.len()
            {
                differences.push(format!(
                    "IPC state lengths: native ({}, {}), candidate ({}, {})",
                    native_lambda.len(),
                    native_age.len(),
                    candidate_lambda.len(),
                    candidate_age.len()
                ));
            } else if !native_lambda.is_empty() {
                let (index, delta) = native_lambda
                    .iter()
                    .zip(&candidate_lambda)
                    .enumerate()
                    .map(|(index, (a, b))| (index, (a - b).abs()))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                let age_mismatch = native_age
                    .iter()
                    .zip(&candidate_age)
                    .position(|(a, b)| a != b);
                println!(
                    "PARITY_IPC\t{checkpoint}\tlambda_max index {index}, abs_diff {delta:.3e}, native {:.12e}, candidate {:.12e}; first age mismatch {:?}",
                    native_lambda[index],
                    candidate_lambda[index],
                    age_mismatch.map(|i| (i, native_age[i], candidate_age[i]))
                );
                if env::var("MUJOCO_PARITY_TRACE_DETAIL_STEP")
                    .ok()
                    .and_then(|step| step.parse::<usize>().ok())
                    == Some(checkpoint)
                {
                    let mut indices = (0..native_lambda.len()).collect::<Vec<_>>();
                    indices.sort_by(|&a, &b| {
                        (native_lambda[b] - candidate_lambda[b])
                            .abs()
                            .total_cmp(&(native_lambda[a] - candidate_lambda[a]).abs())
                    });
                    for index in indices.into_iter().take(8) {
                        println!(
                            "PARITY_IPC\t{checkpoint}\tvertex {index}\tnative {:.17e}\tcandidate {:.17e}\tdelta {:.3e}\tage {}/{}",
                            native_lambda[index],
                            candidate_lambda[index],
                            (native_lambda[index] - candidate_lambda[index]).abs(),
                            native_age[index],
                            candidate_age[index]
                        );
                    }
                }
            }
            if native_contacts.len() != candidate_contacts.len() {
                differences.push(format!(
                    "contacts: native {}, candidate {}",
                    native_contacts.len(),
                    candidate_contacts.len()
                ));
            } else if let Some((index, (a, b))) = native_contacts
                .iter()
                .zip(&candidate_contacts)
                .enumerate()
                .find(|(_, (a, b))| {
                    a.geoms != b.geoms
                        || a.exclude != b.exclude
                        || (a.dist - b.dist).abs() > 1e-7 + 1e-6 * a.dist.abs().max(b.dist.abs())
                })
            {
                differences.push(format!(
                    "contact[{index}]: native {:?}/{:.6e}/exclude={}, candidate {:?}/{:.6e}/exclude={}",
                    a.geoms, a.dist, a.exclude, b.geoms, b.dist, b.exclude
                ));
            }
            if !differences.is_empty() {
                println!("PARITY_TRACE\t{checkpoint}\t{}", differences.join(" | "));
            }
            if env::var("MUJOCO_PARITY_TRACE_DETAIL_STEP")
                .ok()
                .and_then(|step| step.parse::<usize>().ok())
                == Some(checkpoint)
            {
                let native_geometry = native.contact_geometry_trace();
                let candidate_geometry = candidate.contact_geometry_trace();
                let native_names = native.contact_geom_names_trace();
                let candidate_names = candidate.contact_geom_names_trace();
                if env::var_os("MUJOCO_PARITY_TRACE_GEOMS").is_some() {
                    for geom in 0..10 {
                        let native_position = native.geom_world_position_trace(geom);
                        let candidate_position = candidate.geom_world_position_trace(geom);
                        println!(
                            "PARITY_GEOM_WORLD\t{checkpoint}\t{geom}\tnative={native_position:?}\tcandidate={candidate_position:?}\tbits={:?}/{:?}",
                            native_position.map(f64::to_bits),
                            candidate_position.map(f64::to_bits)
                        );
                    }
                }
                println!(
                    "PARITY_DETAIL_CONTACT_PAIRS\t{checkpoint}\tnative={:?}\tcandidate={:?}",
                    native_contacts
                        .iter()
                        .map(|contact| contact.geoms)
                        .collect::<Vec<_>>(),
                    candidate_contacts
                        .iter()
                        .map(|contact| contact.geoms)
                        .collect::<Vec<_>>()
                );
                println!(
                    "PARITY_DETAIL_CONTACT_TRACE_LENGTHS\t{checkpoint}\t{}\t{}",
                    native_geometry.len(),
                    candidate_geometry.len()
                );
                for (index, (native, candidate)) in native_geometry
                    .chunks_exact(9)
                    .zip(candidate_geometry.chunks_exact(9))
                    .enumerate()
                {
                    if native
                        .iter()
                        .zip(candidate)
                        .any(|(native, candidate)| native.to_bits() != candidate.to_bits())
                    {
                        println!(
                            "PARITY_DETAIL_CONTACT_GEOMETRY_DIFF\t{checkpoint}\t{index}\tnative={native:?}\tcandidate={candidate:?}"
                        );
                        println!(
                            "PARITY_DETAIL_CONTACT_GEOMETRY_NAMES\t{checkpoint}\t{index}\tnative={:?}\tcandidate={:?}",
                            native_names.get(index * 2..index * 2 + 2),
                            candidate_names.get(index * 2..index * 2 + 2)
                        );
                    }
                }
                println!("PARITY_DETAIL_FLEX_TRACE_START\t{checkpoint}\tnative");
                let native_flex = native.flex_position_trace();
                println!(
                    "PARITY_DETAIL_FLEX_TRACE_DONE\t{checkpoint}\tnative {}",
                    native_flex.len()
                );
                let candidate_flex = candidate.flex_position_trace();
                println!(
                    "PARITY_DETAIL_FLEX_TRACE_DONE\t{checkpoint}\tcandidate {}",
                    candidate_flex.len()
                );
                if !native_flex.is_empty() || !candidate_flex.is_empty() {
                    println!(
                        "PARITY_DETAIL_FLEX_POSITION_MAX\t{checkpoint}\t{}",
                        largest_difference("flexvert_xpos", &native_flex, &candidate_flex)
                    );
                    for (contact, (native_record, candidate_record)) in native_geometry
                        .chunks_exact(9)
                        .zip(candidate_geometry.chunks_exact(9))
                        .enumerate()
                    {
                        if native_record[0] >= 0. && native_record[1] >= 0.
                            || candidate_record[0] >= 0. && candidate_record[1] >= 0.
                        {
                            continue;
                        }
                        for (label, record, positions) in [
                            ("native", native_record, &native_flex),
                            ("candidate", candidate_record, &candidate_flex),
                        ] {
                            let point = [record[2], record[3], record[4]];
                            let mut nearest_vertices = positions
                                .chunks_exact(3)
                                .enumerate()
                                .map(|(vertex, position)| {
                                    let distance = (0..3)
                                        .map(|axis| (position[axis] - point[axis]).powi(2))
                                        .sum::<f64>();
                                    (vertex, distance, [position[0], position[1], position[2]])
                                })
                                .collect::<Vec<_>>();
                            nearest_vertices.sort_by(|a, b| a.1.total_cmp(&b.1));
                            println!(
                                "PARITY_DETAIL_FLEX_CONTACT_VERTICES\t{checkpoint}\tcontact {contact}\t{label}\tnearest {:?}\tlist {:?}",
                                nearest_vertices.first(),
                                &nearest_vertices[..nearest_vertices.len().min(4)]
                            );
                        }
                    }
                }
                if let Ok(pair) = env::var("MUJOCO_PARITY_TRACE_CONTACT_PAIR") {
                    if let Some((first, second)) =
                        pair.split_once(',').and_then(|(first, second)| {
                            Some((first.parse::<usize>().ok()?, second.parse::<usize>().ok()?))
                        })
                    {
                        let trace_contact_pair = |label: &str, trial: &dyn Trial| {
                            println!(
                                "PARITY_DETAIL_PAIR_WITNESS\t{checkpoint}\t{label}\t{:?}",
                                trial.narrowphase_witness_trace([first, second])
                            );
                            let ccd_contacts = trial.ccd_contacts_trace([first, second], 4);
                            if !ccd_contacts.is_empty() {
                                println!(
                                    "PARITY_DETAIL_NATIVE_CCD_CONTACTS\t{checkpoint}\t{label}\t{ccd_contacts:?}"
                                );
                            }
                            let geometry = trial.contact_geometry_trace();
                            for (index, record) in geometry.chunks_exact(9).enumerate() {
                                if record[0] as usize == first && record[1] as usize == second {
                                    println!(
                                        "PARITY_DETAIL_CONTACT_PAIR\t{checkpoint}\t{label}\t{index}\t{record:?}"
                                    );
                                    let transforms = trial.contact_geom_transform_trace();
                                    println!(
                                        "PARITY_DETAIL_CONTACT_PAIR_TRANSFORMS\t{checkpoint}\t{label}\t{index}\t{:?}",
                                        transforms.get(index * 26..index * 26 + 26)
                                    );
                                }
                            }
                        };
                        trace_contact_pair("native", &native);
                        trace_contact_pair("candidate", &candidate);
                    }
                }
                println!(
                    "PARITY_DETAIL_SOLVER\t{checkpoint}\tnative {:?}\tcandidate {:?}",
                    native.solver_iterations_trace(),
                    candidate.solver_iterations_trace()
                );
                for (island, (native, candidate)) in native
                    .solver_improvement_trace()
                    .iter()
                    .zip(candidate.solver_improvement_trace())
                    .enumerate()
                {
                    let first = native
                        .iter()
                        .zip(&candidate)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    let max_delta = native
                        .iter()
                        .zip(&candidate)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    println!(
                        "PARITY_DETAIL_SOLVER_IMPROVEMENT\t{checkpoint}\tisland {island}\tfirst unequal {first:?}\tmax delta {max_delta:.3e}\tnative {native:?}\tcandidate {candidate:?}"
                    );
                }
                for (state, field) in [
                    (State::Position, "qpos"),
                    (State::Velocity, "qvel"),
                    (State::Activation, "act"),
                    (State::Plastic, "plastic"),
                ] {
                    println!(
                        "PARITY_DETAIL\t{checkpoint}\t{}",
                        largest_difference(field, &native.state(state), &candidate.state(state))
                    );
                }
                for ((field, a), (_, b)) in native.readouts().into_iter().zip(candidate.readouts())
                {
                    println!(
                        "PARITY_DETAIL\t{checkpoint}\t{}",
                        largest_difference(field, a, b)
                    );
                }
                let native_force = native.constraint_force_trace();
                let candidate_force = candidate.constraint_force_trace();
                let native_delassus = native.noslip_delassus_trace();
                let candidate_delassus = candidate.noslip_delassus_trace();
                let native_whitened = native.noslip_whitened_trace();
                let candidate_whitened = candidate.noslip_whitened_trace();
                let native_factor = native.noslip_factor_trace();
                let candidate_factor = candidate.noslip_factor_trace();
                println!(
                    "PARITY_DETAIL_NOSLIP_FACTOR\t{checkpoint}\t{}",
                    largest_difference("qH/qLD", &native_factor, &candidate_factor)
                );
                println!(
                    "PARITY_DETAIL_NOSLIP_Y\t{checkpoint}\t{}",
                    largest_difference("efc_Y", &native_whitened, &candidate_whitened)
                );
                println!(
                    "PARITY_DETAIL_NOSLIP_DELASSUS\t{checkpoint}\t{}",
                    largest_difference("JMinvJT", &native_delassus, &candidate_delassus)
                );
                println!(
                    "PARITY_DETAIL_NOSLIP_RHS\t{checkpoint}\t{}",
                    largest_difference(
                        "efc_b",
                        &native.noslip_rhs_trace(),
                        &candidate.noslip_rhs_trace()
                    )
                );
                if let Ok(rows) = env::var("MUJOCO_PARITY_TRACE_NOSLIP_ROWS") {
                    let native_rhs = native.noslip_rhs_trace();
                    let candidate_rhs = candidate.noslip_rhs_trace();
                    let count = native_force.len();
                    for row in rows
                        .split(',')
                        .filter_map(|value| value.trim().parse::<usize>().ok())
                    {
                        let end = (row + 3).min(count);
                        let columns = row.saturating_sub(1)..end;
                        let mut native_block = Vec::new();
                        let mut candidate_block = Vec::new();
                        for r in row..end {
                            for c in columns.clone() {
                                native_block.push(native_delassus[r * count + c]);
                                candidate_block.push(candidate_delassus[r * count + c]);
                            }
                        }
                        println!(
                            "PARITY_DETAIL_NOSLIP_ROWS\t{checkpoint}\t{row}..{end}\tcolumns={columns:?}\tnative_matrix={native_block:?}\tcandidate_matrix={candidate_block:?}\tnative_rhs={:?}\tcandidate_rhs={:?}\tnative_force={:?}\tcandidate_force={:?}",
                            &native_rhs[row..end],
                            &candidate_rhs[row..end],
                            &native_force[row..end],
                            &candidate_force[row..end]
                        );
                    }
                }
                if native_delassus.len() == candidate_delassus.len()
                    && native_delassus.len() == native_force.len() * native_force.len()
                    && let Some((index, delta)) = native_delassus
                        .iter()
                        .zip(&candidate_delassus)
                        .enumerate()
                        .map(|(index, (a, b))| (index, (a - b).abs()))
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    let n = native_force.len();
                    let row = index / n;
                    let column = index % n;
                    let native_metadata = native.constraint_metadata_trace();
                    let candidate_metadata = candidate.constraint_metadata_trace();
                    println!(
                        "PARITY_DETAIL_NOSLIP_DELASSUS_ENTRY\t{checkpoint}\t({row},{column})\tmax delta {delta:.3e}\tnative {:.17e}/{:.17e}\tcandidate {:.17e}/{:.17e}\trows {:?}/{:?}",
                        native_delassus[index],
                        native_delassus[column * n + row],
                        candidate_delassus[index],
                        candidate_delassus[column * n + row],
                        native_metadata.get(row),
                        candidate_metadata.get(row),
                    );
                }
                println!(
                    "PARITY_DETAIL_CONSTRAINT_FORCE\t{checkpoint}\t{}",
                    largest_difference("efc_force", &native_force, &candidate_force)
                );
                let native_metadata = native.constraint_metadata_trace();
                let candidate_metadata = candidate.constraint_metadata_trace();
                println!(
                    "PARITY_DETAIL_CONSTRAINT_LENGTHS\t{checkpoint}\tnative force={} metadata={} candidate force={} metadata={}",
                    native_force.len(),
                    native_metadata.len(),
                    candidate_force.len(),
                    candidate_metadata.len()
                );
                if let Some((row, delta)) = native_force
                    .iter()
                    .zip(candidate_force.iter())
                    .enumerate()
                    .map(|(row, (a, b))| (row, (a - b).abs()))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    println!(
                        "PARITY_DETAIL_CONSTRAINT_FORCE_ROW\t{checkpoint}\trow {row}\tmax delta {delta:.3e}\tnative {}\tcandidate {}",
                        native_metadata.get(row).map_or("missing", String::as_str),
                        candidate_metadata
                            .get(row)
                            .map_or("missing", String::as_str)
                    );
                }
                if env::var_os("MUJOCO_PARITY_TRACE_FORCE_NATIVE_QPOS").is_some() {
                    candidate.set_state(State::Position, &native.state(State::Position))?;
                }
                native.forward()?;
                candidate.forward()?;
                println!(
                    "PARITY_DETAIL_SOLVER_ITERATIONS\t{checkpoint}\tnative {:?}\tcandidate {:?}",
                    native.solver_iterations_trace(),
                    candidate.solver_iterations_trace()
                );
                println!(
                    "PARITY_DETAIL_SOLVER_IMPROVEMENTS\t{checkpoint}\tnative {:?}\tcandidate {:?}",
                    native.solver_improvement_trace(),
                    candidate.solver_improvement_trace()
                );
                let native_impedance = native.constraint_impedance_trace();
                let candidate_impedance = candidate.constraint_impedance_trace();
                println!(
                    "PARITY_DETAIL_IMPEDANCE\t{checkpoint}\t{}",
                    largest_difference("efc_impedance", &native_impedance, &candidate_impedance)
                );
                if let Some((row, delta)) = native_impedance
                    .iter()
                    .zip(&candidate_impedance)
                    .enumerate()
                    .map(|(row, (a, b))| (row, (a - b).abs()))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    let native_metadata = native.constraint_metadata_trace();
                    let candidate_metadata = candidate.constraint_metadata_trace();
                    println!(
                        "PARITY_DETAIL_IMPEDANCE_ROW\t{checkpoint}\trow {row}\tmax delta {delta:.3e}\tnative {}\tcandidate {}",
                        native_metadata.get(row).map_or("missing", String::as_str),
                        candidate_metadata
                            .get(row)
                            .map_or("missing", String::as_str)
                    );
                }
                let (native_position, native_velocity) =
                    native.constraint_position_velocity_trace();
                let (candidate_position, candidate_velocity) =
                    candidate.constraint_position_velocity_trace();
                let native_position_geometry = native.contact_geometry_trace();
                let candidate_position_geometry = candidate.contact_geometry_trace();
                if let Some([first, second]) = env::var("MUJOCO_PARITY_TRACE_CONTACT_GEOMS")
                    .ok()
                    .and_then(|value| {
                        let (first, second) = value.split_once(',')?;
                        Some([first.parse::<usize>().ok()?, second.parse::<usize>().ok()?])
                    })
                {
                    for (label, geometry) in [
                        ("native", &native_position_geometry),
                        ("candidate", &candidate_position_geometry),
                    ] {
                        for (index, contact) in geometry.chunks_exact(9).enumerate() {
                            if [contact[0] as usize, contact[1] as usize] == [first, second]
                                || [contact[0] as usize, contact[1] as usize] == [second, first]
                            {
                                println!(
                                    "PARITY_DETAIL_CONTACT_PAIR_AFTER_FORWARD\t{checkpoint}\t{label}\t{index}\t{contact:?}"
                                );
                            }
                        }
                    }
                    let find_contact = |geometry: &[f64]| {
                        geometry.chunks_exact(9).position(|contact| {
                            [contact[0] as usize, contact[1] as usize] == [first, second]
                        })
                    };
                    let native_contact = find_contact(&native_position_geometry);
                    let candidate_contact = find_contact(&candidate_position_geometry);
                    let native_transforms = native.contact_geom_transform_trace();
                    let candidate_transforms = candidate.contact_geom_transform_trace();
                    println!(
                        "PARITY_DETAIL_CONTACT_TRANSFORMS\t{checkpoint}\tgeoms {first}/{second}\tnative contact {native_contact:?} {:?}\tcandidate contact {candidate_contact:?} {:?}",
                        native_contact.and_then(|id| native_transforms.get(id * 26..id * 26 + 26)),
                        candidate_contact
                            .and_then(|id| candidate_transforms.get(id * 26..id * 26 + 26))
                    );
                    let native_geom_bodies = native.geom_body_ids_trace();
                    let candidate_geom_bodies = candidate.geom_body_ids_trace();
                    for geom in [first, second] {
                        if let (Some(&native_body), Some(&candidate_body)) = (
                            native_geom_bodies.get(geom),
                            candidate_geom_bodies.get(geom),
                        ) {
                            println!(
                                "PARITY_DETAIL_CONTACT_BODIES\t{checkpoint}\tgeom {geom}\tnative {} {:?}\tcandidate {} {:?}",
                                native_body,
                                native.body_transform_trace(native_body),
                                candidate_body,
                                candidate.body_transform_trace(candidate_body)
                            );
                        }
                        println!(
                            "PARITY_DETAIL_GEOM_LOCAL_POSE\t{checkpoint}\tgeom {geom}\tnative {:?}\tcandidate {:?}",
                            native.geom_local_pose_trace(geom),
                            candidate.geom_local_pose_trace(geom)
                        );
                    }
                }
                println!(
                    "PARITY_DETAIL_CONSTRAINT_POSITION\t{checkpoint}\t{}",
                    largest_difference(
                        "efc_pos_minus_margin",
                        &native_position,
                        &candidate_position
                    )
                );
                if let Some((row, delta)) = native_position
                    .iter()
                    .zip(&candidate_position)
                    .enumerate()
                    .map(|(row, (a, b))| (row, (a - b).abs()))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    && delta > 0.
                {
                    let native_metadata = native.constraint_metadata_trace();
                    let candidate_metadata = candidate.constraint_metadata_trace();
                    let parse_contact = |metadata: &str| {
                        if let Some((_, suffix)) = metadata.split_once("contact Some(") {
                            suffix
                                .split(')')
                                .next()
                                .and_then(|id| id.parse::<usize>().ok())
                        } else {
                            metadata
                                .split_whitespace()
                                .nth(3)
                                .and_then(|id| id.parse::<usize>().ok())
                        }
                    };
                    let native_contact = native_metadata.get(row).and_then(|m| parse_contact(m));
                    let candidate_contact =
                        candidate_metadata.get(row).and_then(|m| parse_contact(m));
                    println!(
                        "PARITY_DETAIL_POSITION_ROW\t{checkpoint}\trow {row}\tmax delta {delta:.3e}\tnative {}\tcandidate {}",
                        native_metadata.get(row).map_or("missing", String::as_str),
                        candidate_metadata
                            .get(row)
                            .map_or("missing", String::as_str)
                    );
                    if let Some(native_contact) = native_contact {
                        let candidate_contact = candidate_contact.unwrap_or(native_contact);
                        let native_geometries = native.contact_geom_names_trace();
                        let candidate_geometries = candidate.contact_geom_names_trace();
                        println!(
                            "PARITY_DETAIL_POSITION_CONTACT\t{checkpoint}\tcontact {native_contact}/{candidate_contact}\tnative {:?}\tcandidate {:?}",
                            native_geometries.get(2 * native_contact..2 * native_contact + 2),
                            candidate_geometries
                                .get(2 * candidate_contact..2 * candidate_contact + 2)
                        );
                        println!(
                            "PARITY_DETAIL_POSITION_CONTACT_GEOMETRY\t{checkpoint}\tnative {:?}\tcandidate {:?}",
                            native_position_geometry.chunks_exact(9).nth(native_contact),
                            candidate_position_geometry
                                .chunks_exact(9)
                                .nth(candidate_contact)
                        );
                        let native_transforms = native.contact_geom_transform_trace();
                        let candidate_transforms = candidate.contact_geom_transform_trace();
                        println!(
                            "PARITY_DETAIL_POSITION_TRANSFORMS\t{checkpoint}\tnative {:?}\tcandidate {:?}",
                            native_transforms.get(native_contact * 26..native_contact * 26 + 26),
                            candidate_transforms
                                .get(candidate_contact * 26..candidate_contact * 26 + 26)
                        );
                        let native_geom_ids = native_position_geometry
                            .chunks_exact(9)
                            .nth(native_contact)
                            .map(|g| [g[0], g[1]])
                            .filter(|ids| ids.iter().all(|id| *id >= 0.))
                            .map(|ids| [ids[0] as usize, ids[1] as usize]);
                        let candidate_geom_ids = candidate_position_geometry
                            .chunks_exact(9)
                            .nth(candidate_contact)
                            .map(|g| [g[0], g[1]])
                            .filter(|ids| ids.iter().all(|id| *id >= 0.))
                            .map(|ids| [ids[0] as usize, ids[1] as usize]);
                        if let (Some(native_geom_ids), Some(candidate_geom_ids)) =
                            (native_geom_ids, candidate_geom_ids)
                        {
                            println!(
                                "PARITY_DETAIL_POSITION_WITNESS\t{checkpoint}\tnative {:?}\tcandidate {:?}",
                                native.narrowphase_witness_trace(native_geom_ids),
                                candidate.narrowphase_witness_trace(candidate_geom_ids)
                            );
                        }
                    }
                }
                println!(
                    "PARITY_DETAIL_CONSTRAINT_VELOCITY\t{checkpoint}\t{}",
                    largest_difference("efc_vel", &native_velocity, &candidate_velocity)
                );
                if let Some((row, delta)) = native_velocity
                    .iter()
                    .zip(&candidate_velocity)
                    .enumerate()
                    .map(|(row, (a, b))| (row, (a - b).abs()))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    let native_metadata = native.constraint_metadata_trace();
                    let candidate_metadata = candidate.constraint_metadata_trace();
                    println!(
                        "PARITY_DETAIL_CONSTRAINT_VELOCITY_ROW\t{checkpoint}\trow {row}\tmax delta {delta:.3e}\tnative {}\tcandidate {}",
                        native_metadata.get(row).map_or("missing", String::as_str),
                        candidate_metadata
                            .get(row)
                            .map_or("missing", String::as_str)
                    );
                }
                let native_geometry_for_rows = native.contact_geometry_trace();
                let candidate_geometry_for_rows = candidate.contact_geometry_trace();
                println!(
                    "PARITY_DETAIL_AREF\t{checkpoint}\t{}",
                    largest_difference(
                        "efc_aref",
                        &native.constraint_reference_trace(),
                        &candidate.constraint_reference_trace()
                    )
                );
                let native_aref = native.constraint_reference_trace();
                let candidate_aref = candidate.constraint_reference_trace();
                if let Some((row, delta)) = native_aref
                    .iter()
                    .zip(&candidate_aref)
                    .enumerate()
                    .map(|(row, (a, b))| (row, (a - b).abs()))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    let native_metadata = native.constraint_metadata_trace();
                    let candidate_metadata = candidate.constraint_metadata_trace();
                    println!(
                        "PARITY_DETAIL_AREF_ROW\t{checkpoint}\trow {row}\tmax delta {delta:.3e}\tnative {}\tcandidate {}",
                        native_metadata.get(row).map_or("missing", String::as_str),
                        candidate_metadata
                            .get(row)
                            .map_or("missing", String::as_str)
                    );
                    let start = row.saturating_sub(2);
                    let end = (row + 3).min(native_metadata.len().min(candidate_metadata.len()));
                    for neighbor in start..end {
                        println!(
                            "PARITY_DETAIL_AREF_NEIGHBOR\t{checkpoint}\trow {neighbor}\tnative {}\tcandidate {}",
                            native_metadata[neighbor], candidate_metadata[neighbor]
                        );
                    }
                }
                let native_diagonal = native.constraint_diagonal_trace();
                let candidate_diagonal = candidate.constraint_diagonal_trace();
                println!(
                    "PARITY_DETAIL_DIAGONAL\t{checkpoint}\t{}",
                    largest_difference("efc_D", &native_diagonal, &candidate_diagonal)
                );
                let native_metric_diagonal = native.constraint_metric_diagonal_trace();
                let candidate_metric_diagonal = candidate.constraint_metric_diagonal_trace();
                println!(
                    "PARITY_DETAIL_METRIC_DIAGONAL\t{checkpoint}\t{}",
                    largest_difference(
                        "efc_diagA",
                        &native_metric_diagonal,
                        &candidate_metric_diagonal
                    )
                );
                let native_discrete_diagonal = native.discrete_metric_diagonal_trace();
                let candidate_discrete_diagonal = candidate.discrete_metric_diagonal_trace();
                if !native_discrete_diagonal.is_empty() && !candidate_discrete_diagonal.is_empty() {
                    println!(
                        "PARITY_DETAIL_DISCRETE_METRIC_DIAGONAL\t{checkpoint}\t{}",
                        largest_difference(
                            "efm_sdiag",
                            &native_discrete_diagonal,
                            &candidate_discrete_diagonal
                        )
                    );
                    let mut diagonal_deltas = native_discrete_diagonal
                        .iter()
                        .zip(&candidate_discrete_diagonal)
                        .enumerate()
                        .map(|(dof, (native, candidate))| {
                            ((native - candidate).abs(), dof, *native, *candidate)
                        })
                        .collect::<Vec<_>>();
                    diagonal_deltas.sort_by(|a, b| b.0.total_cmp(&a.0));
                    for (delta, dof, native, candidate) in diagonal_deltas.into_iter().take(8) {
                        println!(
                            "PARITY_DETAIL_DISCRETE_METRIC_DOF\t{checkpoint}\t{dof}\tnative {native:.17e}\tcandidate {candidate:.17e}\tdelta {delta:.3e}"
                        );
                    }
                }
                if let Some((row, delta)) = native_diagonal
                    .iter()
                    .zip(&candidate_diagonal)
                    .enumerate()
                    .map(|(row, (a, b))| (row, (a - b).abs()))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    let native_metadata = native.constraint_metadata_trace();
                    let candidate_metadata = candidate.constraint_metadata_trace();
                    let start = row.saturating_sub(2);
                    let end = (row + 3).min(native_impedance.len().min(candidate_impedance.len()));
                    for neighbor in start..end {
                        println!(
                            "PARITY_DETAIL_DIAGONAL_ROW_INPUT\t{checkpoint}\trow {neighbor}\tposition {:.17e}/{:.17e}\tvelocity {:.17e}/{:.17e}\timpedance {:.17e}/{:.17e}",
                            native_position[neighbor],
                            candidate_position[neighbor],
                            native_velocity[neighbor],
                            candidate_velocity[neighbor],
                            native_impedance[neighbor],
                            candidate_impedance[neighbor]
                        );
                    }
                    println!(
                        "PARITY_DETAIL_DIAGONAL_ROW\t{checkpoint}\trow {row}\tmax delta {delta:.3e}\tnative {}\tcandidate {}",
                        native_metadata.get(row).map_or("missing", String::as_str),
                        candidate_metadata
                            .get(row)
                            .map_or("missing", String::as_str)
                    );
                    if let Some(contact) = native_metadata
                        .get(row)
                        .and_then(|metadata| metadata.split_whitespace().nth(3))
                        .and_then(|id| id.parse::<usize>().ok())
                    {
                        let native_names = native.contact_geom_names_trace();
                        let candidate_names = candidate.contact_geom_names_trace();
                        println!(
                            "PARITY_DETAIL_DIAGONAL_CONTACT\t{checkpoint}\tcontact {contact}\tnative {:?}\tcandidate {:?}",
                            native_names.get(2 * contact..2 * contact + 2),
                            candidate_names.get(2 * contact..2 * contact + 2)
                        );
                        println!(
                            "PARITY_DETAIL_DIAGONAL_CONTACT_GEOMETRY\t{checkpoint}\tcontact {contact}\tnative {:?}\tcandidate {:?}",
                            native_geometry_for_rows.chunks_exact(9).nth(contact),
                            candidate_geometry_for_rows.chunks_exact(9).nth(contact)
                        );
                        let native_transforms = native.contact_geom_transform_trace();
                        let candidate_transforms = candidate.contact_geom_transform_trace();
                        let transform_start = contact * 26;
                        let transform_end = transform_start + 26;
                        println!(
                            "PARITY_DETAIL_DIAGONAL_CONTACT_TRANSFORMS\t{checkpoint}\tcontact {contact}\tnative {:?}\tcandidate {:?}",
                            native_transforms.get(transform_start..transform_end),
                            candidate_transforms.get(transform_start..transform_end)
                        );
                        let native_quaternions = native.contact_geom_quaternion_trace();
                        let candidate_quaternions = candidate.contact_geom_quaternion_trace();
                        let quaternion_start = contact * 10;
                        let quaternion_end = quaternion_start + 10;
                        println!(
                            "PARITY_DETAIL_DIAGONAL_CONTACT_QUATERNIONS\t{checkpoint}\tcontact {contact}\tnative {:?}\tcandidate {:?}",
                            native_quaternions.get(quaternion_start..quaternion_end),
                            candidate_quaternions.get(quaternion_start..quaternion_end)
                        );
                        let geom_ids = native_geometry_for_rows
                            .chunks_exact(9)
                            .nth(contact)
                            .map(|geometry| [geometry[0], geometry[1]])
                            .filter(|ids| ids.iter().all(|id| *id >= 0.))
                            .map(|ids| [ids[0] as usize, ids[1] as usize]);
                        if let Some(geom_ids) = geom_ids {
                            println!(
                                "PARITY_DETAIL_NARROWPHASE_WITNESS\t{checkpoint}\tcontact {contact}\tnative {:?}\tcandidate {:?}",
                                native.narrowphase_witness_trace(geom_ids),
                                candidate.narrowphase_witness_trace(geom_ids)
                            );
                        }
                        let native_geom_bodies = native.geom_body_ids_trace();
                        let candidate_geom_bodies = candidate.geom_body_ids_trace();
                        let native_weights = native.body_inverse_weight_trace();
                        let candidate_weights = candidate.body_inverse_weight_trace();
                        let native_contact = native_geometry_for_rows
                            .chunks_exact(9)
                            .nth(contact)
                            .map(|values| [values[0] as usize, values[1] as usize]);
                        let candidate_contact = candidate_geometry_for_rows
                            .chunks_exact(9)
                            .nth(contact)
                            .map(|values| [values[0] as usize, values[1] as usize]);
                        if let (Some(native_geom), Some(candidate_geom)) =
                            (native_contact, candidate_contact)
                        {
                            let native_bodies = native_geom.map(|geom| native_geom_bodies[geom]);
                            let candidate_bodies =
                                candidate_geom.map(|geom| candidate_geom_bodies[geom]);
                            let native_body_names = native.body_names_trace();
                            let candidate_body_names = candidate.body_names_trace();
                            println!(
                                "PARITY_DETAIL_DIAGONAL_CONTACT_BODIES\t{checkpoint}\tnative {:?}; candidate {:?}",
                                native_bodies.map(|body| (
                                    body,
                                    native_body_names.get(body),
                                    [native_weights[2 * body], native_weights[2 * body + 1]]
                                )),
                                candidate_bodies.map(|body| (
                                    body,
                                    candidate_body_names.get(body),
                                    [candidate_weights[2 * body], candidate_weights[2 * body + 1]]
                                ))
                            );
                        }
                    }
                }
                let nv = native.state(State::Velocity).len();
                let native_jacobian = native.constraint_jacobian_trace();
                let candidate_jacobian = candidate.constraint_jacobian_trace();
                println!(
                    "PARITY_DETAIL_JACOBIAN_SHAPE\t{checkpoint}\tnative {}x{nv}, candidate {}x{nv}",
                    native_jacobian.len() / nv.max(1),
                    candidate_jacobian.len() / nv.max(1)
                );
                if nv > 0 {
                    let rows = (native_jacobian.len() / nv).min(candidate_jacobian.len() / nv);
                    let mut row_deltas = (0..rows)
                        .map(|row| {
                            let start = row * nv;
                            let delta = native_jacobian[start..start + nv]
                                .iter()
                                .zip(&candidate_jacobian[start..start + nv])
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max);
                            (delta, row)
                        })
                        .collect::<Vec<_>>();
                    row_deltas.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let native_metadata = native.constraint_metadata_trace();
                    let candidate_metadata = candidate.constraint_metadata_trace();
                    for (delta, row) in row_deltas.into_iter().take(5) {
                        println!(
                            "PARITY_DETAIL_JACOBIAN_ROW\t{checkpoint}\trow {row}\tmax delta {delta:.3e}\tnative {}\tcandidate {}",
                            native_metadata.get(row).map_or("missing", String::as_str),
                            candidate_metadata
                                .get(row)
                                .map_or("missing", String::as_str)
                        );
                    }
                    if let Ok(selection) = env::var("MUJOCO_PARITY_TRACE_JACOBIAN_ROWS") {
                        let native_metadata = native.constraint_metadata_trace();
                        let candidate_metadata = candidate.constraint_metadata_trace();
                        for row in selection
                            .split(',')
                            .filter_map(|value| value.trim().parse::<usize>().ok())
                            .filter(|&row| row < rows)
                        {
                            let start = row * nv;
                            let delta = native_jacobian[start..start + nv]
                                .iter()
                                .zip(&candidate_jacobian[start..start + nv])
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max);
                            let native_row = &native_jacobian[start..start + nv];
                            let candidate_row = &candidate_jacobian[start..start + nv];
                            let mut component_deltas = native_row
                                .iter()
                                .zip(candidate_row)
                                .enumerate()
                                .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
                                .map(|(dof, (a, b))| (dof, *a, *b, (a - b).abs()))
                                .collect::<Vec<_>>();
                            component_deltas.sort_by(|a, b| b.3.total_cmp(&a.3));
                            component_deltas.truncate(8);
                            println!(
                                "PARITY_DETAIL_JACOBIAN_SELECTED\t{checkpoint}\trow {row}\tmax delta {delta:.3e}\tnative {}\tcandidate {}\tcomponents {:?}",
                                native_metadata.get(row).map_or("missing", String::as_str),
                                candidate_metadata
                                    .get(row)
                                    .map_or("missing", String::as_str),
                                component_deltas
                            );
                        }
                    }
                }
                println!(
                    "PARITY_DETAIL\t{checkpoint}\tnative contacts {:?}; candidate contacts {:?}",
                    native
                        .contact_records()
                        .iter()
                        .take(4)
                        .map(|contact| (contact.geoms, contact.dist, contact.exclude))
                        .collect::<Vec<_>>(),
                    candidate
                        .contact_records()
                        .iter()
                        .take(4)
                        .map(|contact| (contact.geoms, contact.dist, contact.exclude))
                        .collect::<Vec<_>>()
                );
                let native_geometry = native.contact_geometry_trace();
                let candidate_geometry = candidate.contact_geometry_trace();
                if let Some((index, (native_contact, candidate_contact))) = native_geometry
                    .chunks_exact(9)
                    .zip(candidate_geometry.chunks_exact(9))
                    .enumerate()
                    .max_by(|(_, (a, b)), (_, (c, d))| {
                        a.iter()
                            .zip(*b)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f64, f64::max)
                            .total_cmp(
                                &c.iter()
                                    .zip(*d)
                                    .map(|(c, d)| (c - d).abs())
                                    .fold(0.0_f64, f64::max),
                            )
                    })
                {
                    let native_names = native.contact_geom_names_trace();
                    let candidate_names = candidate.contact_geom_names_trace();
                    println!(
                        "PARITY_DETAIL_CONTACT\t{checkpoint}\t{index}\t{:?}\t{:?}\t{native_contact:?}\t{candidate_contact:?}",
                        &native_names[2 * index..2 * index + 2],
                        &candidate_names[2 * index..2 * index + 2]
                    );
                }
                let native_records = native.contact_records();
                let candidate_records = candidate.contact_records();
                if let Some(pair) =
                    env::var("MUJOCO_PARITY_TRACE_CONTACT_PAIR")
                        .ok()
                        .and_then(|pair| {
                            let (a, b) = pair.split_once(',')?;
                            Some([a.parse::<usize>().ok()?, b.parse::<usize>().ok()?])
                        })
                {
                    let native_pair_names = native.contact_geom_names_trace();
                    let candidate_pair_names = candidate.contact_geom_names_trace();
                    for (label, records, geometry, names) in [
                        (
                            "native",
                            &native_records,
                            &native_geometry,
                            &native_pair_names,
                        ),
                        (
                            "candidate",
                            &candidate_records,
                            &candidate_geometry,
                            &candidate_pair_names,
                        ),
                    ] {
                        for (index, _) in records.iter().enumerate().filter(|(_, contact)| {
                            contact.geoms == pair || contact.geoms == [pair[1], pair[0]]
                        }) {
                            println!(
                                "PARITY_DETAIL_PAIR_CONTACT\t{checkpoint}\t{label}\t{index}\t{:?}\t{:?}",
                                &names[2 * index..2 * index + 2],
                                &geometry[9 * index..9 * index + 9]
                            );
                        }
                    }
                }
                if let Some(index) =
                    native_records
                        .iter()
                        .zip(&candidate_records)
                        .position(|(native, candidate)| {
                            native.geoms != candidate.geoms
                                || native.exclude != candidate.exclude
                                || (native.dist - candidate.dist).abs() > 1e-7
                        })
                    && let (Some(native_contact), Some(candidate_contact)) = (
                        native_geometry.chunks_exact(9).nth(index),
                        candidate_geometry.chunks_exact(9).nth(index),
                    )
                {
                    let native_names = native.contact_geom_names_trace();
                    let candidate_names = candidate.contact_geom_names_trace();
                    println!(
                        "PARITY_DETAIL_FIRST_CONTACT\t{checkpoint}\t{index}\t{:?}\t{:?}\t{native_contact:?}\t{candidate_contact:?}",
                        &native_names[2 * index..2 * index + 2],
                        &candidate_names[2 * index..2 * index + 2]
                    );
                }
            }
        } else {
            let result = (|| {
                for (state, field) in [
                    (State::Time, "time"),
                    (State::Position, "qpos"),
                    (State::Velocity, "qvel"),
                    (State::Activation, "act"),
                    (State::Plastic, "plastic"),
                ] {
                    compare(field, &native.state(state), &candidate.state(state))?;
                }
                for ((field, a), (_, b)) in native.readouts().into_iter().zip(candidate.readouts())
                {
                    compare(field, a, b)?;
                }
                let native_contacts = native.contact_records();
                let candidate_contacts = candidate.contact_records();
                if let Err(error) = compare_contact_geometry(
                    &native.contact_geometry_trace(),
                    &candidate.contact_geometry_trace(),
                ) {
                    let contact = error
                        .strip_prefix("contact[")
                        .and_then(|tail| tail.split_once(']'))
                        .and_then(|(index, _)| index.parse::<usize>().ok());
                    if let Some(index) = contact {
                        return Err(format!(
                            "{error}; geom ids native {:?}, candidate {:?}",
                            native_contacts.get(index).map(|contact| contact.geoms),
                            candidate_contacts.get(index).map(|contact| contact.geoms),
                        ));
                    }
                    return Err(error);
                }
                Ok::<(), String>(())
            })();
            result.map_err(|error| format!("checkpoint {checkpoint}: {error}"))?;
        }
        previous = checkpoint;
    }
    Ok(())
}

fn event(stage: usize, result: &str) {
    let sanitized = result.split_whitespace().collect::<Vec<_>>().join(" ");
    println!("PARITY\t{stage}\t{sanitized}");
}

fn phase(name: &str) {
    println!("PARITY_PHASE\t{name}");
}

fn record<T>(stage: usize, result: Result<T, String>) -> Option<T> {
    match result {
        Ok(value) => {
            event(stage, "pass");
            Some(value)
        }
        Err(error) => {
            event(stage, &format!("fail: {error}"));
            None
        }
    }
}

#[test]
fn direct_sheet_metric_matches_native_at_iteration_limit() {
    check_flex_metric_at_iteration_limit(
        r#"
        <mujoco>
          <option timestep=".005" iterations="1" integrator="discrete">
            <flag ipc="enable" contact="disable"/>
          </option>
          <worldbody>
            <flexcomp name="sheet" dim="2" type="direct" mass=".01"
                      point="0 0 0  .1 0 0  0 .1 0  .1 .1 .03  0 .2 .05"
                      element="0 1 2  1 3 2  2 3 4">
              <elasticity young="20000" poisson=".3" thickness=".003"
                          elastic2d="both" damping=".02"/>
            </flexcomp>
          </worldbody>
        </mujoco>
    "#,
    );
}
#[test]
fn volumetric_flex_metric_matches_native_at_iteration_limit() {
    check_flex_metric_at_iteration_limit(
        r#"
        <mujoco>
          <option timestep=".005" iterations="1" integrator="discrete">
            <flag contact="disable"/>
          </option>
          <worldbody>
            <flexcomp name="volume" dim="3" type="grid" count="2 2 2"
                      spacing=".1 .1 .1" mass=".01">
              <pin id="0"/>
              <elasticity young="12000" poisson=".3" damping=".02"/>
            </flexcomp>
          </worldbody>
        </mujoco>
    "#,
    );
}

fn check_flex_metric_at_iteration_limit(source: &str) {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let entry = "flex.xml";
    let assets = Assets::new();
    let reference = library
        .load_bundle(entry, source.as_bytes(), &assets)
        .unwrap();
    let tightly_solved = library
        .load_bundle(
            entry,
            source
                .replace("iterations=\"1\"", "iterations=\"100\" tolerance=\"1e-12\"")
                .as_bytes(),
            &assets,
        )
        .unwrap();
    let source_model = Model::from_bytes(entry, source.as_bytes(), &assets).unwrap();
    let native_mjb = reference.to_hermetic_mjb().unwrap();
    let imported = Model::from_bytes("flex.mjb", &native_mjb, &assets).unwrap();
    let mut native_data = reference.make_data().unwrap();
    let mut tight_data = tightly_solved.make_data().unwrap();
    let set_velocity = |velocity: &mut [f64]| {
        for (i, value) in velocity.iter_mut().enumerate() {
            *value = ((i * 7 % 11) as f64 - 5.) * 0.03;
        }
    };
    set_velocity(native_data.qvel_mut());
    set_velocity(tight_data.qvel_mut());
    native_data.forward();
    tight_data.forward();
    assert!(compare("qacc", native_data.qacc(), tight_data.qacc()).is_err());
    for model in [source_model, imported] {
        let mut data = model.make_data().unwrap();
        set_velocity(data.qvel_mut());
        data.forward().unwrap();
        compare("qacc", native_data.qacc(), data.qacc()).unwrap();
    }
}

#[test]
fn reduced_regressions_match_native() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let root = Path::new(REPROS);
    let assets: Assets = files(root)
        .into_iter()
        .map(|path| (relative(root, &path), fs::read(path).unwrap()))
        .collect();
    for entry in [
        "arm.urdf",
        "attached.xml",
        "box_margin.xml",
        "discrete_newton_contact.xml",
        "sloped_heightfield.xml",
        "compiler_include.xml",
        "statistic_include.xml",
        "position_dampratio.xml",
        "interpolated_mesh.xml",
        "interpolated_metric.xml",
        "interpolated_cg.xml",
        "option_include.xml",
        "default_sections.xml",
    ] {
        let check = || -> Result<(), String> {
            let native = library.load_bundle(entry, &assets[entry], &assets)?;
            let rust = Model::from_bytes(entry, &assets[entry], &assets)?;
            let native_mjb = native.to_hermetic_mjb()?;
            let rust_mjb = rust.to_hermetic_mjb()?;
            metadata(&native_mjb, &rust_mjb)?;
            let reference = File::read(&native_mjb)?;
            let candidate = File::read(&rust_mjb)?;
            let fields: &[&str] = match entry {
                "compiler_include.xml" => &["jnt_range"],
                "position_dampratio.xml" => &["actuator_biasprm"],
                "interpolated_mesh.xml" => &["body_mass"],
                "default_sections.xml" => &["geom_size", "geom_friction"],
                "box_margin.xml" => &["bvh_aabb"],
                _ => &[],
            };
            for &field in fields {
                let doubles = |file: &File<'_>| {
                    file.arrays[field]
                        .chunks_exact(8)
                        .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()))
                        .collect::<Vec<_>>()
                };
                compare(field, &doubles(&reference), &doubles(&candidate))?;
            }
            if entry == "statistic_include.xml" {
                let stats = rust.statistics();
                assert_eq!(stats.center.as_slice(), &[1., 2., 3.]);
                assert_eq!(stats.extent, 2.);
            }
            let imported = Model::from_bytes("transfer.mjb", &native_mjb, &Assets::new())?;
            let exported = library.load_mjb(&rust_mjb)?;
            trajectory(&native, rust.make_data()?)?;
            trajectory(&native, imported.make_data()?)?;
            trajectory(&native, exported.make_data()?)
        };
        check().unwrap_or_else(|error| panic!("{entry}: {error}"));
    }
}

#[test]
fn constraint_rows_follow_upstream_type_order() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let xml = br#"<mujoco>
      <option cone="elliptic"/>
      <worldbody>
        <geom name="floor" type="plane" size="1 1 .1"/>
        <body pos="0 0 .09">
          <joint name="slide" type="slide" axis="0 0 1" range="0 1"
                 frictionloss=".2"/>
          <geom name="ball" type="sphere" size=".1"/>
        </body>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let native = library
        .load_bundle("constraint-order.xml", xml, &assets)
        .unwrap();
    let rust = Model::from_bytes("constraint-order.xml", xml, &assets).unwrap();
    let mut native_data = native.make_data().unwrap();
    let mut rust_data = rust.make_data().unwrap();
    native_data.set_state(State::Position, &[-0.005]).unwrap();
    rust_data.set_state(State::Position, &[-0.005]).unwrap();
    native_data.forward();
    rust_data.forward().unwrap();

    let native_types = native_data
        .constraint_metadata_trace()
        .iter()
        .map(|metadata| {
            metadata
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse::<i32>()
                .unwrap()
        })
        .collect::<Vec<_>>();
    let rust_types = rust_data
        .constraint_metadata_trace()
        .iter()
        .map(|metadata| {
            if metadata.contains("FrictionLoss") {
                1
            } else if metadata.contains("Limit") {
                3
            } else if metadata.contains("FrictionlessContact") {
                5
            } else if metadata.contains("ContactPyramid") {
                6
            } else if metadata.contains("EllipticContact") || metadata.contains("EllipticFriction")
            {
                7
            } else {
                panic!("unrecognized constraint metadata {metadata}")
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(native_types, rust_types);
    assert!(native_types.contains(&1), "expected a DOF friction row");
    assert!(native_types.contains(&3), "expected a joint limit row");
    assert!(native_types.contains(&7), "expected elliptic contact rows");
}

#[test]
fn keyframe_mocap_and_plastic_quaternions_keep_native_normalization() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let xml = r#"<mujoco>
        <worldbody>
            <body mocap="true"><geom size=".1" contype="0" conaffinity="0"/></body>
            <body pos="1 0 0"><joint type="ball" stiffness="1" springyield="15"/><geom size=".1"/></body>
        </worldbody>
        <keyframe>
            <key name="tiny" mquat="0 1e-8 0 0" plastic="0 0 1e-8 0"/>
            <key name="scaled" mquat="0 2 0 0" plastic="0 0 2 0"/>
        </keyframe>
    </mujoco>"#;
    let native = Native::from_xml(xml, &assets).unwrap();
    let source = Model::from_xml(xml, &assets).unwrap();
    let imported =
        Model::from_bytes("keys.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let exported =
        Native::from_bytes("keys.mjb", &source.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let mut expected = native.make_data().unwrap();
    let mut exported = exported.make_data().unwrap();
    let mask = State::MocapQuaternion | State::Plastic;
    for index in 0..2 {
        expected.reset_keyframe(index).unwrap();
        exported.reset_keyframe(index).unwrap();
        let target = expected.state(mask);
        let component = [1e-8, 1.][index];
        assert_eq!(target, [0., component, 0., 0., 0., 0., component, 0.]);
        assert_eq!(exported.state(mask), target);
        for model in [&source, &imported] {
            let mut actual = model.make_data().unwrap();
            actual.reset_keyframe(index).unwrap();
            assert_eq!(actual.state(mask), target);
        }
    }
}

#[test]
fn ipc_split_steps_match_native_for_both_primal_solvers() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for solver in ["CG", "Newton"] {
        let xml = format!(
            r#"<mujoco>
            <option integrator="discrete" solver="{solver}" timestep=".002" tolerance="1e-12">
                <flag ipc="enable"/>
            </option>
            <worldbody>
                <geom type="plane" size="0 0 .05"/>
                <flexcomp name="cloth" type="grid" dim="2" count="2 2 1" spacing=".05 .05 .05"
                         radius=".005" mass=".08" pos="0 0 .012">
                    <contact selfcollide="none"/>
                    <elasticity young="110" poisson=".27" thickness=".004" elastic2d="stretch"/>
                </flexcomp>
            </worldbody>
            <sensor><framelinacc objtype="xbody" objname="cloth_0"/></sensor>
        </mujoco>"#
        );
        let native = Native::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let imported =
            Model::from_bytes("cloth.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported =
            Native::from_bytes("cloth.mjb", &rust.to_hermetic_mjb().unwrap(), &assets).unwrap();
        for split in [false, true] {
            let mut reference = native.make_data().unwrap();
            let mut exported = exported.make_data().unwrap();
            let mut candidates = [rust.make_data().unwrap(), imported.make_data().unwrap()];
            for dof in (2..reference.qvel().len()).step_by(3) {
                reference.qvel_mut()[dof] = -0.7;
                exported.qvel_mut()[dof] = -0.7;
                for candidate in &mut candidates {
                    candidate.qvel_mut()[dof] = -0.7;
                }
            }
            let mut reacted = false;
            for frame in 0..12 {
                if split {
                    reference.step1().unwrap();
                    reference.step2().unwrap();
                    exported.step1().unwrap();
                    exported.step2().unwrap();
                } else {
                    reference.step().unwrap();
                    exported.step().unwrap();
                }
                let force = reference.qfrc_constraint();
                reacted |= force.iter().any(|f| f.abs() > 0.1);
                let label = format!("{solver}/split={split}/frame={frame}");
                let check = |state: &[f64], constraints: &[f64], sensors: &[f64]| {
                    compare(&label, &reference.state(StateMask::PHYSICS), state).unwrap();
                    compare(&label, &force, constraints).unwrap();
                    compare(&label, reference.sensordata(), sensors).unwrap();
                };
                check(
                    &exported.state(StateMask::PHYSICS),
                    &exported.qfrc_constraint(),
                    exported.sensordata(),
                );
                for candidate in &mut candidates {
                    if split {
                        candidate.step1().unwrap();
                        candidate.step2().unwrap();
                    } else {
                        candidate.step().unwrap();
                    }
                    check(
                        &candidate.state(StateMask::PHYSICS),
                        &candidate.qfrc_constraint(),
                        candidate.sensordata(),
                    );
                }
            }
            assert!(reacted, "{solver}/split={split}");
        }
    }
}

#[test]
fn stepping_matches_native_across_integrators_and_solvers() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for integrator in ["Euler", "RK4", "implicit", "implicitfast", "discrete"] {
        for (solver, jacobian) in ["PGS", "CG", "Newton"]
            .into_iter()
            .flat_map(|solver| ["dense", "sparse"].map(|jacobian| (solver, jacobian)))
        {
            let xml = format!(
                r#"<mujoco>
                <option timestep=".002" integrator="{integrator}" solver="{solver}" jacobian="{jacobian}" iterations="80" tolerance="1e-12"/>
                <worldbody>
                    <geom type="plane" size="1 1 .1" condim="1"/>
                    <body pos="0 0 .092">
                        <joint name="height" type="slide" axis="0 0 1" damping=".3"/>
                        <geom size=".1" mass="1" condim="1"/>
                        <site name="probe" size=".02"/>
                    </body>
                </worldbody>
                <actuator><motor joint="height" gear=".5"/></actuator>
                <sensor><jointpos joint="height"/><jointvel joint="height"/>
                    <accelerometer site="probe"/></sensor>
            </mujoco>"#
            );
            let native = Native::from_xml(&xml, &assets).unwrap();
            let rust = Model::from_xml(&xml, &assets).unwrap();
            let expected_bytes = native.to_hermetic_mjb().unwrap();
            let actual_bytes = rust.to_hermetic_mjb().unwrap();
            compiled_layout(&expected_bytes, &actual_bytes).unwrap();
            let imported = Model::from_bytes("step.mjb", &expected_bytes, &assets).unwrap();
            let exported = Native::from_bytes("step.mjb", &actual_bytes, &assets).unwrap();
            for split in [false, true] {
                let mut reference = native.make_data().unwrap();
                let mut native_from_rust = exported.make_data().unwrap();
                let mut candidates = [rust.make_data().unwrap(), imported.make_data().unwrap()];
                for frame in 0..8 {
                    let control = 0.2 * (frame as f64 - 3.);
                    for data in [&mut reference, &mut native_from_rust] {
                        if split {
                            data.step1().unwrap();
                        }
                        data.ctrl_mut()[0] = control;
                        if split {
                            data.step2().unwrap();
                        } else {
                            data.step().unwrap();
                        }
                    }
                    let check = |time, state: &[f64], sensors: &[f64], constraints| {
                        let label =
                            format!("{integrator}/{solver}/{jacobian}/split={split}/frame={frame}");
                        assert_eq!(time, reference.time(), "{label}");
                        assert_eq!(constraints, reference.nefc(), "{label}");
                        compare(&label, &reference.state(StateMask::PHYSICS), state).unwrap();
                        compare(&label, reference.sensordata(), sensors).unwrap();
                    };
                    check(
                        native_from_rust.time(),
                        &native_from_rust.state(StateMask::PHYSICS),
                        native_from_rust.sensordata(),
                        native_from_rust.nefc(),
                    );
                    for data in &mut candidates {
                        if split {
                            let time = data.time();
                            data.step1().unwrap();
                            assert_eq!(data.time(), time);
                        }
                        data.ctrl_mut()[0] = control;
                        if split {
                            data.step2().unwrap();
                        } else {
                            data.step().unwrap();
                        }
                        check(
                            data.time(),
                            &data.state(StateMask::PHYSICS),
                            data.sensordata(),
                            data.nefc(),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn compact_geom_distance_catalog_matches_native() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let shapes = [
        r#"type="sphere" size=".2""#,
        r#"type="capsule" size=".2 .3""#,
        r#"type="ellipsoid" size=".2 .25 .3""#,
        r#"type="cylinder" size=".2 .3""#,
        r#"type="box" size=".2 .25 .3""#,
        r#"type="mesh" mesh="cube""#,
    ];
    for mode in ["enable", "disable"] {
        for (i, first) in shapes.iter().enumerate() {
            for second in &shapes[i..] {
                let xml = format!(
                    r#"<mujoco>
                    <option><flag nativeccd="{mode}"/></option>
                    <asset><mesh name="cube" vertex="-.2 -.25 -.3  -.2 -.25 .3  -.2 .25 -.3  -.2 .25 .3
                        .2 -.25 -.3  .2 -.25 .3  .2 .25 -.3  .2 .25 .3"/></asset>
                    <worldbody>
                        <geom {first}/>
                        <body pos=".6 0 0"><freejoint/><geom {second}/></body>
                    </worldbody>
                </mujoco>"#
                );
                let native = Native::from_xml(&xml, &assets).unwrap();
                let rust = Model::from_xml(&xml, &assets).unwrap();
                let mut expected = native.make_data().unwrap();
                let mut actual = rust.make_data().unwrap();
                for position in [0.6, 0.3] {
                    expected.qpos_mut()[0] = position;
                    actual.qpos_mut()[0] = position;
                    expected.kinematics();
                    actual.kinematics();
                    for (a, b) in [(0, 1), (1, 0)] {
                        for cutoff in [-0.15, -0.05, 0., 0.5] {
                            let reference = expected.geom_distance(a, b, cutoff).unwrap();
                            let candidate = actual.geom_distance(a, b, cutoff).unwrap();
                            assert_eq!(
                                candidate.distance < cutoff,
                                reference.distance < cutoff,
                                "{first}/{second} with nativeccd={mode}, order {a}/{b}, x={position}, cutoff={cutoff}: {candidate:?} vs {reference:?}"
                            );
                            assert!(
                                (candidate.distance - reference.distance).abs() < 0.02,
                                "{first}/{second} with nativeccd={mode}, order {a}/{b}, x={position}, cutoff={cutoff}: {candidate:?} vs {reference:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rigid_contact_capacity_catalog_matches_native() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for (nativeccd, multiccd) in [
        ("enable", "enable"),
        ("enable", "disable"),
        ("disable", "enable"),
        ("disable", "disable"),
    ] {
        let xml = format!(
            r#"<mujoco>
            <option sdf_initpoints="11"><flag nativeccd="{nativeccd}" multiccd="{multiccd}"/></option>
            <extension><plugin plugin="mujoco.sdf.torus"><instance name="ring"/></plugin></extension>
            <asset>
                <mesh name="tetra" vertex="0 0 0  .2 0 0  0 .2 0  0 0 .2"/>
                <hfield name="terrain" nrow="2" ncol="2" size="1 1 .3 .1" elevation="0 1 0 1"/>
            </asset>
            <worldbody>
                <geom type="plane" size="1 1 .1"/>
                <geom type="hfield" hfield="terrain" pos="3 0 0"/>
                <geom type="sphere" size=".1" pos="6 0 0"/>
                <geom type="capsule" size=".1 .2" pos="9 0 0"/>
                <geom type="ellipsoid" size=".1 .15 .2" pos="12 0 0"/>
                <geom type="cylinder" size=".1 .2" pos="15 0 0"/>
                <geom type="box" size=".1 .15 .2" pos="18 0 0"/>
                <geom type="mesh" mesh="tetra" pos="21 0 0"/>
                <geom type="sdf" mesh="tetra" pos="24 0 0"><plugin instance="ring"/></geom>
            </worldbody>
        </mujoco>"#
        );
        let native = Native::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let imported =
            Model::from_bytes("pairs.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported =
            Native::from_bytes("pairs.mjb", &rust.to_hermetic_mjb().unwrap(), &assets).unwrap();
        assert_eq!(native.geoms().len(), 9);
        for first in 0..9 {
            for second in 0..9 {
                for margin in [false, true] {
                    let expected = native.max_contact(first, second, margin);
                    let actual = [
                        rust.max_contact(first, second, margin),
                        imported.max_contact(first, second, margin),
                        exported.max_contact(first, second, margin),
                    ];
                    assert_eq!(
                        actual, [expected; 3],
                        "{first}/{second}, nativeccd={nativeccd}, multiccd={multiccd}, margin={margin}"
                    );
                }
            }
        }
    }
}

#[test]
fn ball_joint_in_parent_wraps_rotational_setpoints() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for integrator in ["Euler", "RK4"] {
        let xml = format!(
            r#"<mujoco>
                <option integrator="{integrator}" gravity="0 0 0"/>
                <worldbody><body><joint name="ball" type="ball"/><geom size=".1" mass="1"/></body></worldbody>
                <actuator>
                    <position jointinparent="ball" gear="0 0 2" kp=".01"/>
                    <position jointinparent="ball" gear="0 1 0" kp=".01" timeconst=".1"/>
                </actuator>
            </mujoco>"#
        );
        let native = Native::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.qpos_mut().copy_from_slice(&[0.8, 0.36, 0.48, 0.]);
        native.qvel_mut().copy_from_slice(&[0.1, -0.2, 0.3]);
        native.ctrl_mut().copy_from_slice(&[13., 7.]);
        native.set_state(State::Activation, &[7.]).unwrap();
        rust.set_state(
            StateMask::INTEGRATION,
            &native.state(StateMask::INTEGRATION),
        )
        .unwrap();
        native.forward().unwrap();
        rust.forward().unwrap();
        compare(
            "parent-frame length",
            &native.actuator_length(),
            &rust.actuator_length(),
        )
        .unwrap();
        compare(
            "parent-frame velocity",
            native.actuator_velocity(),
            rust.actuator_velocity(),
        )
        .unwrap();
        compare(
            "parent-frame force",
            native.actuator_force(),
            rust.actuator_force(),
        )
        .unwrap();
        for _ in 0..3 {
            native.step().unwrap();
            rust.step().unwrap();
            compare(
                "wrapped parent-frame activation",
                &native.state(State::Activation),
                &rust.state(State::Activation),
            )
            .unwrap();
        }
        assert!(rust.state(State::Activation)[0] < 4.);
    }
}

#[test]
fn rotational_pid_preserves_integral_state_from_checkpoint() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for disabled_groups in ["", "1"] {
        let xml = format!(
            r#"<mujoco>
                <option actuatorgroupdisable="{disabled_groups}"/>
                <worldbody><body><joint name="ball" type="ball"/><geom size=".1"/></body></worldbody>
                <actuator><pid joint="ball" input="pos" ki="1" imax="10" group="1"/></actuator>
            </mujoco>"#
        );
        let native = Native::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        native.set_state(State::Activation, &[4.]).unwrap();
        native.set_state(State::Control, &[0.25]).unwrap();
        rust.set_state(
            StateMask::INTEGRATION,
            &native.state(StateMask::INTEGRATION),
        )
        .unwrap();
        for _ in 0..4 {
            native.step().unwrap();
            rust.step().unwrap();
            compare(
                "rotational PID integral",
                &native.state(State::Activation),
                &rust.state(State::Activation),
            )
            .unwrap();
        }
    }
}

#[test]
fn actuator_catalog_matches_native_forward_and_step() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let xml = r#"<mujoco>
        <option timestep=".002"/>
        <default><default class="plugin_servo">
            <position gear="2" ctrlrange="-.5 .5" kp="3" timeconst=".1"/>
        </default></default>
        <extension><plugin plugin="mujoco.pid"/></extension>
        <worldbody>
            <geom type="plane" size="2 2 .1"/>
            <body name="carrier" pos="0 0 .095">
                <joint name="slide" type="slide" axis="1 0 0"/>
                <geom size=".1" mass="1"/>
            </body>
            <body pos="1 0 1"><joint name="ball" type="ball"/><geom size=".07" mass=".3"/></body>
        </worldbody>
        <tendon><fixed name="cable"><joint joint="slide" coef="1"/></fixed></tendon>
        <actuator>
            <general name="general" joint="slide" dyntype="filterexact" dynprm=".1" gainprm="2"/>
            <motor name="motor" tendon="cable" gear=".5"/>
            <position name="position" joint="slide" kp="2" kv=".1" timeconst=".1"/>
            <velocity name="velocity" joint="slide" kv=".2"/>
            <intvelocity name="intvelocity" joint="slide" kp="3" actrange="-1 1"/>
            <damper name="damper" joint="slide" kv=".5" ctrlrange="0 1"/>
            <cylinder name="cylinder" joint="slide" timeconst=".1" area=".04"/>
            <muscle name="muscle" tendon="cable" lengthrange="0 1" force="1"/>
            <adhesion name="adhesion" body="carrier" gain=".5" ctrlrange="0 1"/>
            <orientation name="orientation" joint="ball" input="quat" kp="2" kv=".1"/>
            <pid name="pid" joint="slide" input="pos vel ff" kp="2" ki="1" kv=".1"/>
            <general name="integrated_orientation" joint="ball" gaintype="so3" biastype="so3"
                     dyntype="integrator" gainprm="2" biasprm="0 -2 -.1" actdim="0"/>
            <general name="integrated_pid" joint="slide" gaintype="pid" biastype="affine"
                     dyntype="pid" gainprm="1" biasprm="0 -2 -.1" actdim="0"/>
            <dcmotor name="dcmotor" joint="slide" resistance="1" motorconst=".5"/>
            <general name="limited_motor_state" joint="slide" gaintype="dcmotor" biastype="dcmotor"
                     dyntype="dcmotor" gainprm="1 .5" dynprm=".01" actearly="true"
                     actlimited="true" actrange="-.001 .001"/>
            <general name="uncoupled_voltage" joint="slide" gaintype="dcmotor" biastype="dcmotor"
                     dyntype="dcmotor" gainprm="1 0" dynprm=".01 0 0 0 0 0 0 -1"
                     input="voltage" actearly="true"/>
            <dcmotor name="passive_motor" joint="slide" input="none" resistance="1"
                     lugre="1 .02 .1 .2 .3"/>
            <dcmotor name="controlled_motor" joint="slide" input="pos vel ff voltage"
                     resistance="1" motorconst=".5" controller="2 .25 .1 .5 .4 2"/>
            <plugin name="plugin" joint="slide" plugin="mujoco.pid" actdim="1">
                <config key="kp" value="2"/><config key="ki" value="1"/>
            </plugin>
            <plugin name="inherited_plugin" class="plugin_servo" joint="slide" plugin="mujoco.pid">
                <config key="kp" value="2"/>
            </plugin>
        </actuator>
    </mujoco>"#;
    let native = Native::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let expected = native.to_hermetic_mjb().unwrap();
    let actual = rust.to_hermetic_mjb().unwrap();
    compiled_layout(&expected, &actual).unwrap();
    let imported = Model::from_bytes("actuators.mjb", &expected, &assets).unwrap();
    let exported = Native::from_bytes("actuators.mjb", &actual, &assets).unwrap();
    let mut reference = native.make_data().unwrap();
    reference.qpos_mut()[0] = 0.2;
    reference.qvel_mut().copy_from_slice(&[0.1, 0.2, -0.3, 0.4]);
    let inputs = native
        .actuator_controls(native.actuator_id("orientation").unwrap())
        .unwrap();
    reference.ctrl_mut().fill(0.1);
    reference.ctrl_mut()[inputs].copy_from_slice(&[1., 0., 0., 0.]);
    let state = reference.state(StateMask::INTEGRATION);
    let mut from_export = exported.make_data().unwrap();
    let mut candidates = [rust.make_data().unwrap(), imported.make_data().unwrap()];
    from_export
        .set_state(StateMask::INTEGRATION, &state)
        .unwrap();
    for data in &mut candidates {
        data.set_state(StateMask::INTEGRATION, &state).unwrap();
    }
    for frame in 0..4 {
        if frame == 0 {
            reference.forward().unwrap();
            from_export.forward().unwrap();
        } else {
            reference.step().unwrap();
            from_export.step().unwrap();
        }
        let check =
            |length: &[f64], velocity: &[f64], force: &[f64], rate: &[f64], activation: &[f64]| {
                compare("actuator length", &reference.actuator_length(), length).unwrap();
                compare("actuator velocity", reference.actuator_velocity(), velocity).unwrap();
                compare("actuator force", reference.actuator_force(), force).unwrap();
                compare("activation rate", reference.act_dot(), rate).unwrap();
                compare(
                    "activation state",
                    &reference.state(State::Activation),
                    activation,
                )
                .unwrap();
            };
        check(
            &from_export.actuator_length(),
            from_export.actuator_velocity(),
            from_export.actuator_force(),
            from_export.act_dot(),
            &from_export.state(State::Activation),
        );
        for data in &mut candidates {
            if frame == 0 {
                data.forward().unwrap();
            } else {
                data.step().unwrap();
            }
            check(
                &data.actuator_length(),
                data.actuator_velocity(),
                data.actuator_force(),
                data.act_dot(),
                &data.state(State::Activation),
            );
        }
    }
}

#[test]
fn attached_plugin_actuator_uses_child_defaults() {
    use crate::backends::native::Model as Native;

    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let parent = r#"<mujoco>
        <asset><model name="child" file="child.xml"/></asset>
        <worldbody><attach model="child" prefix="mounted/"/></worldbody>
    </mujoco>"#;
    let child = r#"<mujoco>
        <default><default class="servo">
            <position gear="2" ctrlrange="-.5 .5" kp="3" timeconst=".1"/>
        </default></default>
        <extension><plugin plugin="mujoco.pid"/></extension>
        <worldbody><body name="slider"><joint name="x" type="slide"/><geom size=".1"/></body></worldbody>
        <actuator><plugin name="drive" class="servo" joint="x" plugin="mujoco.pid">
            <config key="kp" value="2"/>
        </plugin></actuator>
    </mujoco>"#;
    let named = child.replace(
        r#"<extension><plugin plugin="mujoco.pid"/></extension>"#,
        r#"<extension><plugin plugin="mujoco.pid">
            <instance name="servo"><config key="kp" value="2"/></instance>
            <instance name="unused"><config key="kp" value="3"/></instance>
        </plugin></extension>"#,
    ).replace(
        r#"class="servo" joint="x" plugin="mujoco.pid">
            <config key="kp" value="2"/>
        </plugin>"#,
        r#"class="servo" joint="x" instance="servo"/>"#,
    );
    for child in [child, &named] {
        let assets = Assets::from([("child.xml".into(), child.as_bytes().to_vec())]);
        let native = Native::from_xml(parent, &assets).unwrap();
        let rust = Model::from_xml(parent, &assets).unwrap();
        compiled_layout(&native.to_hermetic_mjb().unwrap(), &rust.to_hermetic_mjb().unwrap()).unwrap();
        assert_eq!(rust.actuator_id("mounted/drive"), Some(0));
        assert_eq!(rust.plugin_count(), 1);
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        for control in [0.75, -0.1, -0.75] {
            native.ctrl_mut()[0] = control;
            rust.ctrl_mut()[0] = control;
            native.step().unwrap();
            rust.step().unwrap();
            compare("attached actuator force", native.actuator_force(), rust.actuator_force()).unwrap();
            compare(
                "attached actuator activation",
                &native.state(State::Activation),
                &rust.state(State::Activation),
            )
            .unwrap();
        }
    }
}

#[test]
fn attached_sdf_and_touch_grid_plugins_match_native() {
    use crate::backends::native::Model as Native;

    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let parent = r#"<mujoco>
        <asset><model name="child" file="child.xml"/></asset>
        <worldbody><attach model="child" prefix="mounted/"/></worldbody>
    </mujoco>"#;
    let child = r#"<mujoco>
        <extension>
            <plugin plugin="mujoco.sdf.torus"><instance name="ring">
                <config key="radius1" value=".15"/><config key="radius2" value=".25"/>
            </instance></plugin>
            <plugin plugin="mujoco.sensor.touch_grid"/>
        </extension>
        <asset><mesh name="ring"><plugin instance="ring"/></mesh></asset>
        <worldbody>
            <geom type="sdf" name="ring" mesh="ring" pos="2 0 0"><plugin instance="ring"/></geom>
            <geom type="plane" size="1 1 .1" condim="6"/>
            <body name="ball" pos="0 0 .095">
                <freejoint/><geom size=".1" mass="1" condim="6"/>
                <body><site name="pad" pos="-.035 .01 0" euler="0 0 30"/></body>
            </body>
        </worldbody>
        <sensor>
            <plugin name="grid" plugin="mujoco.sensor.touch_grid" objtype="site" objname="pad">
                <config key="size" value="5 3"/><config key="fov" value="60 45"/>
                <config key="gamma" value=".5"/><config key="nchannel" value="6"/>
            </plugin>
        </sensor>
    </mujoco>"#;
    let assets = Assets::from([("child.xml".into(), child.as_bytes().to_vec())]);
    let native = Native::from_xml(parent, &assets).unwrap();
    let rust = Model::from_xml(parent, &assets).unwrap();
    let native_bytes = native.to_hermetic_mjb().unwrap();
    let rust_bytes = rust.to_hermetic_mjb().unwrap();
    compiled_layout(&native_bytes, &rust_bytes).unwrap();
    let imported = Model::from_bytes("official.mjb", &native_bytes, &assets).unwrap();
    let exported = Native::from_bytes("rust.mjb", &rust_bytes, &assets).unwrap();
    let origin = [2., 0., 1.];
    let direction = [0., 0., -1.];
    for (rust, native) in [(&rust, &exported), (&imported, &native)] {
        let mut b = native.make_data().unwrap();
        let mut a = rust.make_data().unwrap();
        a.forward().unwrap();
        b.forward().unwrap();
        assert_eq!(rust.sensor_id("mounted/grid"), Some(0));
        assert!(b.sensordata().iter().any(|&value| value > 0.));
        compare("attached touch grid", b.sensordata(), a.sensordata()).unwrap();
        let expected = b.ray(origin, direction, Default::default()).unwrap().unwrap();
        let actual = a.ray(origin, direction, Default::default()).unwrap().unwrap();
        assert_eq!(Some(expected.geom), rust.geom_id("mounted/ring"));
        assert_eq!(expected.geom, actual.geom);
        assert!((expected.distance - actual.distance).abs() < 1e-6);
    }
}

#[test]
fn sensor_catalog_matches_native_through_all_stages() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let xml = r#"<mujoco>
        <compiler angle="radian"/>
        <extension><plugin plugin="mujoco.sensor.touch_grid"/></extension>
        <asset><mesh name="taxels" vertex="-.02 -.02 -.1  .02 -.02 -.1  0 .02 -.1  0 0 -.08"/></asset>
        <worldbody>
            <geom name="floor" type="plane" size="2 2 .1"/>
            <camera name="cam" pos="0 0 2"/>
            <body name="carrier" pos="0 0 .095">
                <joint name="slide" type="slide" axis="1 0 0" range="-.2 .2"/>
                <geom name="probe" size=".1" mass="1"/>
                <site name="pad" type="box" size=".15 .15 .15"/>
            </body>
            <body name="bob" pos="1 0 1"><joint name="ball" type="ball"/><geom size=".07" mass=".3"/></body>
        </worldbody>
        <tendon><fixed name="cable" range="-.15 .15"><joint joint="slide" coef="1"/></fixed></tendon>
        <actuator><motor name="motor" joint="slide"/><motor name="winch" tendon="cable"/></actuator>
        <sensor>
            <touch site="pad"/><accelerometer site="pad"/><velocimeter site="pad"/><gyro site="pad"/>
            <force site="pad"/><torque site="pad"/><magnetometer site="pad"/><rangefinder site="pad"/>
            <camprojection site="pad" camera="cam"/><jointpos joint="slide"/><jointvel joint="slide"/>
            <tendonpos tendon="cable"/><tendonvel tendon="cable"/>
            <actuatorpos actuator="motor"/><actuatorvel actuator="motor"/><actuatorfrc actuator="motor"/>
            <jointactuatorfrc joint="slide"/><tendonactuatorfrc tendon="cable"/>
            <ballquat joint="ball"/><ballangvel joint="ball"/>
            <jointlimitpos joint="slide"/><jointlimitvel joint="slide"/><jointlimitfrc joint="slide"/>
            <tendonlimitpos tendon="cable"/><tendonlimitvel tendon="cable"/><tendonlimitfrc tendon="cable"/>
            <framepos objtype="site" objname="pad"/><framequat objtype="site" objname="pad"/>
            <framexaxis objtype="site" objname="pad"/><frameyaxis objtype="site" objname="pad"/>
            <framezaxis objtype="site" objname="pad"/><framelinvel objtype="site" objname="pad"/>
            <frameangvel objtype="site" objname="pad"/><framelinacc objtype="site" objname="pad"/>
            <frameangacc objtype="site" objname="pad"/>
            <subtreecom body="carrier"/><subtreelinvel body="carrier"/><subtreeangmom body="carrier"/>
            <insidesite objtype="geom" objname="probe" site="pad"/>
            <distance geom1="floor" geom2="probe"/><normal geom1="floor" geom2="probe"/>
            <fromto geom1="floor" geom2="probe"/>
            <contact geom1="floor" geom2="probe" data="found dist"/>
            <e_potential/><e_kinetic/><clock/><tactile geom="probe" mesh="taxels"/>
            <plugin plugin="mujoco.sensor.touch_grid" objtype="site" objname="pad">
                <config key="size" value="3 3"/><config key="fov" value="60 45"/>
            </plugin>
            <user dim="2" needstage="acc"/>
        </sensor>
    </mujoco>"#;
    let native = Native::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let expected_bytes = native.to_hermetic_mjb().unwrap();
    let image = File::read(&expected_bytes).unwrap();
    assert_eq!(image.count("nsensor"), 49);
    for i in 0..49 {
        assert_eq!(image.int("sensor_type", i).unwrap(), i as i32);
    }
    let actual_bytes = rust.to_hermetic_mjb().unwrap();
    compiled_layout(&expected_bytes, &actual_bytes).unwrap();
    let imported = Model::from_bytes("sensors.mjb", &expected_bytes, &assets).unwrap();
    let exported = Native::from_bytes("sensors.mjb", &actual_bytes, &assets).unwrap();
    let mut expected = native.make_data().unwrap();
    expected.qpos_mut()[0] = 0.25;
    expected.qvel_mut().copy_from_slice(&[0.1, 0.2, -0.3, 0.4]);
    expected.ctrl_mut().copy_from_slice(&[0.3, 0.2]);
    expected.forward().unwrap();
    let compare_sensors = |actual: &[f64]| {
        for i in 0..49 {
            let start = image.int("sensor_adr", i).unwrap() as usize;
            let end = start + image.int("sensor_dim", i).unwrap() as usize;
            compare(
                &format!("sensor type {i}"),
                &expected.sensordata()[start..end],
                &actual[start..end],
            )
            .unwrap();
        }
    };
    for model in [&rust, &imported] {
        let mut data = model.make_data().unwrap();
        data.qpos_mut().copy_from_slice(expected.qpos());
        data.qvel_mut().copy_from_slice(expected.qvel());
        data.ctrl_mut().copy_from_slice(expected.ctrl());
        data.forward().unwrap();
        compare_sensors(data.sensordata());
    }
    let mut exported = exported.make_data().unwrap();
    exported.qpos_mut().copy_from_slice(expected.qpos());
    exported.qvel_mut().copy_from_slice(expected.qvel());
    exported.ctrl_mut().copy_from_slice(expected.ctrl());
    exported.forward().unwrap();
    compare_sensors(exported.sensordata());
}

#[test]
fn sensor_disable_preserves_outputs_across_evaluation_stages() {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    for (flag, expected) in [("enable", [0.25, 0.5, 1.]), ("disable", [0.; 3])] {
        let xml = format!(
            r#"<mujoco><option gravity="0 0 0"><flag sensor="{flag}"/></option>
            <worldbody><body><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
            <actuator><motor name="motor" joint="slide"/></actuator>
            <sensor><jointpos joint="slide"/><jointvel joint="slide"/>
            <actuatorfrc actuator="motor"/></sensor></mujoco>"#
        );
        let native = Native::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let imported =
            Model::from_bytes("sensors.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported =
            Native::from_bytes("sensors.mjb", &rust.to_hermetic_mjb().unwrap(), &assets).unwrap();
        for (rust, native) in [(&rust, &exported), (&imported, &native)] {
            let mut actual = rust.make_data().unwrap();
            let mut reference = native.make_data().unwrap();
            actual.qpos_mut()[0] = 0.25;
            reference.qpos_mut()[0] = 0.25;
            actual.qvel_mut()[0] = 0.5;
            reference.qvel_mut()[0] = 0.5;
            actual.ctrl_mut()[0] = 1.;
            reference.ctrl_mut()[0] = 1.;
            actual.forward().unwrap();
            reference.forward().unwrap();
            assert_eq!(reference.sensordata(), expected, "{flag}");
            assert_eq!(actual.sensordata(), expected, "{flag}");
        }
    }
}

#[test]
fn compiled_option_switches_match_upstream() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let assets = Assets::new();
    let flags = [
        "constraint",
        "equality",
        "frictionloss",
        "limit",
        "contact",
        "spring",
        "damper",
        "gravity",
        "clampctrl",
        "warmstart",
        "filterparent",
        "actuation",
        "refsafe",
        "sensor",
        "midphase",
        "eulerdamp",
        "autoreset",
        "nativeccd",
        "island",
        "multiccd",
        "override",
        "energy",
        "fwdinv",
        "invdiscrete",
        "sleep",
        "diagexact",
        "ipc",
        "speculative",
    ];
    let compare = |xml: String, label: &str| {
        let native = library
            .load_bundle("flags.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let expected = native.to_hermetic_mjb().unwrap();
        let actual = rust.to_hermetic_mjb().unwrap();
        compiled_layout(&expected, &actual).unwrap_or_else(|error| panic!("{label}: {error}"));
        let exported = library.load_mjb(&actual).unwrap();
        compiled_layout(&expected, &exported.to_hermetic_mjb().unwrap())
            .unwrap_or_else(|error| panic!("{label}, Rust-to-native MJB: {error}"));
        let imported = Model::from_bytes("flags.mjb", &expected, &assets).unwrap();
        compiled_layout(&expected, &imported.to_hermetic_mjb().unwrap())
            .unwrap_or_else(|error| panic!("{label}, imported MJB: {error}"));
    };
    for flag in flags {
        for value in ["enable", "disable"] {
            compare(
                format!(
                    r#"<mujoco><option integrator="discrete"><flag {flag}="{value}"/></option></mujoco>"#
                ),
                flag,
            );
        }
    }
    compare(
        r#"<mujoco><option timestep=".003" impratio="2" tolerance="1e-7"
          ls_tolerance=".02" noslip_tolerance="2e-6" ccd_tolerance="3e-6"
          sleep_tolerance=".002" gravity="1 2 -3" wind="4 5 6" magnetic="7 8 9"
          density="1.2" viscosity=".001" o_margin=".01" o_solref=".03 .8"
          o_solimp=".8 .9 .002 .4 3" o_friction=".7 .6 .005 .0002 .0003"
          iterations="90" ls_iterations="30" noslip_iterations="2" ccd_iterations="25"
          sdf_iterations="9" sdf_initpoints="35"/></mujoco>"#
            .into(),
        "nondefault scalar and vector options",
    );
    for (attribute, values) in [
        ("integrator", "Euler RK4 implicit implicitfast discrete"),
        ("cone", "pyramidal elliptic"),
        ("jacobian", "dense sparse auto"),
        ("solver", "PGS CG Newton"),
    ] {
        for value in values.split_whitespace() {
            compare(
                format!(r#"<mujoco><option {attribute}="{value}"/></mujoco>"#),
                attribute,
            );
        }
    }
    let groups = (0..31)
        .map(|group| group.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    compare(
        format!(
            r#"<mujoco><option actuatorgroupdisable="{groups}"/><option actuatorgroupdisable="30"/></mujoco>"#
        ),
        "actuator groups across option sections",
    );
    let excessive = format!(r#"<mujoco><option actuatorgroupdisable="{groups} 30"/></mujoco>"#);
    assert!(
        library
            .load_bundle("flags.xml", excessive.as_bytes(), &assets)
            .is_err()
    );
    assert!(Model::from_xml(&excessive, &assets).is_err());
}

#[test]
fn signed_joint_friction_rows_match_native() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let assets = Assets::new();
    for solver in ["Newton", "CG", "PGS"] {
        let xml = format!(
            r#"<mujoco><option solver="{solver}" gravity="0 0 0"/>
            <worldbody><body><joint type="slide" frictionloss="-.5"/>
            <geom size=".1" mass="1"/></body></worldbody></mujoco>"#
        );
        let native = library
            .load_bundle("friction.xml", xml.as_bytes(), &assets)
            .unwrap();
        let source = Model::from_xml(&xml, &assets).unwrap();
        let imported =
            Model::from_bytes("friction.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        for velocity in [-1., 0., 1.] {
            let mut expected = native.make_data().unwrap();
            expected.qvel_mut()[0] = velocity;
            expected.forward();
            assert_eq!(expected.nefc(), 1);
            for model in [&source, &imported] {
                let mut data = model.make_data().unwrap();
                data.qvel_mut()[0] = velocity;
                data.forward().unwrap();
                assert_eq!(data.nefc(), 1);
                assert!(
                    (data.qacc()[0] - expected.qacc()[0]).abs() < 1e-10,
                    "{solver}, velocity {velocity}: {:?} vs {:?}",
                    data.qacc(),
                    expected.qacc()
                );
            }
        }
    }
}

#[test]
fn signed_joint_armature_and_tendon_friction_match_native() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let assets = Assets::new();
    let xml = br#"<mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
            <body><joint name="slide" type="slide" armature="-.25"/><geom size=".1" mass="1"/></body>
        </worldbody>
        <tendon><fixed name="cable" frictionloss="-2"><joint joint="slide" coef="1"/></fixed></tendon>
        <actuator><motor joint="slide"/></actuator>
    </mujoco>"#;
    let native = library.load_bundle("signed.xml", xml, &assets).unwrap();
    let rust = Model::from_bytes("signed.xml", xml, &assets).unwrap();
    let imported =
        Model::from_bytes("signed.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
    for (rust, native) in [(&rust, &exported), (&imported, &native)] {
        let mut actual = rust.make_data().unwrap();
        let mut expected = native.make_data().unwrap();
        actual.ctrl_mut()[0] = 1.5;
        expected.ctrl_mut()[0] = 1.5;
        actual.forward().unwrap();
        expected.forward();
        assert_eq!(expected.nefc(), 0);
        assert_eq!(actual.nefc(), 0);
        assert!((expected.qacc()[0] - 2.).abs() < 1e-12);
        assert!((actual.qacc()[0] - expected.qacc()[0]).abs() < 1e-12);
    }
}

#[test]
fn mixed_elliptic_friction_reference_inherits_normal_reference() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let assets = Assets::new();
    for integrator in ["Euler", "discrete"] {
        let xml = format!(
            r#"<mujoco>
            <option timestep=".01" integrator="{integrator}" cone="elliptic"/>
            <worldbody>
                <geom name="floor" type="plane" size="1 1 .1"/>
                <body pos="0 0 .035"><freejoint/><geom name="ball" size=".04"/></body>
            </worldbody>
            <contact><pair geom1="floor" geom2="ball" condim="3"
                solref=".08 .7" solreffriction=".02 -2"/></contact>
        </mujoco>"#
        );
        let native = library
            .load_bundle("friction.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let imported =
            Model::from_bytes("friction.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let mut expected = native.make_data().unwrap();
        expected.qvel_mut()[..2].copy_from_slice(&[1., 2.]);
        expected.forward();
        let expected = expected.constraint_reference_trace();
        assert_eq!(expected.len(), 3, "{integrator}");
        for model in [&rust, &imported] {
            let mut data = model.make_data().unwrap();
            data.qvel_mut()[..2].copy_from_slice(&[1., 2.]);
            data.forward().unwrap();
            let actual = data.constraint_reference_trace();
            assert_eq!(actual.len(), expected.len(), "{integrator}");
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 1e-10),
                "{integrator}: {actual:?} vs {expected:?}"
            );
        }
    }
}

#[test]
fn discrete_contact_reference_accelerations_match_native() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let root = Path::new(REPROS);
    let entry = "discrete_newton_contact.xml";
    let source = fs::read(root.join(entry)).unwrap();
    let assets: Assets = files(root)
        .into_iter()
        .map(|path| (relative(root, &path), fs::read(path).unwrap()))
        .collect();
    let native_model = library.load_bundle(entry, &source, &assets).unwrap();
    let rust_model = Model::from_bytes(entry, &source, &assets).unwrap();
    let mut native_data = native_model.make_data().unwrap();
    let mut rust_data = rust_model.make_data().unwrap();

    native_data.forward();
    rust_data.forward().unwrap();

    let native_aref = native_data.constraint_reference_trace();
    let rust_aref = rust_data.constraint_reference_trace();
    assert_eq!(native_aref.len(), rust_aref.len());
    assert!(
        !native_aref.is_empty(),
        "fixture must exercise discrete contact references"
    );
    assert_eq!(native_aref, rust_aref);
}

#[test]
fn sphere_flex_triangle_witness_uses_upstream_normalization_order() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let root = Path::new(REPROS);
    let entry = "discrete_newton_contact.xml";
    let source = fs::read(root.join(entry)).unwrap();
    let assets: Assets = files(root)
        .into_iter()
        .map(|path| (relative(root, &path), fs::read(path).unwrap()))
        .collect();
    let native_model = library.load_bundle(entry, &source, &assets).unwrap();
    let rust_model = Model::from_bytes(entry, &source, &assets).unwrap();
    let mut native_data = native_model.make_data().unwrap();
    let mut rust_data = rust_model.make_data().unwrap();
    native_data.forward();
    rust_data.forward().unwrap();

    let contact = |geometry: &[f64]| -> [f64; 9] {
        let record = geometry
            .chunks_exact(9)
            .find(|record| record[0] == 0. && record[1] == -1.)
            .expect("fixture must contain a sphere-flex triangle contact");
        record.try_into().unwrap()
    };
    let native = contact(&native_data.contact_geometry_trace());
    let rust = contact(&rust_data.contact_geometry_trace());
    assert_eq!(&native[2..5], &rust[2..5]);
    assert_eq!(native[8].to_bits(), rust[8].to_bits());
    assert!(
        native[5..8]
            .iter()
            .zip(&rust[5..8])
            .all(|(native, rust)| (native - rust).abs() <= 2.5e-16),
        "sphere-flex normal: native {:?}, Rust {:?}",
        &native[5..8],
        &rust[5..8]
    );
}

#[test]
fn repository_plugin_binary_uses_the_native_registry() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = native::Library::open_installed().unwrap();
    if library
        .plugin_slot("mujoco_world.kinematic_position")
        .is_err()
        && env::var_os("MUJOCO_PARITY_STRICT").is_none()
    {
        return;
    }
    let xml = br#"<mujoco>
      <extension>
        <plugin plugin="mujoco_world.kinematic_position">
          <instance name="drive">
            <config key="joints" value="slide"/>
            <config key="outputs" value="servo"/>
            <config key="kp" value="30"/>
            <config key="kv" value="5"/>
          </instance>
        </plugin>
      </extension>
      <worldbody><body><joint name="slide" type="slide"/><geom size=".1"/></body></worldbody>
      <actuator><plugin name="servo" instance="drive" joint="slide"/></actuator>
    </mujoco>"#;
    let assets = Assets::new();
    let reference = library.load_bundle("drive.xml", xml, &assets).unwrap();
    let rust = Model::from_bytes("drive.xml", xml, &assets).unwrap();
    let mut binary = rust.to_hermetic_mjb().unwrap();
    let field = File::read(&binary).unwrap().arrays["plugin"];
    let offset = field.as_ptr() as usize - binary.as_ptr() as usize;
    // A valid repository payload can come from a registry with a different slot layout.
    binary[offset..offset + 4].copy_from_slice(&1000_i32.to_le_bytes());
    let transferred = library.load_mjb(&binary).unwrap();
    trajectory(&reference, transferred.make_data().unwrap()).unwrap();
    let native_mjb = reference.to_hermetic_mjb().unwrap();
    let imported = Model::from_bytes("drive.mjb", &native_mjb, &assets).unwrap();
    trajectory(&reference, imported.make_data().unwrap()).unwrap();
}

#[test]
fn both_backends_reject_unknown_plugins() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    const XML: &str = r#"<mujoco><extension>
        <plugin plugin="example.third_party"><instance name="unknown"/></plugin>
        </extension></mujoco>"#;
    for error in [
        crate::backends::rust::Model::from_xml(XML, &Assets::new()).err(),
        crate::backends::native::Model::from_xml(XML, &Assets::new()).err(),
    ] {
        assert_eq!(
            error.as_deref(),
            Some("Unsupported MuJoCo plugin \"example.third_party\"")
        );
    }
}

#[test]
fn qpos0_reference_weights_match_native_mjb() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
      <body name="ball"><freejoint/><geom type="sphere" size=".02" mass=".05"/></body>
      <body name="bat" pos="0 0 .5"><joint name="hinge" type="hinge"/>
        <geom type="box" size=".006 .3 .07" mass=".4"/></body>
      </worldbody></mujoco>"#;
    let assets = Assets::new();
    let native = crate::backends::native::Model::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let native_bytes = native.to_hermetic_mjb().unwrap();
    let rust_bytes = rust.to_hermetic_mjb().unwrap();
    let native = File::read(&native_bytes).unwrap();
    let rust = File::read(&rust_bytes).unwrap();
    for field in ["body_invweight0", "dof_M0", "dof_invweight0"] {
        let decode = |values: &[u8]| {
            values
                .chunks_exact(8)
                .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            decode(&native.arrays[field]),
            decode(&rust.arrays[field]),
            "MuJoCo qpos0 reference field {field}"
        );
    }
}

#[test]
fn ipc_trace_state_is_empty_when_ipc_is_disabled() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><worldbody>
        <flexcomp name="sheet" type="grid" dim="2" count="2 2 1"
                  spacing=".1 .1 .1" radius=".001" mass=".01"/>
        </worldbody></mujoco>"#;
    let library = native::Library::open_installed().unwrap();
    let native = library
        .load_bundle("sheet.xml", xml.as_bytes(), &Assets::new())
        .unwrap();
    let rust = Model::from_xml(xml, &Assets::new()).unwrap();
    assert!(native.make_data().unwrap().ipc_trace_state().0.is_empty());
    assert!(rust.make_data().unwrap().ipc_trace_state().0.is_empty());
}

#[test]
#[ignore = "requires the pinned upstream model checkout and MuJoCo 4.0.1 library"]
fn upstream_plugin_models_reset_and_resume_cross_engine_checkpoints() {
    use crate::backends::native::Model as Native;

    let upstream = pinned_models();
    let mut plugin_files = files(&upstream.join("plugin"));
    plugin_files.sort();
    let assets = files(&upstream)
        .into_iter()
        .map(|path| (relative(&upstream, &path), fs::read(path).unwrap()))
        .collect::<Assets>();
    let mut seen = std::collections::BTreeSet::new();
    let mask = StateMask::INTEGRATION;
    for path in plugin_files.iter().filter(|path| path.extension().is_some_and(|ext| ext == "xml")) {
        let entry = relative(&upstream, path);
        let source = fs::read(path).unwrap();
        let native = Native::from_bytes(&entry, &source, &assets).unwrap();
        let rust = Model::from_bytes(&entry, &source, &assets).unwrap();
        let rust_import = Model::from_bytes(
            "native.mjb",
            &native.to_hermetic_mjb().unwrap(),
            &assets,
        )
        .unwrap();
        let native_import =
            Native::from_bytes("rust.mjb", &rust.to_hermetic_mjb().unwrap(), &assets).unwrap();
        for (rust, native) in [(&rust_import, &native), (&rust, &native_import)] {
            assert_eq!(rust.plugin_count(), native.plugin_count(), "{entry}");
            for id in 0..rust.plugin_count() {
                let kind = native.plugin_kind(id).unwrap();
                assert_eq!(rust.plugin_kind(id), Some(kind), "{entry}");
                seen.insert(kind.to_owned());
            }
            let mut rust_data = rust.make_data().unwrap();
            let mut native_data = native.make_data().unwrap();
            let mut rust_resumed = rust.make_data().unwrap();
            let mut native_resumed = native.make_data().unwrap();
            macro_rules! sample {
                ($data:ident) => {{
                    let initial = $data.state(mask);
                    for (id, control) in $data.ctrl_mut().iter_mut().enumerate() {
                        *control += if id % 2 == 0 { 0.02 } else { -0.02 };
                    }
                    $data.step().unwrap();
                    let checkpoint = $data.state(mask);
                    assert!(checkpoint.iter().all(|value| value.is_finite()), "{entry}");
                    $data.reset();
                    assert_eq!($data.state(mask), initial, "{entry}");
                    checkpoint
                }};
            }
            assert_eq!(rust_data.state(State::Plugin), native_data.state(State::Plugin), "{entry}");
            let rust_checkpoint = sample!(rust_data);
            let native_checkpoint = sample!(native_data);
            macro_rules! resume {
                ($data:ident, $checkpoint:expr, $timestep:expr) => {{
                    $data.set_state(mask, &$checkpoint).unwrap();
                    assert_eq!($data.state(mask), $checkpoint, "{entry}");
                    let time = $data.time();
                    $data.step().unwrap();
                    assert!(($data.time() - time - $timestep).abs() < 1e-12, "{entry}");
                    assert!($data.actuator_force().iter().chain($data.sensordata()).all(|value| value.is_finite()), "{entry}");
                }};
            }
            resume!(rust_resumed, native_checkpoint, rust.timestep());
            resume!(native_resumed, rust_checkpoint, native.timestep());
        }
        println!("{entry}: reset and both checkpoint transfer directions passed");
    }
    for (kind, _) in crate::builtin_plugins::FIELDS {
        assert!(seen.contains(kind), "missing fixture for {kind}");
    }
    for kind in ["mujoco.pid", "mujoco.sensor.touch_grid"] {
        assert!(seen.contains(kind), "missing fixture for {kind}");
    }
}

#[test]
fn repository_controllers_match_and_transfer_both_ways() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let library = native::Library::open_installed().unwrap();
    if library
        .plugin_slot(crate::builtin_plugins::NAMES[0])
        .is_err()
        && env::var_os("MUJOCO_PARITY_STRICT").is_none()
    {
        return;
    }
    use crate::backends::native::Model as NativeModel;
    let xml = include_str!("../../../examples/controllers.xml");
    let assets = Assets::new();
    let native = NativeModel::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let from_native =
        Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let from_rust =
        NativeModel::from_bytes("rust.mjb", &rust.to_hermetic_mjb().unwrap(), &assets).unwrap();
    trajectory(&native, rust.make_data().unwrap()).unwrap();
    trajectory(&native, from_native.make_data().unwrap()).unwrap();
    trajectory(&native, from_rust.make_data().unwrap()).unwrap();

    let mut rust_forces = rust.make_data().unwrap();
    let mut native_forces = native.make_data().unwrap();
    let controls = (0..native_forces.state(State::Control).len())
        .map(|index| if index % 2 == 0 { 0.04 } else { -0.04 })
        .collect::<Vec<_>>();
    rust_forces.control(&controls).unwrap();
    native_forces.control(&controls).unwrap();
    rust_forces.forward().unwrap();
    native_forces.forward().unwrap();
    let native_actuator_forces = native_forces.readouts()[2].1;
    let rust_actuator_forces = rust_forces.readouts()[2].1;
    assert_eq!(native_actuator_forces.len(), rust_actuator_forces.len());
    for (index, (native, rust)) in native_actuator_forces
        .iter()
        .zip(rust_actuator_forces)
        .enumerate()
    {
        assert!(
            (native - rust).abs() <= 1e-14,
            "builtin controller actuator force {index}: native {native:.17e}, Rust {rust:.17e}"
        );
    }
    let nv = native_forces.state(State::Velocity).len();
    let native_smooth_forces = native_forces.smooth_force_components_trace();
    let rust_smooth_forces = rust_forces.smooth_force_components_trace();
    for (index, (native, rust)) in native_smooth_forces[3 * nv..4 * nv]
        .iter()
        .zip(&rust_smooth_forces[3 * nv..4 * nv])
        .enumerate()
    {
        assert!(
            (native - rust).abs() <= 1e-14,
            "builtin controller generalized force {index}: native {native:.17e}, Rust {rust:.17e}"
        );
    }

    let mut rust = rust.make_data().unwrap();
    let mut native = native.make_data().unwrap();
    let positions = [0.12, -0.04, 0.2, 0., 0., 0.01];
    rust.set_state(State::Position, &positions).unwrap();
    native.set_state(State::Position, &positions).unwrap();
    rust.set_controller_reference(0).unwrap();
    native.set_controller_reference(0).unwrap();
    assert_eq!(rust.state(State::Plugin), native.state(State::Plugin));
    rust.reset();
    native.reset();
    assert_eq!(rust.state(State::Plugin), native.state(State::Plugin));
}

#[test]
fn seeded_contact_and_history_trajectory_match() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;
    let xml = r#"<mujoco>
      <option timestep=".002" integrator="Euler"/>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .15"><joint name="slide" type="slide" axis="0 0 1"/>
          <geom size=".05" mass="1"/>
        </body>
      </worldbody>
      <actuator><motor joint="slide" nsample="4" delay=".004"/></actuator>
      <sensor><jointpos joint="slide" nsample="3" delay=".004"/></sensor>
    </mujoco>"#;
    let assets = Assets::new();
    let native = NativeModel::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let mut native = native.make_data().unwrap();
    let mut rust = rust.make_data().unwrap();
    let mut seed = 0x6730_a911_u32;
    let mut observed_contact = false;
    for step in 0..300 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let command = f64::from(seed >> 8) * (0.4 / 16_777_216.) - 0.2;
        native.ctrl_mut()[0] = command;
        rust.ctrl_mut()[0] = command;
        native.step().unwrap();
        rust.step().unwrap();
        compare(
            "integration state",
            &native.state(StateMask::INTEGRATION),
            &rust.state(StateMask::INTEGRATION),
        )
        .unwrap_or_else(|error| panic!("step {step}: {error}"));
        let (native_position, native_velocity) = native.constraint_position_velocity_trace();
        let (rust_position, rust_velocity) = rust.constraint_position_velocity_trace();
        compare("constraint position", &native_position, &rust_position)
            .unwrap_or_else(|error| panic!("step {step}: {error}"));
        compare("constraint velocity", &native_velocity, &rust_velocity)
            .unwrap_or_else(|error| panic!("step {step}: {error}"));
        compare("sensor", native.sensordata(), rust.sensordata()).unwrap();
        let (a, b) = (native.contacts(), rust.contacts());
        assert_eq!(a.len(), b.len(), "step {step}");
        observed_contact |= !a.is_empty();
        for (a, b) in a.iter().zip(&b) {
            assert_eq!((a.geoms, a.exclude), (b.geoms, b.exclude), "step {step}");
            compare("contact distance", &[a.dist], &[b.dist]).unwrap();
        }
    }
    assert!(observed_contact);
}

#[test]
fn replicated_body_poses_and_primitive_inertias_match_native_mjb() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let xml = br#"<mujoco>
      <compiler eulerseq="xYz"/>
      <worldbody>
        <body pos="45 0 16"><freejoint/><geom size="5.5"/></body>
        <replicate count="21" offset=".013 -.032 .1" euler="0 0 12">
          <body pos="0 -15 2"><freejoint/><geom type="box" size="1 .5 2"/></body>
          <body pos="1.5 -15 4.4" euler="0 0 6">
            <freejoint/><geom type="box" size="1.5 .5 .4"/>
          </body>
        </replicate>
        <frame pos="1 2 3" euler="7 -11 34">
          <replicate count="3" offset=".2 -.1 .05" euler="19 -23 12">
            <body pos=".4 -.7 2" euler="1 2 -3">
              <freejoint/><geom type="box" size=".8 .13 .4"/>
            </body>
          </replicate>
        </frame>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let reference = library.load_bundle("replicate.xml", xml, &assets).unwrap();
    let candidate = Model::from_bytes("replicate.xml", xml, &assets).unwrap();
    let native_mjb = reference.to_hermetic_mjb().unwrap();
    let rust_mjb = candidate.to_hermetic_mjb().unwrap();
    let reference = File::read(&native_mjb).unwrap();
    let candidate = File::read(&rust_mjb).unwrap();
    for name in [
        "body_pos",
        "body_quat",
        "qpos0",
        "body_mass",
        "body_inertia",
    ] {
        assert_eq!(candidate.arrays[name].len(), reference.arrays[name].len());
        for (index, (actual, expected)) in candidate.arrays[name]
            .chunks_exact(8)
            .zip(reference.arrays[name].chunks_exact(8))
            .enumerate()
        {
            let decode = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().unwrap());
            assert_eq!(decode(actual), decode(expected), "{name}[{index}]");
        }
    }
}

#[test]
fn mesh_principal_inertia_matches_native_mjb_exactly() {
    let Ok(library) = native::Library::open_installed() else {
        return;
    };
    let xml = br#"<mujoco>
      <asset><mesh name="part" vertex="-.17 -.09 -.04  .23 -.06 -.02  .02 .21 .01  -.03 .04 .27  .08 .03 -.19"/></asset>
      <worldbody><body name="part"><freejoint/><geom mesh="part"/></body></worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let native = library
        .load_bundle("mesh-inertia.xml", xml, &assets)
        .unwrap();
    let rust = Model::from_bytes("mesh-inertia.xml", xml, &assets).unwrap();
    let native_mjb = native.to_hermetic_mjb().unwrap();
    let rust_mjb = rust.to_hermetic_mjb().unwrap();
    let native = File::read(&native_mjb).unwrap();
    let rust = File::read(&rust_mjb).unwrap();
    for field in ["body_mass", "body_ipos", "body_iquat", "body_inertia"] {
        assert_eq!(rust.arrays[field], native.arrays[field], "{field}");
    }
}

#[test]
fn box_on_plane_preserves_the_sign_of_corner_distance_at_reset() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;

    let xml = r#"<mujoco>
      <worldbody>
        <geom name="ground" type="plane" size="30 30 .1"/>
        <body pos="0 0 2">
          <freejoint/>
          <geom name="box" type="box" size="1 .5 2"/>
        </body>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let native = NativeModel::from_xml(xml, &assets).unwrap();
    let from_mjb =
        Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let from_xml = Model::from_xml(xml, &assets).unwrap();
    for (w, z, count) in [
        (1., 0., 4),
        (0.9781476007338057, 0.20791169081775931, 4),
        (0.9510565162951535, 0.3090169943749474, 0),
    ] {
        let qpos = [0., 0., 2., w, 0., 0., z];
        let mut reference = native.make_data().unwrap();
        reference.qpos_mut().copy_from_slice(&qpos);
        reference.forward().unwrap();
        let expected = reference.contacts();
        assert_eq!(expected.len(), count);
        reference.step().unwrap();
        let expected_rotation = &reference.qpos()[3..];
        for model in [&from_xml, &from_mjb] {
            let mut data = model.make_data().unwrap();
            data.qpos_mut().copy_from_slice(&qpos);
            data.forward().unwrap();
            let actual = data.contacts();
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!((a.geoms, a.exclude), (b.geoms, b.exclude));
                assert!((a.dist - b.dist).abs() < 1e-16);
            }
            data.step().unwrap();
            assert_eq!(
                [data.qpos()[3], data.qpos()[6]],
                [expected_rotation[0], expected_rotation[3]]
            );
            compare("rotation", &data.qpos()[4..6], &expected_rotation[1..3]).unwrap();
            compare("acceleration", data.qacc(), reference.qacc()).unwrap();
        }
    }
}

#[test]
fn automatic_contacts_require_a_dynamic_body() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;
    for explicit in [
        "",
        r#"<contact><pair geom1="floor" geom2="mocap"/></contact>"#,
    ] {
        let xml = format!(
            r#"<mujoco>
            <worldbody>
              <geom name="floor" type="plane" size="1 1 .1"/>
              <body mocap="true" pos="0 0 .04">
                <geom name="mocap" type="sphere" size=".1"/>
              </body>
              <body pos=".15 0 .06">
                <freejoint/><geom name="dynamic" type="sphere" size=".1"/>
              </body>
            </worldbody>
            {explicit}
            </mujoco>"#
        );
        let assets = Assets::new();
        let native = NativeModel::from_xml(&xml, &assets).unwrap();
        let mut reference = native.make_data().unwrap();
        reference.forward().unwrap();
        let expected = reference.contacts();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let mut data = rust.make_data().unwrap();
        data.forward().unwrap();
        let actual = data.contacts();
        assert_eq!(expected.len(), if explicit.is_empty() { 2 } else { 3 });
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!((a.geoms, a.exclude), (b.geoms, b.exclude));
            compare("contact distance", &[a.dist], &[b.dist]).unwrap();
        }
    }
}

#[test]
fn rigid_contact_order_follows_body_pairs_and_midphase() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;

    for (midphase, first_pair_is_explicit) in
        [("enable", false), ("disable", false), ("enable", true)]
    {
        let pair = if first_pair_is_explicit {
            r#"<pair geom1="base_box" geom2="moving_sphere" gap=".02"/>"#
        } else {
            ""
        };
        let xml = format!(
            r#"<mujoco>
              <option><flag midphase="{midphase}"/></option>
              <worldbody>
                <geom name="base_box" type="box" size=".1 .1 .05" pos=".2 0 0" gap=".02"/>
                <geom name="base_sphere" type="sphere" size=".07" pos="-.2 0 0"/>
                <geom name="base_other" type="sphere" size=".06" pos="0 .8 0"/>
                <body>
                  <freejoint/>
                  <geom name="moving_box" type="box" size=".09 .09 .05" pos="-.2 0 .1"/>
                  <geom name="moving_sphere" type="sphere" size=".07" pos=".2 0 .125"/>
                </body>
                <body pos="0 .8 .1">
                  <freejoint/>
                  <geom name="moving_other" type="sphere" size=".06"/>
                </body>
              </worldbody>
              <contact>{pair}<pair geom1="base_other" geom2="moving_other"/></contact>
            </mujoco>"#
        );
        let assets = Assets::new();
        let native = NativeModel::from_xml(&xml, &assets).unwrap();
        let from_mjb =
            Model::from_bytes("native.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let from_xml = Model::from_xml(&xml, &assets).unwrap();
        let mut reference = native.make_data().unwrap();
        reference.forward().unwrap();
        let expected = reference.contacts();
        let names = |ids: [usize; 2]| ids.map(|i| native.geoms()[i].name.as_str());
        let gap = (["moving_sphere", "base_box"], true);
        let active = (["base_sphere", "moving_box"], false);
        let mut order = vec![active, gap];
        if midphase == "disable" || first_pair_is_explicit {
            order.swap(0, 1);
        }
        order.push((["base_other", "moving_other"], false));
        assert_eq!(
            expected
                .iter()
                .map(|contact| (names(contact.geoms), contact.exclude))
                .collect::<Vec<_>>(),
            order
        );
        for model in [from_xml, from_mjb] {
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            let actual = data.contacts();
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.geoms, expected.geoms);
                assert_eq!(actual.exclude, expected.exclude);
                compare("contact distance", &[actual.dist], &[expected.dist]).unwrap();
            }
            compare("acceleration", data.qacc(), reference.qacc()).unwrap();
        }
    }
}

#[test]
fn rotated_sphere_sites_exclude_their_surface() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let xml = br#"<mujoco><worldbody>
        <site type="sphere" size="5" euler="17 31 43"/>
        <site type="sphere" size="5" euler="45 45 45"/>
        <site type="sphere" size="5" euler="60 30 15"/>
    </worldbody></mujoco>"#;
    let native = crate::backends::native::Model::from_bytes("sites.xml", xml, &assets).unwrap();
    let rust = Model::from_bytes("sites.xml", xml, &assets).unwrap();
    let imported =
        Model::from_bytes("sites.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let expected = native.make_data().unwrap();
    for model in [&rust, &imported] {
        let data = model.make_data().unwrap();
        for site in 0..3 {
            for point in [
                [3., 4., 0.],
                [0., -3., 4.],
                [4., 0., 3.],
                [0., 0., 5.],
                [3., 3., 0.],
            ] {
                assert_eq!(
                    data.inside_site(site, point).unwrap(),
                    expected.inside_site(site, point).unwrap(),
                    "site {site}, point {point:?}"
                );
            }
        }
    }
}

#[test]
fn ray_filters_and_nonunit_distances_match() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::{RayOptions, backends::native::Model as NativeModel};
    let xml = r#"<mujoco>
      <worldbody>
        <geom name="ground" type="plane" size="1 1 .1"/>
        <geom type="sphere" size=".1" pos="0 0 1.6" rgba="1 1 1 0"/>
        <geom name="fixed" type="box" size=".15 .15 .15" group="1" pos="0 0 1.2"/>
        <body name="moving" pos="0 0 .8"><freejoint/>
          <geom name="moving" type="sphere" size=".1" group="2"/>
        </body>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let native = NativeModel::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let moving_body = rust.body_id("moving").unwrap();
    let names = ["fixed", "moving", "ground"];
    let mut cases = [
        RayOptions::default(),
        RayOptions {
            include_static: false,
            ..RayOptions::default()
        },
        RayOptions {
            geom_group: Some([true, false, true, true, true, true]),
            exclude_body: Some(moving_body),
            ..RayOptions::default()
        },
    ]
    .into_iter()
    .zip(names)
    .map(|(options, name)| (options, rust.geom_id(name)))
    .collect::<Vec<_>>();
    cases.push((
        RayOptions {
            include_static: false,
            exclude_body: Some(moving_body),
            ..RayOptions::default()
        },
        None,
    ));
    let native = native.make_data().unwrap();
    let rust = rust.make_data().unwrap();
    for (options, expected) in cases {
        let query = ([0., 0., 2.], [0., 0., -2.]);
        let a = native.ray(query.0, query.1, options).unwrap();
        let b = rust.ray(query.0, query.1, options).unwrap();
        assert_eq!(a.map(|hit| hit.geom), expected);
        assert_eq!(b.map(|hit| hit.geom), expected);
        if let (Some(a), Some(b)) = (a, b) {
            compare("ray distance", &[a.distance], &[b.distance]).unwrap();
            compare("ray normal", &a.normal, &b.normal).unwrap();
        }
    }
    assert!(rust.ray([0.; 3], [0.; 3], RayOptions::default()).is_err());
    assert!(native.ray([0.; 3], [0.; 3], RayOptions::default()).is_err());
}

#[test]
fn nested_rotated_hinge_kinematics_match_upstream() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;

    let xml = r#"<mujoco>
      <option timestep=".002" gravity="0 0 -9.81" integrator="RK4"/>
      <worldbody>
        <body name="upper" pos=".1 -.2 .7" euler=".21 -.13 .37">
          <joint name="shoulder" type="hinge" axis=".3 .7 .2"
                 pos=".025 -.04 .03" damping=".03"/>
          <geom type="capsule" fromto="0 0 0 .02 .03 .35" size=".045" density="700"/>
          <body name="lower" pos=".02 .03 .35" euler="-.17 .26 .11">
            <joint name="elbow" type="hinge" axis=".4 -.2 .8"
                   pos="-.01 .02 .04" damping=".02"/>
            <geom type="capsule" fromto="0 0 0 .03 -.02 .28" size=".035" density="500"/>
          </body>
        </body>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    let native = NativeModel::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    trajectory(&native, rust.make_data().unwrap()).unwrap();
}

#[test]
fn point_jacobian_matches_for_all_joint_types() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;
    let xml = r#"<mujoco><worldbody>
        <body name="free" pos=".2 -.1 .3"><freejoint/><geom size=".12"/>
          <body name="ball" pos=".1 .2 .3"><joint type="ball"/><geom size=".1"/>
            <body name="chain" pos="0 .1 .3"><joint type="slide" axis="0 1 0"/>
              <joint type="hinge" axis="1 0 0"/><geom size=".07"/>
            </body>
          </body>
        </body>
        <body pos="0 0 1"><joint/><geom size=".12"/></body>
      </worldbody></mujoco>"#;
    let assets = Assets::new();
    let native_model = NativeModel::from_xml(xml, &assets).unwrap();
    let rust_model = Model::from_xml(xml, &assets).unwrap();
    let mut native = native_model.make_data().unwrap();
    let mut rust = rust_model.make_data().unwrap();
    let coordinates = [
        0.2, -0.1, 0.3, 0.8, 0.2, 0.1, 0.3, 0.7, 0.1, 0.4, 0.2, 0.3, 0.4, 0.2,
    ];
    native.qpos_mut().copy_from_slice(&coordinates);
    rust.qpos_mut().copy_from_slice(&coordinates);
    native.normalize_quaternions();
    rust.normalize_quaternions();
    native.forward().unwrap();
    rust.forward().unwrap();
    let length = rust.qvel().len() * 3;
    let (mut a, mut b, mut c, mut d) = (
        vec![0.; length],
        vec![0.; length],
        vec![0.; length],
        vec![0.; length],
    );
    for name in ["world", "free", "ball", "chain"] {
        let body = rust_model.body_id(name).unwrap();
        let point = [0.4, 0.5, 0.8];
        native.jac(point, body, &mut a, &mut b).unwrap();
        rust.jac(point, body, &mut c, &mut d).unwrap();
        compare("translation Jacobian", &a, &c).unwrap();
        compare("rotation Jacobian", &b, &d).unwrap();
    }
}

#[test]
fn staged_force_updates_match_native_with_reused_contacts() {
    compare_staged_force_updates("Euler", "Newton", "pyramidal", 1);
}

#[test]
fn discrete_staged_force_updates_match_native_with_reused_contacts() {
    compare_staged_force_updates("discrete", "Newton", "pyramidal", 1);
    for solver in ["Newton", "CG", "PGS"] {
        for cone in ["pyramidal", "elliptic"] {
            compare_staged_force_updates("discrete", solver, cone, 3);
        }
    }
}

fn compare_staged_force_updates(integrator: &str, solver: &str, cone: &str, condim: usize) {
    use crate::backends::native::Model as Native;
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let tangential_joints = if condim == 1 {
        ""
    } else {
        r#"<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>"#
    };
    let xml = format!(
        r#"<mujoco>
            <option integrator="{integrator}" solver="{solver}" cone="{cone}" impratio="2" timestep=".004"/>
            <worldbody>
                <geom name="floor" type="plane" size="1 1 .1"/>
                <body pos="0 0 .09">
                    <joint name="z" type="slide" axis="0 0 1" stiffness="1.3" damping=".7"/>
                    {tangential_joints}
                    <geom name="ball" size=".1" mass="2"/>
                </body>
            </worldbody>
            <contact><pair geom1="floor" geom2="ball" condim="{condim}" friction=".5 .3"/></contact>
            <actuator><motor joint="z"/></actuator>
        </mujoco>"#
    );
    let native = Native::from_xml(&xml, &assets).unwrap();
    let rust = Model::from_xml(&xml, &assets).unwrap();
    let mut native = native.make_data().unwrap();
    let mut rust = rust.make_data().unwrap();
    macro_rules! prepare {
        ($data:ident) => {{
            let velocity = $data.qvel_mut();
            velocity.copy_from_slice(&[-0.12, 0.1, -0.2][..velocity.len()]);
            $data.fwd_position().unwrap();
            $data.fwd_velocity().unwrap();
            assert_eq!($data.ncon(), 1);
        }};
    }
    prepare!(native);
    prepare!(rust);
    if integrator == "discrete" {
        // The position stage reserves these entries in the native arena.
        // Initialize the reference fixture explicitly before probing a solve
        // that precedes regularization, so allocator residue cannot affect it.
        let raw = native.ffi();
        for rows in [
            raw.efc_R,
            raw.efc_D,
            raw.efc_aref,
            raw.iefc_R,
            raw.iefc_D,
            raw.iefc_aref,
        ] {
            if !rows.is_null() {
                // These arrays contain one entry per assembled constraint.
                unsafe { rows.write_bytes(0, native.nefc()) };
            }
        }
    }
    for (command, applied) in [(0.4, 0.7), (-0.2, -1.1), (0.1, 0.3)] {
        macro_rules! update {
            ($data:ident) => {{
                $data.ctrl_mut()[0] = command;
                $data.qfrc_applied_mut()[0] = applied;
                $data.qacc_mut()[0] = 2.5;
                $data.fwd_actuation().unwrap();
                $data.fwd_acceleration().unwrap();
                assert_eq!($data.qacc()[0], 2.5);
                // PGS consumes the numerical projection built by composite forward.
                if solver != "PGS" {
                    $data.fwd_constraint().unwrap();
                }
                assert_eq!($data.time(), 0.);
            }};
        }
        update!(native);
        update!(rust);
        compare("staged smooth force", native.qfrc_smooth(), rust.qfrc_smooth()).unwrap();
        compare("staged smooth acceleration", native.qacc_smooth(), rust.qacc_smooth()).unwrap();
        if solver != "PGS" {
            compare("staged constrained acceleration", native.qacc(), rust.qacc()).unwrap();
            compare("staged constraint force", native.efc_force(), rust.efc_force()).unwrap();
        }
    }
    native.forward_skip(crate::ForwardSkip::Velocity, true).unwrap();
    rust.forward_skip(crate::ForwardSkip::Velocity, true).unwrap();
    assert!(native.efc_force()[0] > 0.);
    let native_rows = native.constraint_rows();
    let rust_rows = rust.constraint_rows();
    assert_eq!(rust_rows.len(), native_rows.len());
    for (native_row, rust_row) in native_rows.iter().zip(rust_rows) {
        compare(
            "prepared constraint regularization and reference",
            &[native_row.regularizer, native_row.reference_acceleration],
            &[rust_row.regularizer, rust_row.reference_acceleration],
        )
        .unwrap();
    }
    compare("prepared constraint force", native.efc_force(), rust.efc_force()).unwrap();
    native.qfrc_applied_mut()[0] -= 0.75;
    rust.qfrc_applied_mut()[0] -= 0.75;
    native.fwd_acceleration().unwrap();
    rust.fwd_acceleration().unwrap();
    native.fwd_constraint().unwrap();
    rust.fwd_constraint().unwrap();
    compare("reused prepared acceleration", native.qacc(), rust.qacc()).unwrap();
    compare("reused prepared constraint force", native.efc_force(), rust.efc_force()).unwrap();
}

#[test]
fn inverse_generalized_forces_match_with_contact_and_damping() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;
    let template = r#"<mujoco>
      <option integrator="INTEGRATOR" timestep=".004"><flag invdiscrete="INVERSE"/></option>
      <worldbody>
        <geom type="plane" size="1 1 .1" condim="1"/>
        <body pos="0 0 .11"><joint type="slide" axis="0 0 1" stiffness="1.3" damping=".7"/>
          <geom size=".1" mass="2" condim="1"/>
        </body>
      </worldbody>
    </mujoco>"#;
    let assets = Assets::new();
    for (integrator, discrete) in [
        ("Euler", "disable"),
        ("Euler", "enable"),
        ("implicit", "enable"),
        ("implicitfast", "enable"),
        ("discrete", "disable"),
        ("RK4", "disable"),
    ] {
        let xml = template
            .replace("INTEGRATOR", integrator)
            .replace("INVERSE", discrete);
        let native = NativeModel::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let mut native = native.make_data().unwrap();
        let mut rust = rust.make_data().unwrap();
        for position in [-0.025, 0.05] {
            native.qpos_mut()[0] = position;
            rust.qpos_mut()[0] = position;
            native.qvel_mut()[0] = 0.12;
            rust.qvel_mut()[0] = 0.12;
            let a = native.inverse_dynamics(&[0.35]).unwrap();
            let b = rust.inverse_dynamics(&[0.35]).unwrap();
            compare("inverse generalized force", &a, &b).unwrap_or_else(|error| {
                panic!("{integrator}, {discrete}, position {position}: {error}")
            });
            assert_eq!(native.qacc(), &[0.]);
            assert_eq!(rust.qacc(), &[0.]);
            assert!(native.inverse_dynamics(&[]).is_err());
            assert!(rust.inverse_dynamics(&[f64::NAN]).is_err());
        }
    }
}

#[test]
fn anisotropic_mesh_scale_preserves_authored_polygon_groups() {
    if env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    use crate::backends::native::Model as NativeModel;
    // Both pitched parts of the roof share an angular bin in the input
    // mesh. Scaling z would put their normals in different bins.
    let template = r#"<mujoco>
      <asset><mesh name="roof" scale="1 1 SCALE" vertex="
        -1 -1 0   1 -1 0   1 1 0  -1 1 0
        -1 -1 1  -1  1 1   0 -1 1.0035   0 1 1.0035
         1 -1 1.0047   1 1 1.0047"/></asset>
      <worldbody><geom type="mesh" mesh="roof"/></worldbody>
    </mujoco>"#;
    let polygon_sets = |image: &File<'_>| {
        let count = image.int("mesh_polynum", 0).unwrap() as usize;
        let mut sets: Vec<_> = (0..count)
            .map(|id| {
                let start = image.int("mesh_polyvertadr", id).unwrap() as usize;
                let len = image.int("mesh_polyvertnum", id).unwrap() as usize;
                let mut vertices: Vec<_> = (start..start + len)
                    .map(|index| image.int("mesh_polyvert", index).unwrap())
                    .collect();
                vertices.sort_unstable();
                vertices
            })
            .collect();
        sets.sort_unstable();
        sets
    };
    let assets = Assets::new();
    for scale in ["1", "5", "-5"] {
        let xml = template.replace("SCALE", scale);
        let native = NativeModel::from_xml(&xml, &assets).unwrap();
        let rust = Model::from_xml(&xml, &assets).unwrap();
        let native_bytes = native.to_hermetic_mjb().unwrap();
        let rust_bytes = rust.to_hermetic_mjb().unwrap();
        let native = File::read(&native_bytes).unwrap();
        let rust = File::read(&rust_bytes).unwrap();
        // Independent hull triangulations can choose opposite diagonals
        // within a planar face. Compare every oriented support plane and
        // its directed perimeter after canceling internal diagonals.
        let boundaries = |image: &File<'_>| {
            use std::collections::{BTreeMap, BTreeSet};
            let values = xml
                .split_once("vertex=\"")
                .unwrap()
                .1
                .split('"')
                .next()
                .unwrap()
                .split_whitespace()
                .map(|n| n.parse::<f64>().unwrap())
                .collect::<Vec<_>>();
            let points = values
                .chunks_exact(3)
                .map(nalgebra::Vector3::from_column_slice)
                .collect::<Vec<_>>();
            let mut planes = BTreeMap::<Vec<usize>, BTreeSet<(i32, i32)>>::new();
            let faces = mesh_graph_faces(image, 0).unwrap();
            assert_eq!(faces.len(), 2 * points.len() - 4);
            for face in faces {
                let [a, b, c] = face.map(|id| points[id as usize]);
                let normal = (b - a).cross(&(c - a)).try_normalize(1e-12).unwrap()
                    * if scale.starts_with('-') { -1. } else { 1. };
                let mut plane = Vec::new();
                for (id, p) in points.iter().enumerate() {
                    let distance = normal.dot(&(p - a));
                    assert!(distance < 1e-10, "non-supporting face {face:?}");
                    if distance.abs() < 1e-10 {
                        plane.push(id)
                    }
                }
                let boundary = planes.entry(plane).or_default();
                for i in 0..3 {
                    let (a, b) = (face[i], face[(i + 1) % 3]);
                    if !boundary.remove(&(b, a)) {
                        assert!(boundary.insert((a, b)))
                    }
                }
            }
            planes
        };
        assert_eq!(boundaries(&native), boundaries(&rust), "scale {scale}");
        #[cfg(feature = "native-qhull")]
        assert_eq!(
            mesh_graph_faces(&native, 0).unwrap(),
            mesh_graph_faces(&rust, 0).unwrap(),
            "scale {scale}: Qhull graph triangulation"
        );
        assert_eq!(polygon_sets(&native), polygon_sets(&rust), "scale {scale}");
    }
}

#[test]
#[ignore = "requires MJBs emitted by the repository's live world compiler"]
fn repository_mjbs_load_and_step() {
    let root = PathBuf::from(
        env::var_os("MUJOCO_PARITY_WORLD_BUNDLES").expect("set MUJOCO_PARITY_WORLD_BUNDLES"),
    );
    let mut entries = files(&root);
    entries.retain(|path| path.extension().is_some_and(|extension| extension == "mjb"));
    entries.sort();
    assert!(
        !entries.is_empty(),
        "no repository MJBs in {}",
        root.display()
    );
    let mut failures = Vec::new();
    for path in entries {
        let label = relative(&root, &path);
        let check = || -> Result<(), String> {
            let model = Model::from_bytes(
                "model.mjb",
                &fs::read(&path).map_err(|error| error.to_string())?,
                &Assets::new(),
            )?;
            let mut data = model.make_data()?;
            for _ in 0..2 {
                data.step()?;
            }
            if (data.time() - 2. * model.timestep()).abs() > 1e-12
                || data
                    .state(crate::StateMask::PHYSICS)
                    .iter()
                    .any(|value| !value.is_finite())
                || data.qacc().iter().any(|value| !value.is_finite())
            {
                return Err("simulation did not advance by two finite steps".into());
            }
            Ok(())
        };
        match check() {
            Ok(()) => println!("{label}: pass"),
            Err(error) => failures.push(format!("{label}: {error}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "child of parity_audit::audit_corpus"]
fn audit_case() {
    let Ok(case) = env::var("MUJOCO_PARITY_CASE") else {
        return;
    };
    let (group, entry) = case.split_once('/').unwrap();
    let root = PathBuf::from(env::var_os("MUJOCO_PARITY_CASE_ROOT").unwrap());
    phase("reading source and assets");
    let bytes = fs::read(root.join(entry)).unwrap();
    let asset_root = if group == "release" {
        root.join(entry.split_once('/').unwrap().0)
    } else {
        root.clone()
    };
    let assets = files(&asset_root)
        .into_iter()
        .map(|path| (relative(&root, &path), fs::read(path).unwrap()))
        .collect::<Assets>();
    use crate::backends::native::Model as NativeModel;
    phase(STAGES[0]);
    let native = NativeModel::from_bytes(entry, &bytes, &assets);
    if let Ok(plugin) = env::var("MUJOCO_PARITY_EXPECT_PLUGIN_REJECTION") {
        phase(STAGES[1]);
        let rust = Model::from_bytes(entry, &bytes, &assets);
        let expected = format!("Unsupported MuJoCo plugin {plugin:?}");
        for (stage, error) in [native.err(), rust.err()].into_iter().enumerate() {
            if error.as_deref() == Some(&expected) {
                event(stage, &format!("expected plugin rejection: {plugin}"));
            } else {
                event(stage, &format!("fail: expected {expected}, got {error:?}"));
            }
        }
        return;
    }
    let native = record(0, native);
    phase("native MJB export");
    let native_mjb = native.as_ref().map(|model| model.to_hermetic_mjb());
    phase(STAGES[1]);
    let rust = record(1, Model::from_bytes(entry, &bytes, &assets));
    if env::var_os("MUJOCO_PARITY_TRACE_QH_COMPONENTS").is_some()
        && let (Some(native_model), Some(rust_model)) = (&native, &rust)
    {
        let raw = native_model.ffi();
        let mut native_rod_weights = Vec::new();
        unsafe {
            for flex in 0..raw.nflex.max(0) as usize {
                let address = *raw.flex_bendingadr.add(flex);
                if address < 0 {
                    continue;
                }
                let address = address as usize;
                let count = *raw.flex_bending.add(address) as usize;
                for hinge in 0..count {
                    let weights = raw.flex_bending.add(address + 1 + 10 * hinge);
                    native_rod_weights.extend([
                        *weights.add(4),
                        *weights.add(5),
                        *weights.add(6),
                        *weights.add(8),
                        *weights.add(9),
                    ]);
                }
            }
        }
        let rust_rod_weights = rust_model.rod_weights_trace();
        println!(
            "PARITY_ROD_MODEL_WEIGHTS\t{}",
            largest_difference(
                "rod bending parameters",
                &native_rod_weights,
                &rust_rod_weights
            )
        );
        println!(
            "PARITY_ROD_QPOS0\t{}",
            largest_difference(
                "qpos0",
                &native_model.qpos0_trace(),
                &rust_model.qpos0_trace()
            )
        );
    }
    if env::var_os("MUJOCO_PARITY_TRACE_GEOMS").is_some()
        && case == "upstream/flex/bag.xml"
        && let (Some(native_model), Some(rust_model)) = (&native, &rust)
    {
        for geom in 3..9 {
            println!(
                "PARITY_GEOM_COLLISION\t{geom}\tnative_body={}\tnative_size={:?}\tnative_radius={:.17e}\tnative_margin={:.17e}\tRust_body={}\tRust_size={:?}\tRust_radius={:.17e}\tRust_margin={:.17e}",
                crate::view::ModelView::geom_body(native_model, geom),
                native_model.geoms()[geom].size,
                native_model.geom_bounding_radius_trace(geom),
                crate::view::ModelView::geom_margin(native_model, geom),
                crate::view::ModelView::geom_body(rust_model, geom),
                rust_model.geoms()[geom].size,
                rust_model.geom_bounding_radius_trace(geom),
                crate::view::ModelView::geom_margin(rust_model, geom)
            );
        }
        let raw = native_model.ffi();
        for body in [673usize, 674] {
            // These pointers and dimensions belong to the live, checked native model.
            let parent = unsafe { *raw.body_parentid.add(body) };
            let weld = unsafe { *raw.body_weldid.add(body) };
            let dof_count = unsafe { *raw.body_dofnum.add(body) };
            println!(
                "PARITY_NATIVE_BODY_FILTER\tbody={body}\tparent={parent}\tweld={weld}\tdofs={dof_count}\tgeomadr={}\tgeomnum={}\tcontype={}\tconaffinity={}\tnconmax={}",
                unsafe { *raw.body_geomadr.add(body) },
                unsafe { *raw.body_geomnum.add(body) },
                unsafe { *raw.body_contype.add(body) },
                unsafe { *raw.body_conaffinity.add(body) },
                raw.nconmax,
            );
        }
        let signature = (673u32 << 16) + 674;
        let native_excluded = unsafe {
            std::slice::from_raw_parts(raw.exclude_signature, raw.nexclude.max(0) as usize)
                .binary_search(&(signature as i32))
                .is_ok()
        };
        println!(
            "PARITY_EXCLUDE_PAIR\tbodies=[673, 674]\tnative={native_excluded}\tnative_count={}",
            raw.nexclude
        );
    }
    if env::var_os("MUJOCO_PARITY_TRACE_CG_BUDGETS").is_some()
        && case == "upstream/plastic/torsion.xml"
    {
        let source = std::str::from_utf8(&bytes).unwrap();
        let option_start = source.find("<option").expect("torsion model has an option");
        let option_end = option_start
            + source[option_start..]
                .find("/>")
                .expect("torsion option is self-closing");
        let mut budget_states = BTreeMap::new();
        for budget in [1, 2, 3, 4, 8, 16, 32, 51, 66] {
            let variant = format!(
                "{} iterations=\"{budget}\"{}",
                &source[..option_end],
                &source[option_end..]
            );
            let native = NativeModel::from_bytes(entry, variant.as_bytes(), &assets).unwrap();
            let rust_model = Model::from_bytes(entry, variant.as_bytes(), &assets).unwrap();
            let mut native_data = native.make_data().unwrap();
            let mut rust_data = rust_model.make_data().unwrap();
            native_data
                .forward()
                .expect("native CG budget forward pass must succeed");
            rust_data.forward().unwrap();
            let native_qacc = native_data.readouts()[0].1;
            let rust_qacc = rust_data.readouts()[0].1;
            let native_force = native_data.constraint_force_trace();
            let rust_force = rust_data.constraint_force_trace();
            println!(
                "PARITY_CG_BUDGET\titerations={budget}\t{}\t{}",
                largest_difference("qacc", native_qacc, rust_qacc),
                largest_difference("efc_force", native_force, rust_force)
            );
            if matches!(budget, 2 | 3 | 4)
                && let Some(row) = native_force
                    .iter()
                    .zip(rust_force)
                    .enumerate()
                    .max_by(|(_, (native, rust)), (_, (other_native, other_rust))| {
                        (*native - *rust)
                            .abs()
                            .total_cmp(&(*other_native - *other_rust).abs())
                    })
                    .map(|(row, _)| row)
            {
                let native_metadata = native_data.constraint_metadata_trace();
                let rust_metadata = rust_data.constraint_metadata_trace();
                let native_residual = native_data.constraint_residual_trace();
                let rust_residual = rust_data.constraint_residual_trace();
                let native_diagonal = native_data.constraint_diagonal_trace();
                let rust_diagonal = rust_data.constraint_diagonal_trace();
                println!(
                    "PARITY_CG_FORCE_ROW\titerations={budget}\trow={row}\tnative_kind={:?}\tRust_kind={:?}\tnative_force={:.17e}\tRust_force={:.17e}\tnative_residual={:.17e}\tRust_residual={:.17e}\tnative_solver_residual={:.17e}\tnative_D={:.17e}\tRust_D={:.17e}",
                    native_metadata.get(row),
                    rust_metadata.get(row),
                    native_force[row],
                    rust_force[row],
                    native_residual.get(row).copied().unwrap_or_default(),
                    rust_residual.get(row).copied().unwrap_or_default(),
                    -native_force[row] / native_diagonal.get(row).copied().unwrap_or(1.),
                    native_diagonal.get(row).copied().unwrap_or_default(),
                    rust_diagonal.get(row).copied().unwrap_or_default()
                );
            }
            if matches!(budget, 2 | 3 | 4) {
                budget_states.insert(budget, (native_qacc.to_vec(), rust_qacc.to_vec()));
            }
        }
        for (previous, current) in [(2, 3), (3, 4)] {
            let (Some((native_before, rust_before)), Some((native_after, rust_after))) =
                (budget_states.get(&previous), budget_states.get(&current))
            else {
                unreachable!("requested CG budget trace is incomplete");
            };
            let native_step = native_after
                .iter()
                .zip(native_before)
                .map(|(after, before)| after - before)
                .collect::<Vec<_>>();
            let rust_step = rust_after
                .iter()
                .zip(rust_before)
                .map(|(after, before)| after - before)
                .collect::<Vec<_>>();
            let native_norm_squared = native_step.iter().map(|value| value * value).sum::<f64>();
            let native_rust_dot = native_step
                .iter()
                .zip(&rust_step)
                .map(|(native, rust)| native * rust)
                .sum::<f64>();
            let projection = native_rust_dot / native_norm_squared;
            let direction_residual = native_step
                .iter()
                .zip(&rust_step)
                .map(|(native, rust)| (rust - projection * native).abs())
                .fold(0.0_f64, f64::max);
            println!(
                "PARITY_CG_BUDGET_STEP\titerations={previous}->{current}\tprojection={projection:.17e}\torthogonal_residual={direction_residual:.17e}"
            );
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_MESH_INERTIA_FACES").is_some() {
        if let (Some(native_model), Some(rust_model)) = (&native, &rust) {
            let raw = native_model.ffi();
            for mesh in 0..(raw.nmesh.max(0) as usize).min(rust_model.meshes().len()) {
                let (address, count) = unsafe {
                    (
                        (*raw.mesh_faceadr.add(mesh)).max(0) as usize,
                        (*raw.mesh_facenum.add(mesh)).max(0) as usize,
                    )
                };
                let native_faces = unsafe {
                    std::slice::from_raw_parts(raw.mesh_face.add(3 * address), 3 * count)
                        .iter()
                        .map(|&index| index.max(0) as u32)
                        .collect::<Vec<_>>()
                };
                let rust_faces = rust_model.meshes()[mesh]
                    .faces
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>();
                println!(
                    "PARITY_MESH_INERTIA_FACES\tmesh={mesh}\tnative_count={}\tRust_count={}\tnative={native_faces:?}\tRust={rust_faces:?}",
                    native_faces.len() / 3,
                    rust_faces.len() / 3
                );
            }
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_MESH_POLYGON_NORMALS").is_some() {
        if let (Some(native_model), Some(rust_model)) = (&native, &rust) {
            let raw = native_model.ffi();
            let geoms = env::var("MUJOCO_PARITY_TRACE_MESH_POLYGON_NORMALS")
                .ok()
                .and_then(|pair| {
                    let (a, b) = pair.split_once(',')?;
                    Some([a.parse::<usize>().ok()?, b.parse::<usize>().ok()?])
                })
                .unwrap_or([0, 1]);
            let mut meshes = BTreeSet::new();
            for geom in geoms {
                let mesh = unsafe { *raw.geom_dataid.add(geom) }.max(0) as usize;
                meshes.insert(mesh);
            }
            for mesh in meshes {
                let native_start = unsafe { (*raw.mesh_polyadr.add(mesh)).max(0) as usize };
                let native_count = unsafe { (*raw.mesh_polynum.add(mesh)).max(0) as usize };
                let rust_normals = rust_model.mesh_polygon_normals_trace(mesh);
                let native_normals = unsafe {
                    std::slice::from_raw_parts(
                        raw.mesh_polynormal.add(3 * native_start),
                        3 * native_count,
                    )
                };
                for polygon in 0..native_count.min(rust_normals.len()) {
                    let native = &native_normals[3 * polygon..3 * polygon + 3];
                    let rust = &rust_normals[polygon];
                    if native
                        .iter()
                        .zip(rust)
                        .any(|(native, rust)| native.to_bits() != rust.to_bits())
                    {
                        println!(
                            "PARITY_MESH_POLYGON_NORMAL\tmesh={mesh}\tpolygon={polygon}\tnative={native:?}\tRust={rust:?}"
                        );
                    }
                }
                let native_adjacency = native_model.mesh_vertex_polygons_trace(mesh);
                let rust_adjacency = rust_model.mesh_vertex_polygons_trace(mesh);
                for (vertex, (native, rust)) in
                    native_adjacency.iter().zip(&rust_adjacency).enumerate()
                {
                    if native != rust {
                        println!(
                            "PARITY_MESH_VERTEX_POLYGONS\tmesh={mesh}\tvertex={vertex}\tnative={native:?}\tRust={rust:?}"
                        );
                    }
                }
            }
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_FLEX_TOPOLOGY").is_some() {
        if let (Some(native_model), Some(rust_model)) = (&native, &rust) {
            let native_raw = native_model.ffi();
            for native_id in 0..native_raw.nflex as usize {
                let name_adr = unsafe { *native_raw.name_flexadr.add(native_id) } as usize;
                let name = unsafe {
                    CStr::from_ptr(native_raw.names.add(name_adr))
                        .to_string_lossy()
                        .into_owned()
                };
                let dimension = unsafe { *native_raw.flex_dim.add(native_id) } as usize;
                let native_start = unsafe { *native_raw.flex_vertadr.add(native_id) } as usize;
                let native_vertices = unsafe { *native_raw.flex_vertnum.add(native_id) } as usize;
                let element_count = unsafe { *native_raw.flex_elemnum.add(native_id) } as usize;
                let native_bvh = unsafe { *native_raw.flex_bvhadr.add(native_id) };
                let native_contype = unsafe { *native_raw.flex_contype.add(native_id) };
                let native_conaffinity = unsafe { *native_raw.flex_conaffinity.add(native_id) };
                let native_radius = unsafe { *native_raw.flex_radius.add(native_id) };
                let native_bvhnum = unsafe { *native_raw.flex_bvhnum.add(native_id) };
                let mut bvh_stack = vec![0i32];
                let mut bvh_order = Vec::new();
                while let Some(node) = bvh_stack.pop() {
                    let node = node as usize;
                    let children = unsafe {
                        [
                            *native_raw.bvh_child.add(2 * (native_bvh as usize + node)),
                            *native_raw
                                .bvh_child
                                .add(2 * (native_bvh as usize + node) + 1),
                        ]
                    };
                    if children[0] < 0 && children[1] < 0 {
                        bvh_order.push(unsafe {
                            *native_raw.bvh_nodeid.add(native_bvh as usize + node)
                        });
                    } else {
                        if children[1] >= 0 {
                            bvh_stack.push(children[1]);
                        }
                        if children[0] >= 0 {
                            bvh_stack.push(children[0]);
                        }
                    }
                }
                let element_start = unsafe { *native_raw.flex_elemdataadr.add(native_id) } as usize;
                let element_len = element_count * (dimension + 1);
                let native_elements = unsafe {
                    std::slice::from_raw_parts(native_raw.flex_elem.add(element_start), element_len)
                };
                let rust_flex = rust_model.flexes().iter().find(|flex| flex.name == name);
                if let Some(rust_flex) = rust_flex {
                    let rust_elements: Vec<i32> = rust_flex
                        .triangles
                        .iter()
                        .flat_map(|triangle| triangle.iter().map(|&index| index as i32))
                        .collect();
                    let mismatch = native_elements
                        .iter()
                        .zip(&rust_elements)
                        .filter(|(native, rust)| *native != *rust)
                        .count();
                    println!(
                        "PARITY_FLEX_TOPOLOGY\t{name}\tdim={dimension}\tnative_vertices={native_start}..{}\trust_vertices={}..{}\telements={element_count}/{}\tindex_mismatch={mismatch}\tbvh={native_bvh}/{native_bvhnum}\tmasks={native_contype}/{native_conaffinity}\tradius={native_radius}\tnative_first={:?}\trust_first={:?}",
                        native_start + native_vertices,
                        rust_flex.vertices.start,
                        rust_flex.vertices.end,
                        rust_flex.triangles.len(),
                        native_elements.get(..(dimension + 1).min(element_len)),
                        rust_elements.get(..(dimension + 1).min(rust_elements.len()))
                    );
                    println!("PARITY_BVH_ORDER\t{name}\t{bvh_order:?}");
                } else {
                    println!("PARITY_FLEX_TOPOLOGY\t{name}\tmissing Rust flex");
                }
            }
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_PRIMAL_FORCES").is_some() && entry == "arch/roman.xml" {
        let source = std::str::from_utf8(&bytes).unwrap();
        let primal_source = source.replace("noslip_iterations=\"1\"", "noslip_iterations=\"0\"");
        assert_ne!(
            source, primal_source,
            "Roman NoSlip option was not replaced"
        );
        let native_primal =
            NativeModel::from_bytes(entry, primal_source.as_bytes(), &assets).unwrap();
        let rust_primal = Model::from_bytes(entry, primal_source.as_bytes(), &assets).unwrap();
        let mut native_primal = native_primal.make_data().unwrap();
        let mut rust_primal = rust_primal.make_data().unwrap();
        native_primal.forward().unwrap();
        rust_primal.forward().unwrap();
        let native_force = native_primal.constraint_force_trace().to_vec();
        let rust_force = rust_primal.constraint_force_trace();
        let native_residual = native_primal.constraint_residual_trace();
        let rust_residual = rust_primal.constraint_residual_trace();
        let native_jacobian = native_primal.constraint_jacobian_trace();
        let rust_jacobian = rust_primal.constraint_jacobian_trace();
        let native_residual_on_rust_qacc =
            native_primal.constraint_residual_for_acceleration_trace(rust_primal.qacc());
        native_primal.update_constraints_for_trace(&rust_residual);
        let native_force_from_rust_residual = native_primal.constraint_force_trace();
        println!(
            "PARITY_PRIMAL_FORCE\trows=249..257\tnative={:?}\tRust={:?}\tnative_on_Rust_residual={:?}\tnative_residual={:?}\tRust_residual={:?}",
            &native_force[249..257],
            &rust_force[249..257],
            &native_force_from_rust_residual[249..257],
            &native_residual[249..257],
            &rust_residual[249..257]
        );
        println!(
            "PARITY_PRIMAL_QACC\t{}",
            largest_difference("qacc", native_primal.qacc(), rust_primal.qacc())
        );
        println!(
            "PARITY_PRIMAL_SUBTREE_COM\t{}",
            largest_difference(
                "subtree_com",
                &native_primal.subtree_center_trace(),
                &rust_primal.subtree_center_trace()
            )
        );
        println!(
            "PARITY_PRIMAL_CDOF\t{}",
            largest_difference(
                "cdof",
                &native_primal.spatial_dof_trace(),
                &rust_primal.spatial_dof_trace()
            )
        );
        println!(
            "PARITY_PRIMAL_RUST_QACC_RESIDUAL\t{}",
            largest_difference("Jqacc-aref", &native_residual_on_rust_qacc, &rust_residual)
        );
        for row in [130, 250, 251, 253, 254, 256] {
            let row_start = row * rust_primal.qacc().len();
            let native_row = &native_jacobian[row_start..row_start + rust_primal.qacc().len()];
            let rust_row = &rust_jacobian[row_start..row_start + rust_primal.qacc().len()];
            let jacobian_max = native_row
                .iter()
                .zip(rust_row)
                .enumerate()
                .map(|(column, (native, rust))| (column, (native - rust).abs()))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            println!(
                "PARITY_PRIMAL_JAC_PATTERN\trow={row}\tnative={:?}\tRust={:?}\tresidual_native_on_Rust_qacc={:.17e}\tresidual_Rust={:.17e}\tjacobian_max={jacobian_max:?}",
                native_primal.constraint_jacobian_columns_trace(row),
                rust_primal.constraint_jacobian_columns_trace(row),
                native_residual_on_rust_qacc[row],
                rust_residual[row]
            );
        }
    }
    if env::var_os("MUJOCO_PARITY_TRACE_MESH_VERTICES").is_some() {
        if let (Some(native_model), Some(rust_model)) = (&native, &rust) {
            for mesh in 0..native_model.meshes().len().min(rust_model.meshes().len()) {
                let native_vertices = &native_model.meshes()[mesh].vertices;
                let rust_vertices = &rust_model.meshes()[mesh].vertices;
                let max_difference = native_vertices
                    .iter()
                    .zip(rust_vertices)
                    .flat_map(|(a, b)| a.iter().zip(b.iter()))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                println!(
                    "PARITY_MESH_VERTICES\tmesh={mesh}\tcounts={}/{}\tmax_difference={max_difference:.17e}",
                    native_vertices.len(),
                    rust_vertices.len()
                );
            }
        }
    }
    let (Some(native), Some(native_mjb)) = (native, native_mjb) else {
        return;
    };
    phase("Rust MJB export");
    let rust_mjb = rust.as_ref().map(Model::to_hermetic_mjb);
    if let (Ok(native_mjb), Some(Ok(rust_mjb))) = (&native_mjb, &rust_mjb) {
        if env::var_os("MUJOCO_PARITY_TRACE_INERTIA").is_some()
            || env::var_os("MUJOCO_PARITY_TRACE_GEOMS").is_some()
        {
            let native_body_names = native.make_data().unwrap().body_names_trace();
            let rust_body_names = rust
                .as_ref()
                .and_then(|model| model.make_data().ok())
                .map(|data| data.body_names_trace())
                .unwrap_or_default();
            let native = File::read(native_mjb).unwrap();
            let rust_image = File::read(rust_mjb).unwrap();
            for field in [
                "body_ipos",
                "body_iquat",
                "body_mass",
                "body_inertia",
                "body_invweight0",
                "dof_M0",
                "dof_invweight0",
            ] {
                let native = &native.arrays[field];
                let rust = &rust_image.arrays[field];
                assert_eq!(native.len(), rust.len(), "{field} array size");
                let max = native
                    .chunks_exact(8)
                    .zip(rust.chunks_exact(8))
                    .enumerate()
                    .map(|(index, (native, rust))| {
                        let decode = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().unwrap());
                        let native = decode(native);
                        let rust = decode(rust);
                        (index, native, rust, (native - rust).abs())
                    })
                    .max_by(|a, b| a.3.total_cmp(&b.3));
                if let Some((index, native, rust, delta)) = max {
                    println!(
                        "PARITY_INERTIA\t{field}[{index}] native {native:.17e} Rust {rust:.17e} delta {delta:.3e}"
                    );
                    if field == "body_inertia" {
                        let body = index / 3;
                        println!(
                            "PARITY_INERTIA_BODY\tbody {body} axis {} native {:?} Rust {:?}",
                            index % 3,
                            native_body_names.get(body),
                            rust_body_names.get(body)
                        );
                    }
                }
                if matches!(field, "body_invweight0" | "dof_M0" | "dof_invweight0") {
                    for (index, (native, rust)) in
                        native.chunks_exact(8).zip(rust.chunks_exact(8)).enumerate()
                    {
                        let decode = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().unwrap());
                        let native = decode(native);
                        let rust = decode(rust);
                        if native != rust {
                            println!(
                                "PARITY_INERTIA_ENTRY\t{field}[{index}] native {native:.17e} Rust {rust:.17e}"
                            );
                        }
                    }
                }
            }
            for field in ["mesh_vert", "mesh_polynormal"] {
                let Some(native_values) = native.arrays.get(field) else {
                    continue;
                };
                let Some(rust_values) = rust_image.arrays.get(field) else {
                    continue;
                };
                let decode = |bytes: &[u8]| {
                    bytes
                        .chunks_exact(8)
                        .map(|value| f64::from_le_bytes(value.try_into().unwrap()))
                        .collect::<Vec<_>>()
                };
                println!(
                    "PARITY_MESH_ARRAY\t{}",
                    largest_difference(field, &decode(native_values), &decode(rust_values))
                );
            }
            if let Ok(ids) = env::var("MUJOCO_PARITY_TRACE_GEOMS") {
                for geom in ids
                    .split(',')
                    .filter_map(|value| value.parse::<usize>().ok())
                {
                    let read_f64 = |file: &File, field: &str, index: usize| {
                        let start = index * 8;
                        f64::from_le_bytes(file.arrays[field][start..start + 8].try_into().unwrap())
                    };
                    let read_i32 = |file: &File, field: &str, index: usize| {
                        let start = index * 4;
                        i32::from_le_bytes(file.arrays[field][start..start + 4].try_into().unwrap())
                    };
                    let native_body = read_i32(&native, "geom_bodyid", geom) as usize;
                    let rust_body = read_i32(&rust_image, "geom_bodyid", geom) as usize;
                    let body_filters = |file: &File, body: usize| {
                        (
                            read_i32(file, "body_parentid", body),
                            read_i32(file, "body_weldid", body),
                            read_i32(file, "body_contype", body),
                            read_i32(file, "body_conaffinity", body),
                            read_i32(file, "body_dofnum", body),
                        )
                    };
                    let vector = |file: &File, field: &str, count: usize| {
                        (0..count)
                            .map(|axis| read_f64(file, field, geom * count + axis))
                            .collect::<Vec<_>>()
                    };
                    println!(
                        "PARITY_GEOM_META\t{geom}\tNative body {native_body} filter {:?}, aabb {:?}, margin/gap {:?}/{:?}, pos {:?}, quat {:?}, invweight {:?}\tRust body {rust_body} filter {:?}, aabb {:?}, margin/gap {:?}/{:?}, pos {:?}, quat {:?}, invweight {:?}",
                        body_filters(&native, native_body),
                        vector(&native, "geom_aabb", 6),
                        vector(&native, "geom_margin", 1),
                        vector(&native, "geom_gap", 1),
                        vector(&native, "geom_pos", 3),
                        vector(&native, "geom_quat", 4),
                        (0..2)
                            .map(|axis| read_f64(
                                &native,
                                "body_invweight0",
                                native_body * 2 + axis
                            ))
                            .collect::<Vec<_>>(),
                        body_filters(&rust_image, rust_body),
                        vector(&rust_image, "geom_aabb", 6),
                        vector(&rust_image, "geom_margin", 1),
                        vector(&rust_image, "geom_gap", 1),
                        vector(&rust_image, "geom_pos", 3),
                        vector(&rust_image, "geom_quat", 4),
                        (0..2)
                            .map(|axis| read_f64(
                                &rust_image,
                                "body_invweight0",
                                rust_body * 2 + axis
                            ))
                            .collect::<Vec<_>>()
                    );
                }
            }
            if native.count("nmesh") > 0 {
                let native_faces = mesh_graph_faces(&native, 0).unwrap();
                let rust_faces = mesh_graph_faces(&rust_image, 0).unwrap();
                println!(
                    "PARITY_MESH_GRAPH\tmesh 0 same {} native {:?} Rust {:?}",
                    native_faces == rust_faces,
                    &native_faces[..native_faces.len().min(12)],
                    &rust_faces[..rust_faces.len().min(12)]
                );
                println!(
                    "PARITY_MESH_FACE_ORDER\tmesh 0 same {} native {:?} Rust {:?}",
                    native.arrays["mesh_face"] == rust_image.arrays["mesh_face"],
                    native.arrays["mesh_face"].get(..48),
                    rust_image.arrays["mesh_face"].get(..48)
                );
                let native_polygons = mesh_polygon_sets(&native, 0).unwrap();
                let rust_polygons = mesh_polygon_sets(&rust_image, 0).unwrap();
                let mut native_sets = native_polygons.clone();
                let mut rust_sets = rust_polygons.clone();
                native_sets.sort();
                rust_sets.sort();
                println!(
                    "PARITY_MESH_POLYGON_SETS\tmesh 0 same {} native {} Rust {}",
                    native_sets == rust_sets,
                    native_polygons.len(),
                    rust_polygons.len()
                );
                println!(
                    "PARITY_MESH_POLYGON_ORDER\tnative {:?}\tRust {:?}",
                    &native_polygons[..native_polygons.len().min(8)],
                    &rust_polygons[..rust_polygons.len().min(8)]
                );
                for (label, file) in [("native", &native), ("Rust", &rust_image)] {
                    let first = file.int("mesh_polyadr", 0).unwrap() as usize;
                    let count = file.int("mesh_polynum", 0).unwrap() as usize;
                    let keys: Vec<_> = (first..first + count)
                        .map(|polygon| {
                            let normal: [f64; 3] = std::array::from_fn(|axis| {
                                let bytes = &file.arrays["mesh_polynormal"]
                                    [(3 * polygon + axis) * 8..(3 * polygon + axis + 1) * 8];
                                f64::from_le_bytes(bytes.try_into().unwrap())
                            });
                            (
                                (normal[1].atan2(normal[0]) / 0.01).round() as i32,
                                (normal[2].acos() / 0.01).round() as i32,
                            )
                        })
                        .collect();
                    println!("PARITY_MESH_KEYS\\t{label} {keys:?}");
                    let quat =
                        nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
                            f64::from_le_bytes(file.arrays["mesh_quat"][..8].try_into().unwrap()),
                            f64::from_le_bytes(file.arrays["mesh_quat"][8..16].try_into().unwrap()),
                            f64::from_le_bytes(
                                file.arrays["mesh_quat"][16..24].try_into().unwrap(),
                            ),
                            f64::from_le_bytes(
                                file.arrays["mesh_quat"][24..32].try_into().unwrap(),
                            ),
                        ));
                    let source_keys: Vec<_> = (first..first + count)
                        .map(|polygon| {
                            let normal = nalgebra::Vector3::from_fn(|axis, _| {
                                let bytes = &file.arrays["mesh_polynormal"]
                                    [(3 * polygon + axis) * 8..(3 * polygon + axis + 1) * 8];
                                f64::from_le_bytes(bytes.try_into().unwrap())
                            });
                            let normal = quat * normal;
                            (
                                (normal.y.atan2(normal.x) / 0.01).round() as i32,
                                (normal.z.acos() / 0.01).round() as i32,
                            )
                        })
                        .collect();
                    println!("PARITY_MESH_SOURCE_KEYS\\t{label} {source_keys:?}");
                    let inverse_source_keys: Vec<_> = (first..first + count)
                        .map(|polygon| {
                            let normal = nalgebra::Vector3::from_fn(|axis, _| {
                                let bytes = &file.arrays["mesh_polynormal"]
                                    [(3 * polygon + axis) * 8..(3 * polygon + axis + 1) * 8];
                                f64::from_le_bytes(bytes.try_into().unwrap())
                            });
                            let normal = quat.inverse() * normal;
                            (
                                (normal.y.atan2(normal.x) / 0.01).round() as i32,
                                (normal.z.acos() / 0.01).round() as i32,
                            )
                        })
                        .collect();
                    println!("PARITY_MESH_INVERSE_SOURCE_KEYS\\t{label} {inverse_source_keys:?}");
                }
            }
        }
        phase(STAGES[2]);
        record(2, metadata(native_mjb, rust_mjb));
    }
    phase(STAGES[3]);
    let native_mjb_for_trace = native_mjb.clone();
    let imported_rust = record(
        3,
        native_mjb.and_then(|mjb| Model::from_bytes("transfer.mjb", &mjb, &Assets::new())),
    );
    if env::var_os("MUJOCO_PARITY_TRACE_MODEL_TRANSFER").is_some()
        && let (Some(source), Some(imported)) = (rust.as_ref(), imported_rust.as_ref())
    {
        println!(
            "PARITY_TRANSFER_COUNTS\tmeshes {} / {}\tgeoms {} / {}",
            source.meshes().len(),
            imported.meshes().len(),
            source.geoms().len(),
            imported.geoms().len()
        );
        let source_collision = source.collision_mesh_trace();
        let imported_collision = imported.collision_mesh_trace();
        let collision_mismatch = source_collision
            .iter()
            .zip(&imported_collision)
            .position(|(a, b)| a != b);
        println!(
            "PARITY_TRANSFER_COLLISION_MESH\titems {} / {}\tfirst_mismatch {:?}",
            source_collision.len(),
            imported_collision.len(),
            collision_mismatch
        );
        let source_roundtrip_bytes = source.to_hermetic_mjb().unwrap();
        let imported_roundtrip_bytes = imported.reexport_mjb_trace().unwrap();
        let source_roundtrip = File::read(&source_roundtrip_bytes).unwrap();
        let imported_roundtrip = File::read(&imported_roundtrip_bytes).unwrap();
        if let Ok(native_bytes) = native_mjb_for_trace.as_deref() {
            let native_file = File::read(native_bytes).unwrap();
            if native_file.options != imported_roundtrip.options {
                let first = native_file
                    .options
                    .iter()
                    .zip(imported_roundtrip.options)
                    .position(|(a, b)| a != b);
                println!("PARITY_NATIVE_MJB_ROUNDTRIP_OPTIONS\tfirst_mismatch {first:?}");
            }
            let fields = native_file
                .arrays
                .keys()
                .chain(imported_roundtrip.arrays.keys())
                .copied()
                .collect::<BTreeSet<_>>();
            for field in fields {
                let original = native_file.arrays.get(field);
                let reexported = imported_roundtrip.arrays.get(field);
                if original == reexported {
                    continue;
                }
                let first = original
                    .zip(reexported)
                    .and_then(|(a, b)| a.iter().zip(b.iter()).position(|(a, b)| a != b));
                println!(
                    "PARITY_NATIVE_MJB_ROUNDTRIP_FIELD\t{field}\tbytes {} / {}\tfirst_byte_mismatch {first:?}",
                    original.map_or(0, |bytes| bytes.len()),
                    reexported.map_or(0, |bytes| bytes.len())
                );
            }
        }
        if source_roundtrip.options != imported_roundtrip.options {
            let first = source_roundtrip
                .options
                .iter()
                .zip(imported_roundtrip.options)
                .position(|(a, b)| a != b);
            println!("PARITY_TRANSFER_MJB_OPTIONS\tfirst_mismatch {first:?}");
        }
        let fields = source_roundtrip
            .arrays
            .keys()
            .chain(imported_roundtrip.arrays.keys())
            .copied()
            .collect::<BTreeSet<_>>();
        for field in fields {
            let source_bytes = source_roundtrip.arrays.get(field);
            let imported_bytes = imported_roundtrip.arrays.get(field);
            if source_bytes == imported_bytes {
                continue;
            }
            let first = source_bytes
                .zip(imported_bytes)
                .and_then(|(a, b)| a.iter().zip(b.iter()).position(|(a, b)| a != b));
            println!(
                "PARITY_TRANSFER_MJB_FIELD\t{field}\tbytes {} / {}\tfirst_byte_mismatch {first:?}",
                source_bytes.map_or(0, |bytes| bytes.len()),
                imported_bytes.map_or(0, |bytes| bytes.len())
            );
        }
        for (mesh_id, (source, imported)) in
            source.meshes().iter().zip(imported.meshes()).enumerate()
        {
            let vertex_delta = source
                .vertices
                .iter()
                .zip(&imported.vertices)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            let face_mismatch = source
                .faces
                .iter()
                .zip(&imported.faces)
                .position(|(a, b)| a != b);
            if source.vertices.len() != imported.vertices.len()
                || source.faces.len() != imported.faces.len()
                || vertex_delta != 0.0
                || face_mismatch.is_some()
            {
                println!(
                    "PARITY_TRANSFER_MESH\t{mesh_id}\tvertices {} / {} max_delta {:.3e}\tfaces {} / {} first_face_mismatch {:?}",
                    source.vertices.len(),
                    imported.vertices.len(),
                    vertex_delta,
                    source.faces.len(),
                    imported.faces.len(),
                    face_mismatch
                );
            }
        }
        for (geom_id, (source, imported)) in source.geoms().iter().zip(imported.geoms()).enumerate()
        {
            let position_delta =
                (source.pose.translation.vector - imported.pose.translation.vector).norm();
            let rotation_delta = source.pose.rotation.angle_to(&imported.pose.rotation);
            if source.body != imported.body
                || source.shape != imported.shape
                || position_delta != 0.0
                || rotation_delta != 0.0
            {
                println!(
                    "PARITY_TRANSFER_GEOM\t{geom_id}\t{:?} / {:?}\tbody {} / {}\tshape {:?} / {:?}\tposition_delta {:.3e}\trotation_delta {:.3e}",
                    source.name,
                    imported.name,
                    source.body,
                    imported.body,
                    source.shape,
                    imported.shape,
                    position_delta,
                    rotation_delta
                );
            }
        }
    }
    let imported_native = rust_mjb.and_then(|mjb| {
        phase(STAGES[4]);
        record(
            4,
            mjb.and_then(|mjb| NativeModel::from_bytes("transfer.mjb", &mjb, &Assets::new())),
        )
    });
    let trace_every_step = env::var_os("MUJOCO_PARITY_TRACE_EVERY_STEP").is_some();
    let trace_stage = env::var("MUJOCO_PARITY_TRACE_STAGE")
        .ok()
        .and_then(|stage| stage.parse::<usize>().ok());
    for (stage, model) in [(5, rust), (6, imported_rust)] {
        if trace_stage.is_some_and(|selected| selected != stage && selected != 7) {
            continue;
        }
        if trace_stage == Some(7) {
            continue;
        }
        if trace_every_step && trace_stage.is_none() && stage != 5 {
            continue;
        }
        if let Some(model) = model {
            phase(STAGES[stage]);
            record(
                stage,
                model.make_data().and_then(|data| trajectory(&native, data)),
            );
        }
    }
    if trace_every_step || trace_stage.is_some_and(|stage| stage != 7) {
        return;
    }
    if let Some(model) = imported_native {
        phase(STAGES[7]);
        record(
            7,
            model.make_data().and_then(|data| trajectory(&native, data)),
        );
    }
}

fn run_case(
    group: &str,
    entry: &str,
    mode: &str,
    fixture_root: &Path,
    directory: &Path,
    executable: &Path,
) -> [String; 9] {
    // Files allow the controller to enforce the deadline even if native warnings fill a pipe.
    let stdout = directory.join("stdout");
    let stderr = directory.join("stderr");
    let mut command = Command::new(executable);
    command
        .args([
            "--ignored",
            "--exact",
            "parity_audit::audit_case",
            "--nocapture",
        ])
        .env("MUJOCO_PARITY_CASE", format!("{group}/{entry}"))
        .env("MUJOCO_PARITY_CASE_ROOT", fixture_root)
        .current_dir(directory)
        .stdout(fs::File::create(&stdout).unwrap())
        .stderr(fs::File::create(&stderr).unwrap());
    if let Some(plugin) = mode.strip_prefix("plugin:") {
        command.env("MUJOCO_PARITY_EXPECT_PLUGIN_REJECTION", plugin);
    } else {
        command.env_remove("MUJOCO_PARITY_EXPECT_PLUGIN_REJECTION");
    }
    let mut child = command.spawn().unwrap();
    let timeout = env::var("MUJOCO_PARITY_TIMEOUT_SECONDS")
        .map_or(60, |seconds| seconds.parse::<u64>().unwrap());
    let deadline = Instant::now() + Duration::from_secs(timeout);
    let timed_out = loop {
        if child.try_wait().unwrap().is_some() {
            break false;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            break true;
        }
        thread::sleep(Duration::from_millis(15));
    };
    let status = child.wait().unwrap();
    let mut stages = std::array::from_fn(|_| String::from("-"));
    let stdout = fs::read(stdout).unwrap();
    let stdout = String::from_utf8_lossy(&stdout);
    let mut active = "starting worker";
    for line in stdout.lines() {
        if env::var_os("MUJOCO_PARITY_PROFILE_RUST_STEP").is_some()
            && (line.starts_with("PARITY_PROFILE_RUST_STEP\t")
                || line.starts_with("PARITY_PROFILE_RUST_SOLVE\t"))
        {
            println!("{line}");
        }
        if env::var_os("MUJOCO_PARITY_TRACE_EVERY_STEP").is_some()
            && (line.starts_with("PARITY_TRACE\t")
                || line.starts_with("PARITY_TRACE_MAX\t")
                || line.starts_with("PARITY_PREFLIGHT\t")
                || line.starts_with("PARITY_SOLVER")
                || line.starts_with("PARITY_SMOOTH\t")
                || line.starts_with("PARITY_SMOOTH_FORCE_")
                || line.starts_with("PARITY_EFFECTIVE_")
                || line.starts_with("PARITY_MASS_MATRIX\t")
                || line.starts_with("PARITY_CRB_MASS_PROBE\t")
                || line.starts_with("PARITY_CRB_VS_RUNTIME_MASS\t")
                || line.starts_with("PARITY_CRB_MASS_AT_RUNTIME_MAX\t")
                || line.starts_with("PARITY_CONSTRAINT")
                || line.starts_with("PARITY_DETAIL_NOSLIP_Y")
                || line.starts_with("PARITY_DETAIL_NOSLIP_FACTOR")
                || line.starts_with("PARITY_GENERALIZED_CONSTRAINT_FORCE\t")
                || line.starts_with("PARITY_BODY_INVWEIGHT")
                || line.starts_with("PARITY_REFERENCE_FACTOR\t")
                || line.starts_with("PARITY_CONTACT")
                || line.starts_with("PARITY_PRESTEP_")
                || line.starts_with("PARITY_DETAIL\t")
                || line.starts_with("PARITY_DETAIL_")
                || line.starts_with("PARITY_DETAIL_FIRST_CONTACT\t")
                || line.starts_with("PARITY_IPC\t")
                || line.starts_with("PARITY_IPC_ITER\t")
                || line.starts_with("PARITY_FORCE_NATIVE_STATE\t")
                || line.starts_with("PARITY_FORCED_STATE_")
                || line.starts_with("PARITY_CG_")
                || line.starts_with("PARITY_RUST_CG_STATE\t")
                || line.starts_with("PARITY_RUST_CG_PARTS\t")
                || line.starts_with("PARITY_RUST_CG_UPDATE\t")
                || line.starts_with("PARITY_RUST_CG_AFTER\t")
                || line.starts_with("PARITY_RUST_MV_COMPONENTS\t")
                || line.starts_with("PARITY_RUST_MV_FINAL\t")
                || line.starts_with("PARITY_RUST_GRID_MV\t")
                || line.starts_with("PARITY_FLEX_METRIC")
                || line.starts_with("PARITY_NATIVE_ISLAND\t")
                || line.starts_with("PARITY_RUST_ISLAND\t"))
        {
            println!("{line}");
        }
        if env::var_os("MUJOCO_PARITY_TRACE_GEOMS").is_some()
            && (line.starts_with("PARITY_GEOM_META\t")
                || line.starts_with("PARITY_GEOM_WORLD\t")
                || line.starts_with("PARITY_RUST_BODY_PAIR\t")
                || line.starts_with("PARITY_GEOM_COLLISION\t")
                || line.starts_with("PARITY_NATIVE_BODY_FILTER\t")
                || line.starts_with("PARITY_EXCLUDE_PAIR\t"))
        {
            println!("{line}");
        }
        if env::var_os("MUJOCO_PARITY_TRACE_AR_PATTERN").is_some()
            && (line.starts_with("PARITY_NATIVE_AR_PATTERN\t")
                || line.starts_with("PARITY_RUST_AR_PATTERN\t"))
        {
            println!("{line}");
        }
        if env::var_os("MUJOCO_PARITY_TRACE_QCQP2_ROW").is_some()
            && line.starts_with("PARITY_QCQP2\t")
        {
            println!("{line}");
        }
        if env::var_os("MUJOCO_PARITY_TRACE_PRIMAL_FORCES").is_some()
            && line.starts_with("PARITY_PRIMAL_FORCE\t")
        {
            println!("{line}");
        }
        if env::var_os("MUJOCO_PARITY_TRACE_INERTIA").is_some()
            && (line.starts_with("PARITY_INERTIA\t")
                || line.starts_with("PARITY_INERTIA_BODY\t")
                || line.starts_with("PARITY_MESH_")
                || line.starts_with("PARITY_GEOM_META\t"))
        {
            println!("{line}");
        }
        if env::var_os("MUJOCO_PARITY_TRACE_HULL").is_some()
            && line.starts_with("PARITY_HULL_INPUT\t")
        {
            println!("{line}");
        }
        if let Some(event) = line.strip_prefix("PARITY\t") {
            let (stage, value) = event.split_once('\t').unwrap();
            stages[stage.parse::<usize>().unwrap()] = value.into();
        }
        if let Some(name) = line.strip_prefix("PARITY_PHASE\t") {
            active = name;
        }
    }
    if env::var_os("MUJOCO_TRACE_PRIMAL_EVAL").is_some() {
        let stderr = fs::read(&stderr).unwrap();
        for line in String::from_utf8_lossy(&stderr).lines() {
            if line.starts_with("NATIVE_PRIMAL_POINT\t")
                || line.starts_with("NATIVE_CG_STATE\t")
                || line.starts_with("NATIVE_CG_PARTS\t")
                || line.starts_with("NATIVE_CG_UPDATE\t")
                || line.starts_with("NATIVE_CG_AFTER\t")
                || line.starts_with("NATIVE_MV_COMPONENTS\t")
                || line.starts_with("NATIVE_MV_TOTAL\t")
            {
                println!("{line}");
            }
        }
    }
    if timed_out || !status.success() {
        stages[8] = if timed_out {
            format!("fail: case exceeded {timeout} seconds during {active}")
        } else {
            format!(
                "fail: {status} during {active}: {}",
                String::from_utf8_lossy(&fs::read(stderr).unwrap())
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        };
    } else if !stages[..8].iter().any(|stage| stage.starts_with("fail:")) {
        let expected_stages = if mode.starts_with("plugin:") {
            2
        } else {
            STAGES.len()
        };
        if stages[..expected_stages].iter().any(|stage| stage == "-") {
            stages[8] = "fail: child did not complete all required stages".into();
        }
    }
    stages
}

#[test]
#[ignore = "requires the pinned MuJoCo model checkout and generated release fixtures"]
fn audit_corpus() {
    assert!(
        env::var_os("MUJOCO_CORE_LIBRARY").is_some_and(|path| Path::new(&path).is_absolute()),
        "set MUJOCO_CORE_LIBRARY to the absolute path to MuJoCo 4.0.1"
    );
    native::Library::open_installed().unwrap();
    let upstream = pinned_models();
    let release = root("release");
    let reproductions = root("repro");
    let entries: Vec<_> = MANIFEST
        .lines()
        .skip(1)
        .map(|line| {
            let mut fields = line.split('\t');
            (
                fields.next().unwrap(),
                fields.next().unwrap(),
                fields.next().unwrap(),
            )
        })
        .collect();
    let selection = env::var("MUJOCO_PARITY_FILTER").unwrap_or_default();
    let selected_entries: Vec<_> = entries
        .iter()
        .copied()
        .filter(|(group, entry, _)| format!("{group}/{entry}").contains(&selection))
        .collect();
    let actual: BTreeSet<_> = files(&upstream)
        .into_iter()
        .filter(|path| {
            matches!(
                path.extension().and_then(|ext| ext.to_str()),
                Some("xml" | "urdf" | "mjb" | "mjz")
            )
        })
        .map(|path| relative(&upstream, &path))
        .collect();
    let expected = entries
        .iter()
        .filter(|(group, _, _)| *group == "upstream")
        .map(|(_, entry, _)| entry.to_string())
        .collect();
    assert_eq!(actual, expected, "upstream manifest is incomplete");
    let fixture_root = |group| match group {
        "upstream" => &upstream,
        "release" => &release,
        _ => &reproductions,
    };
    for &(group, entry, _) in &selected_entries {
        assert!(
            fixture_root(group).join(entry).is_file(),
            "missing fixture {group}/{entry}"
        );
    }
    let output = PathBuf::from(
        env::var_os("MUJOCO_PARITY_RESULTS")
            .expect("set MUJOCO_PARITY_RESULTS to a TSV output path"),
    );
    assert!(!selected_entries.is_empty(), "no matching fixture");
    if selected_entries
        .iter()
        .any(|(group, _, _)| *group == "release")
    {
        let library = native::Library::open_installed().unwrap();
        for plugin in crate::builtin_plugins::NAMES {
            library.plugin_slot(plugin).unwrap();
        }
    }
    let timestamp = SystemTime::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let work = env::temp_dir().join(format!("mujoco-parity-{}-{timestamp}", std::process::id()));
    fs::create_dir(&work).unwrap();
    // Keep a stable executable while other Cargo commands may rebuild the test target.
    let executable = work.join(format!("case{}", env::consts::EXE_SUFFIX));
    fs::copy(env::current_exe().unwrap(), &executable).unwrap();
    let next = AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(Vec::new());
    thread::scope(|scope| {
        for _ in 0..selected_entries.len().min(4) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(group, entry, mode)) = selected_entries.get(index) else {
                        break;
                    };
                    let directory = work.join(index.to_string());
                    fs::create_dir(&directory).unwrap();
                    let stages = if mode == "fragment" {
                        std::array::from_fn(|i| {
                            if i == 0 { "include fragment" } else { "-" }.into()
                        })
                    } else {
                        run_case(
                            group,
                            entry,
                            mode,
                            fixture_root(group),
                            &directory,
                            &executable,
                        )
                    };
                    let first = if stages[0] == "include fragment" {
                        "include fragment"
                    } else {
                        stages
                            .iter()
                            .position(|s| s.starts_with("fail:"))
                            .map_or_else(
                                || {
                                    if mode.starts_with("plugin:") {
                                        "expected plugin rejection"
                                    } else {
                                        "pass"
                                    }
                                },
                                |i| if i == 8 { "runner" } else { STAGES[i] },
                            )
                    };
                    rows.lock().unwrap().push((
                        index,
                        format!("{group}\t{entry}\t{first}\t{}", stages.join("\t")),
                        first,
                    ));
                }
            });
        }
    });
    fs::remove_dir_all(work).unwrap();
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|row| row.0);
    let mut report = format!(
        "group\tentry\tfirst outcome\t{}\trunner\n",
        STAGES.join("\t")
    );
    for (_, row, _) in &rows {
        report.push_str(row);
        report.push('\n');
    }
    fs::write(&output, report).unwrap();
    if env::var_os("MUJOCO_PARITY_STRICT").is_some() {
        assert!(
            rows.iter().all(|row| matches!(
                row.2,
                "pass" | "expected plugin rejection" | "include fragment"
            )),
            "corpus has failures; see {}",
            output.display()
        );
    }
}
