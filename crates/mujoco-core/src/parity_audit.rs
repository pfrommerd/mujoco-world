use crate::{Assets, Model, State, mjb_bundle::File, native};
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

fn metadata(reference: &[u8], candidate: &[u8]) -> Result<(), String> {
    let native = File::read(reference)?;
    let rust = File::read(candidate)?;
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
        "nsensordata",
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
    let name_at = |file: &File<'_>, field: &str, index| -> Result<String, String> {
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
    };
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
    let plugin_states = |file: &File<'_>| {
        (0..file.count("nplugin"))
            .map(|index| {
                Ok((
                    name_at(file, "name_pluginadr", index)?,
                    file.int("plugin_statenum", index)?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()
    };
    let expected = plugin_states(&native)?;
    let actual = plugin_states(&rust)?;
    if expected != actual {
        return Err(format!(
            "plugin states: native {expected:?}, Rust {actual:?}"
        ));
    }
    Ok(())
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

trait Trial {
    fn state(&self, state: State) -> Vec<f64>;
    fn control(&mut self, controls: &[f64]) -> Result<(), String>;
    fn readouts(&self) -> [(&'static str, &[f64]); 3];
    fn forward(&mut self) -> Result<(), String>;
    fn step(&mut self) -> Result<(), String>;
}

macro_rules! trial {
    ($data:ty, $control:expr, $advance:expr) => {
        impl Trial for $data {
            fn state(&self, state: State) -> Vec<f64> {
                self.state(state)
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
    |result| result
);
trial!(
    native::Data,
    |data: &mut native::Data, ctrl: &[f64]| data.set_state(State::Control, ctrl),
    |()| Ok(())
);

fn trajectory(
    reference: &std::rc::Rc<native::Model>,
    mut candidate: impl Trial,
) -> Result<(), String> {
    // Allocate a fresh reference for each path so each starts at the same reset state.
    let mut native = reference.make_data()?;
    native.forward();
    candidate.forward()?;
    let controls: Vec<_> = (0..native.ctrl().len())
        .map(|index| if index % 2 == 0 { 0.04 } else { -0.04 })
        .collect();
    let mut previous = 0;
    for checkpoint in CHECKPOINTS {
        for step in previous..checkpoint {
            if step == 0 {
                native.control(&controls)?;
                candidate.control(&controls)?;
            }
            native.step();
            candidate
                .step()
                .map_err(|error| format!("step {}: {error}", step + 1))?;
        }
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
            for ((field, a), (_, b)) in native.readouts().into_iter().zip(candidate.readouts()) {
                compare(field, a, b)?;
            }
            Ok::<(), String>(())
        })();
        result.map_err(|error| format!("checkpoint {checkpoint}: {error}"))?;
        previous = checkpoint;
    }
    Ok(())
}

fn event(stage: usize, result: &str) {
    let sanitized = result.split_whitespace().collect::<Vec<_>>().join(" ");
    println!("PARITY\t{stage}\t{sanitized}");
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
fn repository_plugin_binary_uses_the_native_registry() {
    if env::var_os("MUJOCO_CORE_PLUGINS").is_none() {
        return;
    }
    let library = native::Library::open_installed().unwrap();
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
    let library = native::Library::open_installed().unwrap();
    let native = match entry.rsplit_once('.').unwrap().1 {
        "mjb" => library.load_mjb(&bytes),
        _ => library.load_bundle(entry, &bytes, &assets),
    };
    let native = match native {
        Err(error)
            if group == "upstream"
                && error.lines().any(|line| {
                    line.split_once("plugin ")
                        .is_some_and(|(_, tail)| tail.contains("not found"))
                }) =>
        {
            event(0, &format!("plugin excluded: {error}"));
            return;
        }
        result => record(0, result),
    };
    let native_mjb = native.as_ref().map(|model| model.to_hermetic_mjb());
    if group == "upstream"
        && let Some(Ok(mjb)) = &native_mjb
        && File::read(mjb).is_ok_and(|file| file.count("nplugin") > 0)
    {
        event(
            0,
            "plugin excluded: compiled native model has plugin instances",
        );
        return;
    }
    let rust = record(1, Model::from_bytes(entry, &bytes, &assets));
    let (Some(native), Some(native_mjb)) = (native, native_mjb) else {
        return;
    };
    let rust_mjb = rust.as_ref().map(Model::to_hermetic_mjb);
    if let (Ok(native_mjb), Some(Ok(rust_mjb))) = (&native_mjb, &rust_mjb) {
        record(2, metadata(native_mjb, rust_mjb));
    }
    let imported_rust = record(
        3,
        native_mjb.and_then(|mjb| Model::from_bytes("transfer.mjb", &mjb, &Assets::new())),
    );
    let imported_native =
        rust_mjb.and_then(|mjb| record(4, mjb.and_then(|mjb| library.load_mjb(&mjb))));
    for (stage, model) in [(5, rust), (6, imported_rust)] {
        if let Some(model) = model {
            record(
                stage,
                model.make_data().and_then(|data| trajectory(&native, data)),
            );
        }
    }
    if let Some(model) = imported_native {
        record(
            7,
            model.make_data().and_then(|data| trajectory(&native, data)),
        );
    }
}

fn run_case(
    group: &str,
    entry: &str,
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
    if group != "release" {
        command.env_remove("MUJOCO_CORE_PLUGINS");
    }
    let mut child = command.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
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
    for line in String::from_utf8_lossy(&fs::read(stdout).unwrap()).lines() {
        if let Some(event) = line.strip_prefix("PARITY\t") {
            let (stage, value) = event.split_once('\t').unwrap();
            stages[stage.parse::<usize>().unwrap()] = value.into();
        }
    }
    if timed_out || !status.success() {
        stages[8] = if timed_out {
            "fail: case exceeded 60 seconds".into()
        } else {
            format!(
                "fail: {status} {}",
                String::from_utf8_lossy(&fs::read(stderr).unwrap())
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        };
    } else if stages[0] == "-" {
        stages[8] = "fail: child reported no stages".into();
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
    for &(group, entry, _) in &entries {
        assert!(
            fixture_root(group).join(entry).is_file(),
            "missing fixture {group}/{entry}"
        );
    }
    let output = PathBuf::from(
        env::var_os("MUJOCO_PARITY_RESULTS")
            .expect("set MUJOCO_PARITY_RESULTS to a TSV output path"),
    );
    let selection = env::var("MUJOCO_PARITY_FILTER").unwrap_or_default();
    let entries: Vec<_> = entries
        .into_iter()
        .filter(|(group, entry, _)| format!("{group}/{entry}").contains(&selection))
        .collect();
    assert!(!entries.is_empty(), "no matching fixture");
    if entries.iter().any(|(group, _, _)| *group == "release") {
        assert!(
            env::var_os("MUJOCO_CORE_PLUGINS").is_some_and(|path| Path::new(&path).is_absolute()),
            "set MUJOCO_CORE_PLUGINS to the absolute path to the repository plugin library"
        );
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
        for _ in 0..entries.len().min(4) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(group, entry, mode)) = entries.get(index) else {
                        break;
                    };
                    let directory = work.join(index.to_string());
                    fs::create_dir(&directory).unwrap();
                    let stages = if mode == "fragment" {
                        std::array::from_fn(|i| {
                            if i == 0 { "include fragment" } else { "-" }.into()
                        })
                    } else {
                        run_case(group, entry, fixture_root(group), &directory, &executable)
                    };
                    let first = if stages[0].starts_with("plugin excluded") {
                        "plugin excluded"
                    } else if stages[0] == "include fragment" {
                        "include fragment"
                    } else {
                        stages
                            .iter()
                            .position(|s| s.starts_with("fail:"))
                            .map_or("pass", |i| if i == 8 { "runner" } else { STAGES[i] })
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
            rows.iter()
                .all(|row| matches!(row.2, "pass" | "plugin excluded" | "include fragment")),
            "corpus has failures; see {}",
            output.display()
        );
    }
}
