# MuJoCo 4.0.1 parity audit

The reference uses the official double-precision MuJoCo 4.0.1 C library
and the release's `model/` tree. [Pinned upstream source](https://github.com/google-deepmind/mujoco/tree/4ed093a9f06b170bd1564942fa37e1bb907d93e3/model)

Each row identifies the first failed stage and records independent outcomes
for both MJB paths. A dash means that stage did not run.
[Fixture manifest](../crates/mujoco-core/tests/fixtures/parity/manifest.tsv) ·
[Phase 1 results](mujoco-parity-results.tsv) ·
[Phase 2 results](mujoco-parity-phase2-results.tsv)

## Phase 1 baseline

The Linux x86-64 run covered 101 upstream model entries, the three release smoke
worlds, and ten reduced reproductions. The upstream and release rows use an
optimized test build. The reduced rows use the development test build.

| First outcome | Upstream models | Release worlds | Reduced fixtures |
| --- | ---: | ---: | ---: |
| Passed all stages | 35 | 1 | 2 |
| Plugin excluded | 12 | 2 | 0 |
| Rust source rejected | 24 | 0 | 6 |
| Trajectory mismatch | 17 | 0 | 2 |
| Runner deadline reached before a discrepancy was recorded | 13 | 0 | 0 |

The runner hit its 60-second deadline on 18 entries. Five had already recorded
a source or trajectory failure. A separate case, `flex/bunny_shell.xml`, hit a
native narrowphase arena error during the Rust-exported MJB trajectory after
both Rust trajectories had diverged.

Native-to-Rust MJB transfer loaded 94 models, including all 30 whose source
the Rust compiler rejected. Of the 94 loaded models, 54 matched the native
trajectory through step 100, 28 diverged, and 12 did not finish comparison.
All 64 attempted Rust-to-native loads succeeded. Of those, 44 matched the
native source trajectory, 12 diverged, and eight did not finish comparison.

The standalone and attached URDF fixtures both use an external OBJ. They
passed source compilation, metadata comparison, MJB transfer, and the
trajectory checks. The plugin-free release world `@examples/world` also
passed. `@examples/controllers` and `@pusht/pusht` were excluded because
they require engine plugins.

## Phase 2

Rust now handles repeated MJCF sections in authored order, including sections
expanded from includes and attached models. It also accepts negative plane
display extents, compiles damping ratios for position and integrated-velocity
actuators, and computes finite-cell occupancy and mass for interpolated flex
surfaces. The contact fixes cover exact-margin box faces and normal correction
for legacy CCD against heightfields.

Rust-exported MJBs now contain rigid-body collision trees. That removed the
native narrowphase arena failure on `flex/bunny_shell.xml` and let the native
runtime step Rust's export through checkpoint 100. The sparse flex metric
ordering is now serialized for direct flexes. With that ordering,
`plastic/foil.xml` passes the native trajectory from Rust's MJB. Matching
upstream frame accumulation also made `humanoid/22_humanoids.xml` pass the
Rust-to-native trajectory. All ten reduced fixtures, including both
external-mesh URDF fixtures, pass every stage and run in the regular
combined-feature unit suite.

| First outcome | Phase 1 | Phase 2 |
| --- | ---: | ---: |
| Passed all stages | 38 | 56 |
| Plugin excluded | 14 | 14 |
| Rust source rejected | 30 | 0 |
| Trajectory mismatch | 19 | 27 |
| Runner deadline reached before a discrepancy was recorded | 13 | 17 |

The extra trajectory failures include models that Phase 1 stopped at source
compilation. Both MJB directions passed every attempted load in this run, with
95 successful loads each. The deadline left some stages unmeasured.

## Repository world playback

The live compiler emitted hermetic MJBs for the three example worlds, PushT,
the four indoor entry points, RoboCasa, Franka Kitchen, and the four Robomimic
tasks with their default inputs. All 14 loaded in Rust with an empty asset map
and advanced two finite steps. RoboCasa and all four Robomimic MJBs use
elliptic cones. This is a playback smoke check for the repository worlds.
The pinned corpus above measures numerical parity against native MuJoCo.

To repeat the core unit check with a directory of response payloads, run
`repository_mjbs_load_and_step` with both backend features enabled and
`MUJOCO_PARITY_WORLD_BUNDLES` set to that directory. The test uses the same
Rust MJB entry point as the viewer.

## Run the audit

Use an official MuJoCo 4.0.1 shared library, a clean checkout of the pinned
source, and the project Python environment. Generate the three release worlds
from the current checkout with seed 7. Generating the two plugin-dependent
worlds requires the repository plugin library. The audit processes then run
with plugin registration disabled. See the [native controller build](controllers.md)
for the plugin library used to prepare those fixtures.

```sh
export MUJOCO_PARITY_UPSTREAM=/tmp/mujoco-4.0.1
export MUJOCO_PARITY_RELEASE=/tmp/mujoco-parity-release
export MUJOCO_PARITY_RESULTS=/tmp/mujoco-parity-results.tsv
export MUJOCO_CORE_LIBRARY="$PWD/.venv/lib/python3.14/site-packages/mujoco/libmujoco.so.4.0.1"
unset MUJOCO_CORE_PLUGINS

git clone --branch 4.0.1 --depth 1 --filter=blob:none --sparse \
  https://github.com/google-deepmind/mujoco.git "$MUJOCO_PARITY_UPSTREAM"
git -C "$MUJOCO_PARITY_UPSTREAM" sparse-checkout set model

.venv/bin/python - <<'PY'
import os
from pathlib import Path

import mujoco
from mujoco_world import AssetRepository

assert mujoco.__version__ == "4.0.1"
root = Path(os.environ["MUJOCO_PARITY_RELEASE"])
root.mkdir(parents=True, exist_ok=True)
mujoco.mj_loadPluginLibrary(str(Path("build/plugins/libmujoco_world_plugins.so").resolve()))
repo = AssetRepository.discover()
for name, entry in (
    ("stock", "@examples/world"),
    ("controllers", "@examples/controllers"),
    ("pusht", "@pusht/pusht"),
):
    repo.load(entry).compile(seed=7).write(root / name)
PY

cargo test --locked --release -p mujoco-core --features native-bindings \
  --lib parity_audit::audit_corpus -- --ignored --nocapture
```

Set `MUJOCO_PARITY_FILTER` to a case path substring (for example,
`repro/box_margin.xml` or `upstream/flex/bag.xml`) to reproduce one row.
`MUJOCO_PARITY_STRICT=1` makes the unit test fail after writing a report
containing any failure. It is opt-in while this report is a baseline.

## What each row measures

The Rust and C backends load the same source bytes and paths. Both emit an
MJB, and each backend loads the other backend's MJB in a fresh working directory
with an empty asset map. The metadata check compares model dimensions, named object
counts and name order, and selected asset and state dimensions. A source
failure can still leave the native-to-Rust MJB path runnable.

Each simulation path starts at default reset and is compared against the native
source model. The test samples after reset and forward and after steps 1, 10
and 100. Starting at the first step, scalar controls alternate between
`0.04` and `-0.04` by index. The test compares time, positions, velocities,
activations, plastic state, accelerations, sensor outputs, and actuator forces.
Finite values must satisfy `abs(a - b) <= 1e-7 + 1e-6 * max(abs(a), abs(b))`.
A trajectory reports the first checkpoint and first field that differ. A
subprocess limits each case to 60 seconds and lets the remaining corpus
continue after a fatal failure.

## Reduced Phase 1 regressions

| Subsystem | Reproduction under `repro/` | Native behavior and acceptance test |
| --- | --- | --- |
| MJCF section merging | `compiler_include.xml`, `statistic_include.xml`, `option_include.xml`, `default_sections.xml` | The hinge is limited to `[-1, 1]` radians. The statistic has center `[1, 2, 3]` and extent `2`. The option keeps gravity `[0, 0, -3]` and timestep `0.005`. The repeated default blocks yield geoms of radius `0.1` and `0.2` with sliding friction `1` and `0.1`. Compile all four sources in Rust and assert the values in both emitted MJBs. |
| Actuator shortcuts | `position_dampratio.xml` | The slide servo compiles with a velocity coefficient of `-69.2820323` for `kp=600`, damping ratio 1 and effective mass 2. Match the compiled coefficient and all four trajectory checkpoints. |
| Interpolated flex source | `interpolated_mesh.xml` | Native accepts `dof="trilinear"` with `elastic2d="none"` from an external OBJ. It produces 24 position coordinates and four flex vertices. Load the source in Rust, match those dimensions and the trajectories, and rerun the bunny family. |
| Exact-margin box contact | `box_margin.xml` | Native produces four contacts at distance `0.125` after reset. Assert the count and distance for the Rust source and native-MJB import, then compare the trajectories. |
| Sloped heightfield contact | `sloped_heightfield.xml` | Native reports reset `qacc[0] = -1.107538715788` with legacy CCD, compared with Rust's `-1.107576485787`. Assert the acceleration within the audit tolerance and compare the contact sensor outputs and trajectories. |

For unreduced failures, the fixture path and first failing field in the TSV
are the reproduction. A trajectory discrepancy by itself does not isolate a
solver or collision bug. The C run of the Rust-exported MJB is useful evidence
for localization. If it also diverges, compare upstream and Rust-compiled
model data before changing the Rust solver.

## Remaining work

- [x] Fix MJCF section merging, position-servo `dampratio`, interpolated surface
  compilation, and the reduced box and heightfield contact regressions.
- [x] Match the native trajectories of the Rust exports for
  `humanoid/22_humanoids.xml` and `plastic/foil.xml`, and eliminate the
  native narrowphase arena failure in `flex/bunny_shell.xml`.
- [ ] Match MuJoCo's discrete effective-metric solve on
  `flex/bunny_multicell.xml` and `flex/bunny_quadratic.xml`. Both native
  trajectories pass when given the Rust-exported MJB. Rust still diverges at
  reset even with the native MJB. Compare the preconditioner and iteration
  trace at checkpoint 0, then require both Rust paths to pass through step 100.
- [ ] Resolve the remaining contact and constraint differences. Use
  `welcome/welcome.xml` for the reset acceleration discrepancy and
  `flex/bunny_shell.xml` for the step-100 trajectory difference. Compare
  constraint rows, contact manifolds, and forces at the first divergent
  checkpoint before changing the solver.
- [ ] Compare the compiled flex state for `plastic/roller.xml` and
  `plastic/torsion.xml`. In both models the native runtime also diverges
  after loading Rust's MJB, so validate exported constitutive parameters and
  plastic state alongside the Rust stepping path.
- [ ] Finish cases that exceed the runner deadline. Identify the stalled stage,
  then profile or reduce the corresponding fixture. Capture a result at each
  checkpoint. The deadline is an audit limit, so a timeout alone leaves parity
  undetermined.
- [ ] Run the full corpus again after each stage is repaired. Use strict mode
  once the in-scope rows are resolved. Continue checking the crate-root API with
  both feature configurations, and keep the native and Rust unit suites and
  static WASM build green.
