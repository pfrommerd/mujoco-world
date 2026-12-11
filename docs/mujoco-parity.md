# MuJoCo 4.0.1 parity audit

The reference uses the official double-precision MuJoCo 4.0.1 C library
and the release's `model/` tree. [Pinned upstream source](https://github.com/google-deepmind/mujoco/tree/4ed093a9f06b170bd1564942fa37e1bb907d93e3/model)

Each row identifies the first failed stage and records independent outcomes
for both MJB paths. A dash means that stage did not run.
[Fixture manifest](../crates/mujoco-core/tests/fixtures/parity/manifest.tsv) ·
[Phase 1 results](mujoco-parity-results.tsv) ·
[Phase 2 results](mujoco-parity-phase2-results.tsv) ·
[Latest full audit](mujoco-parity-followup-results.tsv) ·
[Repository parity results](mujoco-repository-parity-results.tsv)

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

## Follow-up audit

| First outcome | Upstream models | Repository worlds | Reduced fixtures |
| --- | ---: | ---: | ---: |
| Passed all stages | 50 | 6 | 10 |
| Trajectory mismatch | 22 | 8 | 0 |
| Runner deadline reached before a discrepancy was recorded | 17 | 0 | 0 |
| External plugin excluded | 12 | 0 | 0 |

The follow-up audit passes all five `flex/bunny*.xml` fixtures through
step 100 in all three trajectory paths. The discrete smooth solve for
interpolated flexes uses the flex stiffness diagonal on standalone
translation triples, matching the native Newton preconditioner. Contact
reduction includes interpolated flexes and starts from the deepest contact.
The regular core unit suite also checks the folded CG constraint
preconditioner at a fixed iteration budget. The audit covers
`bunny_multicell.xml`, `bunny_quadratic.xml` and
`bunny_shell.xml` along with `bunny.xml` and `bunny_with_uv.xml`.

The capsule-to-mesh narrowphase now queries the capsule segment first.
For shallow penetration it uses the mesh vertices from the distance
simplex to find a clipping face, then expands by the capsule radius.
The paired contact test covers a tilted capsule that crosses a mesh face
near its corner. In `welcome/welcome.xml` this restores six missing
contacts at reset. Both backends report 28 contacts. The native-MJB
trajectory still differs at reset, including deep capsule-to-mesh
witnesses around the feet.

The mesh narrowphase recovers opposing clipping faces when the penetration
direction is oblique. It chooses the most opposed eligible pair of faces
incident to the witnesses. At a vertex it visits incident edges in compiled
polygon order. It compares vertex positions so duplicated render vertices
do not hide the corresponding hull edge. A witness inside an edge identifies
that edge for the face-angle check. If the edge fails the check, the manifold
retains the single penetration contact. This resolved the second-step
disagreement on Panda's link 5/hand contact and recovered the second
milk-carton contact on step 55 of Robomimic Can.

Rust now computes compiled frame selectors for MJCF geoms and sites,
preserves them in MJBs, and uses them to resolve world poses. Robomimic
Can's compiled geom uses its body's inertial frame. Resolving that frame
recovers the floor contact points and reset acceleration on the native
MJB path. The face-pair change also resolves the step 6 difference between
the robot's link 5 and link 7 in Robomimic Can and Lift.

## Repository world playback

The live compiler emitted hermetic MJBs for the three example worlds, PushT,
the four indoor entry points, RoboCasa, Franka Kitchen, and the four Robomimic
tasks with their default inputs. All 14 loaded in Rust with an empty asset map
and advanced two finite steps. RoboCasa and all four Robomimic MJBs use
elliptic cones. This is a playback smoke check for the repository worlds.
The pinned corpus above measures numerical parity against native MuJoCo.

The repository parity audit registers `libmujoco_world_plugins` in
the native worker. All 14 repository worlds compile on both engines and load
each other's hermetic MJB. Controllers, PushT, Stock, Indoor Catalog, Indoor
Robot Smoke, and Indoor Smoke also match native simulation through step 100.

The table gives the first failing checkpoint for the remaining worlds.

| World | Rust from source | Rust from native MJB | Native from Rust MJB |
| --- | ---: | ---: | ---: |
| Panda | 0 | Pass through 100 | 0 |
| Franka Kitchen | 0 | Pass through 100 | 0 |
| RoboCasa | 0 | 100 | 0 |
| Indoor | 100 | 100 | 100 |
| Robomimic Can | 0 | Pass through 100 | 0 |
| Robomimic Lift | 0 | Pass through 100 | 0 |
| Robomimic Tool Hang | 0 | 0 | 0 |
| Robomimic Transport | 0 | 0 | 0 |

In Panda and Robomimic, native contact accelerations
differ between the native source and the Rust-exported MJB. The actuator
forces agree at reset, and disabling contacts in the native comparison
makes their accelerations agree. Rust matches the polygon vertex sets of
the Panda link 5, link 7, and gripper collision meshes using upstream's
rounded normal-angle bins. Substituting the native polygon order and the
starting vertex of each polygon in the Rust-exported MJB recovered native
Panda's reset acceleration in the C runtime. Matching the hull compiler's
polygon order and starting vertices remains open.
[Repository parity results](mujoco-repository-parity-results.tsv)

To repeat the core unit check with a directory of response payloads, run
`repository_mjbs_load_and_step` with both backend features enabled and
`MUJOCO_PARITY_WORLD_BUNDLES` set to that directory. The test uses the same
Rust MJB entry point as the viewer.

## Run the audit

Use an official MuJoCo 4.0.1 shared library, a clean checkout of the pinned
source, and the project Python environment. Generate the repository worlds from
the live compiler with default inputs. Native workers for the repository
worlds register the repository plugin library. The upstream workers run with
plugin registration disabled. [Native controller build](controllers.md)

```sh
export MUJOCO_PARITY_UPSTREAM=/tmp/mujoco-4.0.1
export MUJOCO_PARITY_RELEASE=/tmp/mujoco-parity-release
export MUJOCO_PARITY_RESULTS=/tmp/mujoco-parity-results.tsv
export MUJOCO_CORE_LIBRARY="$PWD/.venv/lib/python3.14/site-packages/mujoco/libmujoco.so.4.0.1"
export MUJOCO_CORE_PLUGINS="$PWD/build/plugins/libmujoco_world_plugins.so"

git clone --branch 4.0.1 --depth 1 --filter=blob:none --sparse \
  https://github.com/google-deepmind/mujoco.git "$MUJOCO_PARITY_UPSTREAM"
git -C "$MUJOCO_PARITY_UPSTREAM" sparse-checkout set model

.venv/bin/python - <<'PY'
import os
from pathlib import Path

from mujoco_world_web import _native

root = Path(os.environ["MUJOCO_PARITY_RELEASE"])
root.mkdir(parents=True, exist_ok=True)
repo = _native.SourceRepository(Path.cwd())
for name, entry in (
    ("stock", "@examples/world"),
    ("controllers", "@examples/controllers"),
    ("pusht", "@pusht/pusht"),
    ("panda", "@examples/panda"),
    ("indoor-catalog", "@indoor/catalog"),
    ("indoor-robot-smoke", "@indoor/robot_smoke"),
    ("indoor-smoke", "@indoor/smoke"),
    ("indoor", "@indoor/indoor"),
    ("kitchen", "@frankakitchen/kitchen"),
    ("robocasa", "@robocasa/robocasa"),
    ("robomimic-can", "@robomimic/can"),
    ("robomimic-lift", "@robomimic/lift"),
    ("robomimic-tool-hang", "@robomimic/tool_hang"),
    ("robomimic-transport", "@robomimic/transport"),
):
    xml, assets, _ = repo.compile(entry)
    world = root / name
    world.mkdir(exist_ok=True)
    (world / "model.xml").write_text(xml)
    for relative, data in assets.items():
        path = world / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
PY

cargo test --locked --release -p mujoco-core --features native-bindings \
  --lib parity_audit::audit_corpus -- --ignored --nocapture
```

Set `MUJOCO_PARITY_FILTER` to a case path substring (for example,
`repro/box_margin.xml` or `upstream/flex/bag.xml`) to reproduce one row.
`release/` runs all repository worlds.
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
- [x] Match the effective-metric preconditioner and plane contact reduction
  on the bunny fixtures through step 100 in both backends and MJB directions.
- [ ] Match deep foot-to-mesh contact witnesses and constraint forces in
  `welcome/welcome.xml`.
- [ ] Match hull polygon order and polygon starting vertices emitted by the
  Rust compiler for Panda, Franka Kitchen, RoboCasa, and the Robomimic tasks.
  Compare native trajectories from each compiler's MJB before changing the
  Rust runtime.
- [ ] Match the remaining native-MJB trajectories. Trace the first RoboCasa
  divergence after step 10. Compare Tool Hang's object constraint rows and
  Transport's opposing bin wall contacts at reset.
- [ ] Trace the full Indoor scene from its last matching checkpoint to the
  first divergent contact or constraint force. The audit first reports
  a difference at step 100.
- [ ] Match the exported principal inertias, inertial orientations, and
  reference body and DOF inverse weights for `plastic/roller.xml` and
  `plastic/torsion.xml`. The exported flex stiffness, damping, and yield
  arrays match exactly. Substituting the four native inertia and
  inverse-weight arrays in the Rust MJB made both native replays match
  through their previously failing checkpoints. Rust stepping still
  needs to match the constraint iterations.
- [ ] Finish cases that exceed the runner deadline. Identify the stalled stage,
  then profile or reduce the corresponding fixture. Capture a result at each
  checkpoint. The deadline is an audit limit, so a timeout alone leaves parity
  undetermined.
- [ ] Run the full corpus again after each stage is repaired. Use strict mode
  once the in-scope rows are resolved. Continue checking the crate-root API with
  both feature configurations and keep the native and Rust unit suites green.
