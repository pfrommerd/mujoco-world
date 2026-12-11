# MuJoCo 4.0.1 parity audit

The compliance target covers the simulation, model loading and data access
features that downstream consumers use through `mujoco-core`. Model editing
and rendering are outside this scope. Numerical differences are acceptable
when the feature behaves as intended.
Plugin parity covers MuJoCo's built-in plugins and the `mujoco_world`
controllers. Third-party simulation plugin registration is outside scope.

Core retains compiled camera, light, texture and skin data for model I/O and
queries. The web viewer enables the core's optional `viewer-metadata` feature
to read compiled visual assets and light transforms. The viewer owns camera
projection, shadow transforms, capsule tessellation, texture upload conversion,
tendon curve sampling, skin deformation and GPU rendering.

The reference uses the official double-precision MuJoCo 4.0.1 C library
and the release's `model/` tree. [Pinned upstream source](https://github.com/google-deepmind/mujoco/tree/4ed093a9f06b170bd1564942fa37e1bb907d93e3/model)

## Latest feature verification

The latest combined Rust and native suite passed 710 tests with six
ignored. A fresh run of the separately enabled compiled-layout audit passed 127 source
models. It checks compiled layout, finite stepping, inverse dynamics, and
native-to-Rust and Rust-to-native MJB transfer. These checks use the
pure Rust engine for the Rust side of each comparison.

The default pure Rust suite passed 348 tests with the native library
environment variable unset. All 84 world-compiler MJB fixtures loaded and
advanced two finite steps in that engine. The downstream web library passed
nine tests, the downstream task model passed six tests, and the core
WebAssembly build check passed.

| In-scope capability | Differential evidence |
| --- | --- |
| Model compilation and binary model transfer | [Compiled model corpus](../crates/mujoco-core/src/parity_audit.rs#L89) covers upstream models, release examples, and reduced fixtures. |
| Model options and stepping | [Option switches](../crates/mujoco-core/src/parity_audit.rs#L5924) and [integrators and solvers](../crates/mujoco-core/src/parity_audit.rs#L5271) cover the compiled switches and ordinary and split stepping. [IPC split stepping](../crates/mujoco-core/src/parity_audit.rs#L5187) covers CG and Newton. |
| Sensors and actuators | The [sensor catalog](../crates/mujoco-core/src/parity_audit.rs#L5829) runs through all evaluation stages. The [actuator catalog](../crates/mujoco-core/src/parity_audit.rs#L5585) checks compiled layout, both MJB paths, forward actuation, and stepping. |
| Checkpoints and keyframes | The [cross-engine checkpoint test](../crates/mujoco-core/src/simulation.rs#L3936) checks all 32,768 state masks, subset extraction, and resumed stepping. The [plugin state fixture](../crates/mujoco-core/src/simulation/name_tests.rs#L131) repeats the plugin-bearing masks with populated controller state. |
| Built-in plugins and repository controllers | The upstream model corpus exercises released built-in plugin fixtures. [Repository controller tests](../crates/mujoco-core/src/parity_audit.rs#L6379) compare forces and exercise both MJB paths. |
| Collision and support queries | The [rigid contact capacity catalog](../crates/mujoco-core/src/parity_audit.rs#L5421) covers all rigid geom type pairs. Focused tests cover [convex distance](../crates/mujoco-core/src/parity_audit.rs#L5362), [ray filters](../crates/mujoco-core/src/parity_audit.rs#L6788), [point Jacobians](../crates/mujoco-core/src/parity_audit.rs#L6878), and [inverse dynamics](../crates/mujoco-core/src/parity_audit.rs#L7050). |

The [staged-force fixture](../crates/mujoco-core/src/parity_audit.rs#L6925)
passes under Euler and discrete integration. It checks repeated standalone
force updates and verifies that a composite forward evaluation prepares the
rows for a subsequent constraint solve.

The [mixed-geometry ray fixture](../crates/mujoco-core/src/simulation/query_tests.rs#L56)
compares hit IDs, distances and normals for a single batch of non-unit rays
against sphere, capsule, ellipsoid, cylinder, box and mesh geoms. It also
checks native single-ray and batch agreement for the same hits.
The [deformed flex ray comparison](../crates/mujoco-core/src/flex_ray.rs#L120)
covers moving 1D strands, 2D sheets, and 3D grids, including trilinear and
quadratic grids. It checks vertex IDs, distances, and normals from MJCF and
both MJB transfer paths.

The [articulated Jacobian test](../crates/mujoco-core/src/simulation/jacobian.rs#L320)
covers body, center-of-mass, geom, site, point-axis and time-derivative
queries, plus subtree momentum and force projection. It also verifies that
the site Jacobian maps generalized velocities to the world-space velocity
reported for a site on a rotated fixed child of a moving body.

The [transition callback comparison](../crates/mujoco-core/src/simulation/transition.rs#L380)
verifies that Rust reuses the same position and velocity sensor readings
as MuJoCo during finite differences. Rust still rebuilds the dynamics for
each sample. The derivative matrix comparisons and caller-state checks
also pass for the covered models.

The [upstream plugin lifecycle audit](../crates/mujoco-core/src/parity_audit.rs#L6302)
passed all 11 released plugin models. It covered all five SDF plugin shapes,
PID actuation and the touch-grid sensor. Each fixture checked initial plugin
state, stepping, reset and cross-engine checkpoint resume on both MJB paths.
The [attached-plugin fixture](../crates/mujoco-core/src/parity_audit.rs#L5711)
also verifies compilation and stepping for inline and named PID plugins
that inherit actuator defaults from their attached child model.
An [attached SDF and touch-grid fixture](../crates/mujoco-core/src/parity_audit.rs#L5769)
checks named SDF instances on geoms and mesh assets, inline plugin sensors,
and their ray and sensor outputs after MJB transfer in both directions.

The staged-dynamics verification item now passes. The [elastic sheet contact
fixture](../crates/mujoco-core/src/simulation/force_tests.rs#L619) reuses
forward and inverse stages under Euler and discrete integration. The
[sleep/wake fixture](../crates/mujoco-core/src/simulation/islands.rs#L99)
checks both reused paths before and after a position edit wakes a tree.
All three items on the follow-up checklist have passing coverage.

The historical reports below include the former plugin policy and strict
numerical trajectory checks.

Each row identifies the first failed stage and records independent outcomes
for both MJB paths. A dash means that stage did not run.
[Fixture manifest](../crates/mujoco-core/tests/fixtures/parity/manifest.tsv) ·
[Phase 1 results](mujoco-parity-results.tsv) ·
[Phase 2 results](mujoco-parity-phase2-results.tsv) ·
[Follow-up audit](mujoco-parity-followup-results.tsv) ·
[Earlier narrowphase audit](mujoco-parity-narrowphase-results.tsv) ·
[Previous full audit](mujoco-parity-latest-results.tsv) ·
[Pure Rust hull audit](mujoco-parity-rust-hulls.tsv) ·
[Flex/body candidate audit](mujoco-parity-flex-body-results.tsv) ·
[Repository parity results](mujoco-repository-parity-results.tsv)

## Feature inventory

The first counted section is MJCF simulation option compilation. One item is
one attribute of `<option>` or its `<flag>` child in the pinned
[upstream schema](https://github.com/google-deepmind/mujoco/blob/4ed093a9f06b170bd1564942fa37e1bb907d93e3/src/xml/mjcf.schema).
The [option comparison](../crates/mujoco-core/src/parity_audit.rs) checks
native and Rust compiled values from MJCF and after MJB transfer in both
directions.

| Upstream schema entries | Verified for compilation | Confirmed missing | Pending compilation checks |
| --- | ---: | ---: | ---: |
| `option` floating-point scalars and vectors | 16 | 0 | 0 |
| `option` integer scalars | 6 | 0 | 0 |
| `option` enumerations, every declared value | 4 | 0 | 0 |
| `option.actuatorgroupdisable`, including repeated sections | 1 | 0 | 0 |
| `flag` attributes, both values per attribute | 28 | 0 | 0 |
| **Total for option compilation** | **55** | **0** | **0** |

### Runtime effects of simulation flags

Each verified flag below has a differential test that exercises its runtime
effect with both settings. This inventory counts the flag once across models
and file formats.

| Flags with paired runtime coverage | Evidence |
| --- | --- |
| `sensor` | [Position, velocity and force sensor outputs](../crates/mujoco-core/src/parity_audit.rs#L5924) |
| `autoreset` | [Invalid state and warning behavior](../crates/mujoco-core/src/simulation.rs#L8920) |
| `diagexact` | [Constraint diagonals](../crates/mujoco-core/src/simulation.rs#L9683) |
| `override` | [Implicit and explicit contact overrides](../crates/mujoco-core/src/simulation.rs#L9804) |
| `refsafe` | [Joint limit reference safety](../crates/mujoco-core/src/simulation.rs#L9893) |
| `actuation`, `clampctrl` | [Actuation and control limits](../crates/mujoco-core/src/simulation.rs#L9944) |
| `spring`, `damper`, `eulerdamp` | [Passive forces and damping during stepping](../crates/mujoco-core/src/simulation.rs#L10111) |
| `constraint`, `frictionloss`, `limit` | [Constraint forces and accelerations](../crates/mujoco-core/src/simulation.rs#L11326) |
| `speculative` | [Fast motion through a barrier](../crates/mujoco-core/src/dynamics/speculative.rs#L686) |
| `midphase` | [Contact ordering](../crates/mujoco-core/src/parity_audit.rs#L6744) |
| `nativeccd`, `multiccd` | [Contact counts for rigid geom pairings](../crates/mujoco-core/src/parity_audit.rs#L5421) |

**17 of 28 flags have recorded paired runtime coverage.** Evidence for 11
flags still needs review for this inventory: `equality`, `contact`,
`gravity`, `warmstart`, `filterparent`, `island`, `energy`, `fwdinv`,
`invdiscrete`, `sleep`, and `ipc`. Some already have focused tests.
The rest of the schema, runtime operations, and downstream data access still
need an inventory before a project-wide missing-feature total can be computed.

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

The 12 upstream corpus exclusions use upstream plugins such as SDF shapes,
PID actuators, and touch-grid sensors. They are outside this repository's
defined builtin set (`mujoco_world.osc`, `mujoco_world.parallel_gripper`, and
`mujoco_world.kinematic_position`) and are expected to be rejected by both
backends under the selected extension policy. Repository plugin parity is
audited separately with native registry loading, both MJB directions,
simulation, plugin state, reset, and controller force comparisons.

## Phase 2

Rust now handles repeated MJCF sections in authored order, including sections
expanded from includes and attached models. It also accepts negative plane
display extents, compiles damping ratios for position and integrated-velocity
actuators, and computes finite-cell occupancy and mass for interpolated flex
surfaces. The contact fixes cover exact-margin box faces and normal correction
for legacy CCD against heightfields.

Explicit `deformable/flex` elements and expanded `flexcomp` elements use
the same interpolation path. The `node` attribute names the bodies and
`nodecoord` supplies optional offsets in their local frames. The default
grid has one cell per axis. Tests move a node and check the resulting
vertex position for both trilinear and quadratic interpolation.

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
incident to the GJK/EPA support vertices, falling back to faces incident to
the witnesses when the support simplex does not identify a polygon. At a vertex it visits incident edges in compiled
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

Earlier phase-order work builds mesh hull topology and rounded-normal polygon
groups before reference pose, anisotropic scale, and attached-model transforms.
The paired roof regression verifies oriented facet boundaries and polygon
vertex sets at unit, positive anisotropic, and reflected anisotropic scales.
The optional `native-qhull` build also checks exact triangle order. At that
point, the focused Panda and Kitchen audits still reported
metadata differences; the later libc++-compatible ordering fix described below
removed those differences and restored their 100-step trajectories. The Gothic
trajectory mismatch remains.

A focused `arch/gothic.xml` trace compares the engines before the second step,
while their qpos differs by only `2.9e-15` and qvel by `8.4e-13`. The direct
mesh-pair 3/4 distance witness agrees to about `2e-15`. Its contact mismatch
was caused by a porting error in the `hull4` index-repair order: Rust repaired
the indices after advancing the outer index, unlike MuJoCo's loop. Matching
the upstream order makes the pair's four contacts agree within about `1e-15`
and removes its large qacc error. A focused unit regression now locks that
near-tie case.

The next contact mismatch is mesh pair 5/6 (and pair 6/7). At the same
pre-second-step state, the 5/6 raw distance witness still agrees closely, but
the clipped contact points differ: native retains four polygon corners while
Rust repeats one front corner. This leaves a `0.91` difference in qacc[21].
With the hull4 loop-order fix, Gothic's Rust source trajectory still first
fails at checkpoint 10 (`qpos[0]` native `-7.345e-6`, Rust `-4.039e-6`). The
native and Rust MJBs contain identical mesh support graphs and all 27 support
extrema per mesh, so this mismatch is not caused by graph or seed ordering. At
the same state, upstream EPA selects support indices `[5, 1, 3]` while Rust
selects `[7, 1, 3]`; the resulting face normal differs by only about
`3.3e-9` in its x component, but that is enough to change the near-tied
four-corner selection. A direct upstream CCD trace with the production limit
of four contacts confirms the native manifold uses corners `[0, 2, 3, 5]`.
The unresolved parity issue is the sensitivity of the pure-Rust EPA support
sequence to tiny arithmetic differences before polygon clipping. Applying
`mjMINEPATOL` to discrete EPA pairs did not resolve this case. Rotating every
clipped polygon to the nearest incident-face vertex also made reset
acceleration worse by `2.9e-3` and remains reverted.

The mesh support path now spells out MuJoCo's componentwise `dot3f`,
`mulMatTVec3`, and `localToGlobal` operations in the same order. Rust's GJK
subdistance path now also follows upstream's line and plane projections and
fixed simplex-face tie order. Qpos0 reference DOF weights now use the same
sparse LDL solve as MuJoCo; accumulating each body's three-axis mean after the
sum also preserves the native rounding. A differential MJB test checks
`body_invweight0`, `dof_M0`, and `dof_invweight0` exactly. Sphere-box witnesses
now follow `mjraw_SphereBox`'s matrix and point update order. At an earlier
full-corpus snapshot, 95 cases passed all stages, 12 upstream-plugin cases
were rejected as expected by policy, 19 trajectories diverged, and no cases
timed out at a 300-second limit. That run resolved three prior timeouts:
`humanoid/100_humanoids.xml`
passes every stage; `flex/bag.xml`, `flex/bag_hoop.xml`, `plastic/clay.xml`, and
`robocasa/model.xml` complete and expose trajectory mismatches already present
in their Rust source trajectories. The indoor world now passes all
stages, and Gothic's Rust MJB trajectory now passes through step 100; its source
and Rust-MJB-to-native paths still diverge. A synchronized step-1 trace shows
native and Rust GJK
retain the same four support-index pairs (`[1, 7, 3, 7]` and `[2, 5, 4, 0]`),
while their transformed support coordinates differ by a few `1e-15`. EPA
amplifies that roundoff into different final support faces at mesh pair 5/6.
The reset trace also separates the solver passes: native's three recorded
iterations per island are one Newton update followed by two NoSlip sweeps, and
Rust now records the same three passes. The improvement sequences agree within
`4.1e-13`. The audit previously reconstructed Rust constraint forces from
acceleration after NoSlip, which made the comparison invalid; it now reads the
stored solver forces, which agree within `2.5e-10` in this trace. A temporary
Gothic model with NoSlip disabled reduces reset `qacc` error from `1.04e-10` to
`1.5e-12`, isolating the remaining drift to the NoSlip result. The generalized
constraint force `Jᵀf` differs by up to `6.53e-10`, and the mass matrix differs
by `2.49e-14`. The Rust NoSlip path now follows MuJoCo's explicit QCQP2,
cofactor QCQP3, and generic Cholesky QCQP solvers for elliptic contacts with
two through five tangential directions. The QCQP3 helper is compared directly
with the pinned library's exported `mju_QCQP3`; the existing sliding, spinning,
and rolling differential fixture exercises contact dimensions 3, 4, and 6
against both engines. The NoSlip pass also now zeros tangential force when the
normal force is below MuJoCo's `mjMINVAL`. A focused audit of
`cards/house_of_cards.xml` now passes all stages and all three 100-step
trajectory paths; its earlier source and native-MJB trajectories failed at
reset. The arch/Roman step-10 mismatch remains. A new direct differential test
compares the Rust QCQP2 helper against `mju_QCQP2` for interior, active,
anisotropic, and near-singular cases; all four agree within `2e-14`. This rules
out the standalone 2D QCQP kernel for those cases, but not the contact-specific
inputs or the NoSlip setup. A row-selective trace now compares the helper
against `mju_QCQP2` using Roman's actual reset contact inputs; the returned
force and active flag match exactly. The reset Newton traces show both engines
take two updates on each island, with matching line-search evaluation counts
and improvement values within `1.1e-14`. Their terminal scaled gradient norms
are both below tolerance. The pre-NoSlip force gap therefore remains in the
roundoff of Newton assembly or its solve, rather than iteration count,
line-search branching, or the standalone QCQP kernel. With NoSlip
disabled to expose the preceding primal solve, Roman's contact row 253 force
is `0.9703937626345448` in native and `0.9703937626480811` in Rust. The
approximately `1.35e-11` input difference precedes the QCQP; the subsequent
NoSlip result differs by `2.13e-10`. Test-only traces now compare the complete dense
Delassus matrix and `efc_b` between both engines at the reset solve. On Roman,
their largest differences are `3.0e-15` and `2.1e-15`, respectively, while the
largest stored constraint-force difference after the primal and NoSlip passes
is `1.74e-10`. The gross trajectory divergence starts by checkpoint 2. A
separate `roman_noslip0.xml` run disables NoSlip and initially reported a
`1.58e-10` force gap on elliptic contact row 139, while reset acceleration
differed by only `1.60e-14`. The Rust primal-force recovery now uses each
compiled Jacobian row's nonzero columns and MuJoCo's four-lane sparse dot
reduction, as does the NoSlip RHS. This lowered the no-NoSlip maximum force gap
to `1.09e-10`; the largest mismatch moved to elliptic contact row 115. The
force recovery now also applies MuJoCo's direct elliptic cone force mapping,
separate from the potential gradient used by Newton. On the worst row 115, the
native and Rust residuals differ by `2.31e-15`, which explains the remaining
`1.09e-10` force gap at `D = 8.16e4`; the explicit force mapping did not reduce
that input-driven gap. The maximum residual difference across all rows is
`3.66e-15`. Decomposing row 115's residual shows that substituting Rust's
acceleration into the native Jacobian accounts for `1.33e-15` of the change;
substituting Rust's Jacobian with native acceleration accounts for
`2.22e-16`. Most of the residual gap therefore comes from the Newton solution,
not the compiled Jacobian. The reset NoSlip trace confirms Rust's Delassus rows
have the same nonzero column ranges as upstream's `efc_AR` CSR rows. Rust's
NoSlip products use the corresponding four-lane sparse reduction, with a unit
regression against the shared MuJoCo reduction helper. This did not remove
Roman's trajectory divergence: reset qacc and the row-253 force gap remain
about `1.93e-11` and `2.13e-10`, respectively. The structural CSR mismatch
is ruled out; the remaining NoSlip force difference needs a comparison of the
contact-specific QCQP inputs and solve. An explicit scalar rewrite of the
elliptic optimization gradient caused the rectangular-rod differential
fixture to exceed its native acceleration tolerance, so that rewrite was
reverted.

After changing `Jᵀf` to MuJoCo's compiled-row accumulation order, the focused
Roman trace still shows a small reset qacc difference (`7.46e-11` at DOF 130)
and the full-corpus case still diverges at step 2. A synchronized
`mju_QCQP2` trace on the affected NoSlip block (rows 252–254) confirms that
the native helper returns the same active flag and tangential solution as
Rust for Rust's assembled matrix, residual, friction, and normal radius. The
normal input force to that QCQP already differs by about `1.29e-11` between
the primal solves. This rules out the QCQP2 kernel as the source of the
remaining Roman discrepancy; the next target is the Newton primal solve's
roundoff before NoSlip.

For a temporary Roman reproduction with `iterations="1"` and
`noslip_iterations="0"`, the first accepted Newton update is now compared
directly with the Rust direction using the shared warmstart base. The projected
native and Rust step lengths are `1.0001186860708244` and
`1.0001186860708395`; their accepted updates differ by at most `9.01e-13`,
and the native update's residual from the Rust direction is `9.22e-13`. The
resulting max qacc difference is `4.72e-12`. This locates the remaining reset
error in the Newton direction, rather than a different line-search branch or
NoSlip. The next comparison needs to separate the Newton gradient from its
Hessian factor/solve on this model.

A direct native differential test over 258 input lengths now confirms that the
Rust four-lane dot reduction matches upstream `mju_dot` bit-for-bit, including
scalar tails and cancellation-heavy inputs. This rules out the standalone dot
kernel. Rust's Newton gradient assembly now mirrors upstream's operation order:
accumulate negative constraint-force contributions into the generalized-force
buffer, then compute `Ma - qfrc_smooth - qfrc_constraint`. Elliptic cone
gradient components are accumulated row by row instead of as one block dot.
The scalar-contact Newton Hessian probe matches native `M + JᵀDJ` bit-for-bit
for a one-DOF fixture. A new elliptic-cone probe also matches MuJoCo's local
contact Hessian bit-for-bit. Rust now folds each cone block by Cholesky
factoring the local Hessian, forming `LᵀJ`, and adding `(LᵀJ)ᵀ(LᵀJ)`, matching
the pinned solver's folded assembly order. The generalized scatter visits the
union of each contact block's sparse columns, matching the Jacobian support
without dense per-contact work. The audit at that revision had 95 full passes,
19 trajectory divergences, and no timeouts at a 300-second per-case limit; the
sparse scatter preserved the previous stage results. A focused
`plastic/torsion.xml` trajectory still diverges at checkpoint 10 in all three
paths. Its solver is conjugate gradient, not Newton: both backends run `[66, 51]`
iterations, but per-iteration improvement differs by up to `2.99e-6` in the
reset solve. The largest reset acceleration gap is `7.40e-9`, with smooth
acceleration within `8.89e-15`. The Newton Hessian-factor probe does not apply
to this model. A new reset comparison of Rust's discrete hierarchy LDL factor
against native `qH` found a maximum factor-entry difference of `8.89e-16`, so
the factor values themselves are not the main source of the trajectory gap.
The remaining torsion gap is in the island preconditioner solve, CG direction,
or line-search arithmetic rather than Newton factorization. The pinned solver
source clarifies this path: island CG uses the gathered sparse `qH` LDL factor
and, for covered flex triples, replaces the corresponding result with the
folded per-DOF inverse diagonal. Rust now applies this split for discrete CG:
it builds the backbone factor, zeros covered flex-triple entries in the RHS,
solves with sparse LDL, then restores those entries using their folded
diagonal. A direct kernel test compares the Rust LDL back-substitution helper
with MuJoCo's exported `mj_solveLD` on a branching sparse factor and three
right-hand sides; results match bit-for-bit.

Follow-up instrumentation on `plastic/torsion.xml` reconstructs the upstream
backbone solve plus its covered flex diagonal treatment. The new Rust
preconditioner matches that reconstruction within `2.78e-17` on the first
island and exactly on the second; the reconstructed sparse factor differs from
native `qH` by at most `8.89e-16`. The full torsion audit still fails at
checkpoint 10 (`qvel[0]` differs by `8.31e-7`), and reset `qacc` differs by at
most `1.11e-7`. This fixes the identified preconditioner mapping, but the
reconstruction still does not invoke private `mj_effPrecIsland` directly. The
remaining trajectory gap is in the later CG operator, search-direction,
line-search, or accumulation steps; parity remains incomplete.

An earlier forced-state trace copied native qpos, qvel, activation, and
plastic state into Rust immediately before torsion's second step, then
recomputed both forward passes. At that identical input state, the mass
matrix, constraint Jacobian, constraint reference, constraint position and
velocity, bias force, applied force, and actuator force all agreed to
roundoff. Matching MuJoCo's iterative `mju_mat2Rot` implementation for
grid-flex corotation reduced the passive-force difference from `2.30e-7` to
`2.27e-13`. Smooth acceleration still differed by `4.06e-5`, and the
constraint solve ran `[32, 40]` iterations natively versus `[31, 38]` in Rust.
A trial reverse-order LDL factorization worsened the reset qacc gap from
`2.10e-2` to `3.02e-2` and was reverted. The later source comparison and
discrete preconditioner change above supersede that investigation stage.

To separate operator and solve errors, the forced-state audit now calls
MuJoCo 4.0.1's exported `mj_mulM` and `mj_effMulAdd` on the same vector as the
Rust effective-metric action. The resulting `(M+K)` products differ by at most
`5.64e-14`; the effective right-hand sides differ by `2.38e-13`. The native and
Rust smooth-solve residual norms are `9.67e-4` and `9.46e-4`, respectively.
Rust now performs the physical mass product in MuJoCo's sparse
diagonal/lower-triangle order, then adds the implicit metric contribution, as
upstream does in `mj_effSolve`. With the input state reset before torsion step
2, this reduced the smooth-acceleration gap from `4.06e-5` to `2.92e-5` and
the qacc gap from `2.10e-2` to `1.08e-2`. The 100-step torsion audit still fails
at checkpoint 10, and its qvel gap increased from `6.37e-7` to `8.24e-7`; this
local improvement has not yet improved the full trajectory.

A solver-stat trace narrows the first contact-solver divergence further. On the
Rust source trajectory's first solve, native and Rust report the same first CG
improvement (`5.08019938537885173e4`) and the same three line-search
evaluations. Their next CG improvement differs by about `2.33e-10`
(`6.97300259548898786e5` native, `6.97300259548898553e5` Rust); both report
three line-search evaluations. At that boundary the recorded gradients agree
to the printed precision. Later improvement differences grow to `2.99e-6`,
while iteration counts remain `[66, 51]` in both engines. This confirms the
trajectory error starts as a tiny primal line-search/objective arithmetic
difference and accumulates; it does not identify which individual line-search
operation first differs. The audit currently has no direct native trace for
the intermediate objective points, so the next comparison needs to expose
those point values or the accepted-step momentum/Jacobian updates.

A new kernel-level differential test exercises Rust's production sparse row
dot against upstream `mj_mulJacVec` on an eight-DOF contact Jacobian. It checks
each basis vector, a cancellation-sensitive vector, and 16 deterministic dense
vectors; all products match bit-for-bit. This rules out a simple sparse-Jacobian
reduction mismatch in that fixture, but does not yet explain the torsion CG
line-search difference or prove parity for its large flex rows.

Limiting the authored CG budget confirms the boundary: with `iterations="1"`,
the whole-model final acceleration differs by at most `4.55e-13` and the
first-island improvement is bit-identical. Raising the budget to two exposes the
`2.33e-10` improvement difference on the next iteration. The second island
already differs by `7.28e-12` on its first improvement, so comparisons must
retain per-island attribution rather than summarize only the largest island.
A regular differential unit test now exercises the Rust discrete-PCG `(M+K)`
product against MuJoCo's `mj_mulM` plus `mj_effMulAdd` on a sparse articulated
spring model and asserts that the stiffness contribution is active.

At the earlier recorded revision, the combined native-bindings and Rust-engine
library suite reported 292 passed, none failed, and 4 ignored. The latest
combined rerun reports 295 passed, none failed, and 4 ignored. The Rust-only
library suite reports 75 passed; the native-only suite reports 25 passed. Full
test runs for all three feature selections also pass, including the three
public API integration tests and doctests. The feature matrix exposed two
test-only trace wrappers that were enabled in Rust-only builds while their
inner methods required both features; their cfg gates now match. These passing
unit and API suites do not cover the outstanding corpus trajectory mismatches
above.
The capsule/mesh
witness regression came from classifying capsules as discrete EPA shapes:
upstream only considers point/line supports and box/mesh/heightfield supports
discrete. Matching that classification makes
the six capsule/mesh configurations agree with native. A test-only call through
MuJoCo's internal CCD entry points confirmed that the earlier failure diverged
at EPA support-face selection, despite matching distance. Exhaustively scanning
mesh support vertices did not change that witness and caused two limited-hull
regressions, so that support-search change was reverted.

## Repository world playback

The live compiler emitted hermetic MJBs for the three example worlds, PushT,
the four indoor entry points, RoboCasa, Franka Kitchen, and the four Robomimic
tasks with their default inputs. All 14 loaded in Rust with an empty asset map
and advanced two finite steps. RoboCasa and all four Robomimic MJBs use
elliptic cones. This is a playback smoke check for the repository worlds.
The pinned corpus above measures numerical parity against native MuJoCo.

The repository parity audit registers `libmujoco_world_plugins` in
the native worker. All 14 repository worlds compile on both engines and load
each other's hermetic MJB. Controllers, PushT, Stock, Panda, Franka Kitchen,
Robomimic Lift, Indoor Catalog, Indoor Robot Smoke, and Indoor Smoke match
native simulation through step 100.

The table gives the first failing checkpoint for the remaining worlds.

| World | Rust from source | Rust from native MJB | Native from Rust MJB |
| --- | ---: | ---: | ---: |
| Panda | Pass through 100 | Pass through 100 | Pass through 100 |
| Franka Kitchen | Pass through 100 | Pass through 100 | Pass through 100 |
| RoboCasa | 100 | 100 | 100 |
| Indoor | 100 | 100 | 100 |
| Robomimic Can | Pass through 100 | Pass through 100 | Pass through 100 |
| Robomimic Lift | Pass through 100 | Pass through 100 | Pass through 100 |
| Robomimic Tool Hang | 100 | 100 | 100 |
| Robomimic Transport | 100 | 100 | 100 |

The Rust compiler now reproduces MuJoCo's mesh polygon order by using
libc++'s bit hash for `double`, MuJoCo's `PairHash` combine expression, and
libc++'s bucket-chain insertion and rehash order. Panda's native and Rust
exports have identical hull graph faces, polygon vertex sets, ordered polygon
vertices, and polygon normals. The reset state and all three 100-step Panda
trajectories now match. Franka Kitchen and Robomimic Lift also pass metadata,
both MJB directions, and all three trajectories. The hull support graph ordering
now matches upstream, which resolves Robomimic Can at reset and through all
three 100-step trajectories. RoboCasa completes the audit but all three paths
still first differ at checkpoint 100.

In `plastic/torsion.xml`, the initial contact drift came from the cylinder-
capsule contact using a different witness query than upstream CCD. That pair
now uses the native-CCD witness in the manifold path. A focused differential
trace reduced the largest contact Jacobian difference from `4.041e-7` to
`2.984e-16`. The current focused audit passes source compilation, metadata,
and both MJB transfers. The remaining reset acceleration gap is `4.64e-8` at
DOF 437. Source playback and native playback of the Rust MJB still diverge at
checkpoint 10; Rust playback of the Rust MJB passes through step 100. A
sparse-LDL/folded-triple CG experiment worsened these results and was reverted.
Reset `qM`, `dof_M0`, and the reference factor now match bit-for-bit; the
remaining gap is in discrete CG and line-search response after those inputs.
The reset trace also shows bitwise-equal `qH/qLD`, `efm_sdiag`, smooth
acceleration, effective right-hand side, and effective preconditioner. Native
and Rust run the same `[66, 51]` CG iteration counts, but their first recorded
improvement mismatch is at iteration 2 on island 0 (`2.310944421865311e3` vs
`2.310944421865312e3`); the largest improvement gap is `8.138e-6` on island 1.
This narrows the next trace to the CG direction update or line-search after the
matching preconditioner inputs.
The dedicated cylinder-capsule test checks this witness against native MJCF,
native MJB, Rust MJCF, and Rust MJB with multiccd disabled.
[Repository parity results](mujoco-repository-parity-results.tsv)

To repeat the core unit check with a directory of response payloads, run
`repository_mjbs_load_and_step` with both backend features enabled and
`MUJOCO_PARITY_WORLD_BUNDLES` set to that directory. The test uses the same
Rust MJB entry point as the viewer.

## Run the audit

Use an official MuJoCo 4.0.1 shared library, a clean checkout of the pinned
source, and the project Python environment. Generate the repository worlds from
the live compiler with default inputs. Native workers for the repository
and upstream worlds use the fixed repository controller set. [Native controller build](controllers.md)

```sh
export MUJOCO_PARITY_UPSTREAM=/tmp/mujoco-4.0.1
export MUJOCO_PARITY_RELEASE=/tmp/mujoco-parity-release
export MUJOCO_PARITY_RESULTS=/tmp/mujoco-parity-results.tsv
install -d "$PWD/build/mujoco-reference"
install -m 755 "$PWD/.venv/lib/python3.14/site-packages/mujoco/libmujoco.so.4.0.1" "$PWD/build/mujoco-reference/"
install -m 755 "$PWD/build/plugins/libmujoco_world_plugins.so" "$PWD/build/mujoco-reference/"
export MUJOCO_CORE_LIBRARY="$PWD/build/mujoco-reference/libmujoco.so.4.0.1"

git clone --branch 4.0.1 --depth 1 --filter=blob:none --sparse \
  https://github.com/google-deepmind/mujoco.git "$MUJOCO_PARITY_UPSTREAM"
git -C "$MUJOCO_PARITY_UPSTREAM" sparse-checkout set model

.venv/bin/python crates/mujoco-core/tests/make_repository_fixtures.py "$MUJOCO_PARITY_RELEASE"

cargo test --locked --release -p mujoco-core --features native-bindings \
  --lib parity_audit::audit_corpus -- --ignored --nocapture
```

To check the compiled layouts of the pinned upstream models independently
of trajectory tolerances, use the same library and checkout with this command.

```sh
cargo test --locked --release -p mujoco-core --features native-bindings \
  --lib parity_audit::compiled_model_layouts -- --ignored --nocapture
```

This checks model dimensions, names, joint and body indices, actuator input
and output blocks, history addresses, sensor attachments and sampling stages
for source compilation and both MJB transfer directions. It exercises ordinary
stepping, split stepping after state restoration, and the contact row and force
queries. The full audit also checks mesh data and simulation trajectories.

Set `MUJOCO_PARITY_FILTER` to a case path substring (for example,
`repro/box_margin.xml` or `upstream/flex/bag.xml`) to reproduce one row.
For a slow trajectory, set `MUJOCO_PARITY_TRACE_EVERY_STEP=1` to report the
first differing state at each step, `MUJOCO_PARITY_TRACE_UNTIL` to stop after
a chosen step, and `MUJOCO_PARITY_TRACE_DETAIL_STEP` to print the largest
state and readout errors plus contact records at that step.
`release/` runs all repository worlds.
`MUJOCO_PARITY_STRICT=1` makes the unit test fail after writing a report
containing any failure. Set `MUJOCO_PARITY_TIMEOUT_SECONDS` to change the
per-case deadline from 60 seconds. The manifest names each plugin outside the
built-in set, and the audit requires both backends to reject those sources.
The CI workflow runs the focused tests for each backend and with both enabled.
Dispatch **Build and test** with **Run the strict MuJoCo corpus audit** enabled
to generate the repository fixtures, audit the entire corpus, and upload the
per-stage TSV.

## Interface coverage

| MuJoCo operation | Differential coverage | Open work |
| --- | --- | --- |
| File and VFS compilation, MJCF, URDF, MJB and MJZ | Shared public API tests, reduced compile tests and both MJB directions in the corpus | Broaden model-editing coverage; match remaining inertia roundoff |
| Spec editing and compilation | Compile or replace an existing model on either backend after editing timestep or gravity, with file and VFS dependencies. Public API tests cover adding and deleting named elements, basic typed body/joint/geom/site builders, and stepping after recompilation. A combined-feature test compares native and Rust time, position and velocity directly. Shared named views cover joints, actuators and sensors. | Expand typed editing, copy-back and tracking anonymous object identity |
| Time stepping, forward dynamics, contacts, state and sensors | Three trajectory paths through each corpus checkpoint, paired state masks, and a 300-step seeded contact and history case that also compares constraint position and velocity each step | Remaining trajectory differences |
| Support queries | Paired point Jacobians across each joint type, filtered geom rays, and standalone inverse generalized forces with contact and damping | Broader derivative, batched ray and constraint readout APIs |
| Actuator plugins | Both MJB directions, trajectories, state and reset for the fixed controller set | Wider per-plugin configuration and lifecycle coverage |

Rust rigid-body kinematics now follows MuJoCo's quaternion operation order:
local hinge and ball rotations multiply on the right, vector rotations use the
engine's quaternion formula, and body quaternions normalize at the same point
in the body traversal. A nested, rotated two-hinge fixture compares 100 RK4
steps against the native engine. The corpus humanoid and arm26 fixtures also
remain green. A reset trace of `humanoid/100_humanoids.xml` found four
roundoff-sensitive floor contacts on replicated capsule feet. Rust now forms
capsule endpoints and plane-sphere witness points in upstream's matrix and
scalar operation order. Native and Rust reset contact counts now both equal
792, and the largest reset acceleration difference fell from `8.0e1` to
`2.0e-11`. With a 180-second per-case allowance, the focused audit passes
source compilation, metadata, both MJB transfers, and all three 100-step
trajectory paths. The default 60-second allowance is too short for this model's
full audit.

Before the narrowphase changes below, the strict Linux audit passed all eight
stages in 66 cases and verified 12 expected plugin rejections. Of the 47
remaining cases, 31 reported a trajectory
mismatch and 16 reached the 60-second deadline before reporting a difference.
One case with a recorded mismatch also reached the deadline. Panda still
diverges at reset in both runs from Rust-compiled model data.

At an earlier audit snapshot, the libc++-compatible polygon order and Qhull support graph were checked across
all 126 corpus entries. Twelve are expected rejections because they require
external plugins. All 114 remaining models compile in both engines; 111 pass
the compiled metadata audit and MJB transfers in both directions (three hit
the runtime deadline before those checks complete). The audit compares hull
vertices, graph adjacency and faces, support extrema, polygon maps, and polygon
normals (within `1e-11`). Sixty-seven pass all three trajectory paths. Twelve
models report trajectory divergence, and 35 hit the 60-second per-case limit
before a first trajectory result; one additional model times out during a
later trajectory path after an earlier mismatch. The current results therefore
show both numerical mismatches and throughput limits in the Rust implementation.
See the [latest full audit report](mujoco-parity-libcxx-results.tsv).
The MJB loader previously recomputed `body_invweight0`, `dof_M0`, and
`dof_invweight0` from its decoded model. It now retains those compiled values
and uses the inverse weights for simulation initialization. A native-to-Rust
unit test checks that these fields are preserved through import, data
initialization, and Rust MJB re-export. The transfer trace confirms the three
arrays now round-trip exactly from the native MJB. This change does not close
the trajectory gap: reset acceleration differs by `1.31e-10`; after step 1,
qpos differs by `3.3e-15` and qvel by `1.05e-12`; by step 2, the maximum qacc
difference is `6.86`. At checkpoint 10 the native-MJB-to-Rust path has
`qpos[0] = -3.317579547367e-6` against native `-7.345231785541e-6`, while
native playback of the Rust MJB has `qpos[0] = -3.851079562813e-6`. The trace
finds different contact records for mesh pair `(3, 4)` when recomputing
contacts after step 1. A diagnostic that copies native qpos into the Rust
trial before that recomputation makes the four contacts match, including the
duplicate contact selected at a near-tied manifold corner. This confirms that
the observed contact mismatch is triggered by the tiny qpos divergence, rather
than by different clipping behavior at equal qpos. Before the first step, the
largest qacc difference is `1.31e-10`; the mass matrix differs by at most
`2.78e-16`, and the maximum constraint residual difference is `8.35e-11`.
The remaining work is to trace that initial acceleration difference through
the constraint solver and then audit the other failures in the full corpus.
Increasing the Rust test trace's Newton iteration limit to 12 did not add any
iterations: after its first step, Rust's gradient norm is about `1.1e-12`, below
the configured `1e-8` tolerance. The iteration cap is therefore not the cause;
the next comparison should target the arithmetic that produces the initial
gradient, Hessian, and Newton step.

The solver source comparison found another concrete gap: upstream's Newton
Hessian uses symbolic sparse reverse Cholesky, 2- and 3-row supernodes, and a
fused sparse solve. Rust now builds the reverse elimination pattern and
transpose descendant lists, validates supernode row prefixes, applies grouped
numeric updates, and fuses the corresponding backward and forward solve rows.
An earlier grouping attempt omitted that structural validation and produced an
invalid factor; it was rejected by a Hessian reconstruction diagnostic. The
validated grouping reconstructs the Gothic reset Hessian with a maximum
residual of `5.82e-11` for diagonal entries around `3.7e5`.

A focused differential probe feeds the same Rust-assembled reset Hessian to
upstream `mju_cholFactorSymbolic` and `mju_cholFactorNumeric`. Its lower
pattern, descendant ordering, and supernode sizes match the Rust symbolic data
for both Gothic islands. Rust now initializes fill rows in MuJoCo's dense
scratch buffer and flushes it after suffix updates, matching the upstream
numeric update order. The same-Hessian factor delta was `4.27e-14` before the
quadratic contact assembly change and is now `2.84e-12`; the symbolic pattern,
descendant order, and supernodes still match. Feeding the same Rust factor and
Newton right-hand side to upstream `mju_cholSolveSparse` produces a bit-identical
solution on both Gothic islands. MuJoCo's cone-fold heuristic selects its
folded path for the traced reset island (`30` cone blocks, update cost `19,242`,
fold scatter cost `8,550`, and factor cost `3,320`). Rust now accumulates
quadratic-zone contact blocks into the base `J'DJ` Hessian before adding mass,
and uses MuJoCo's dual-cone scaling for middle-zone force/Hessian terms. This
reduced the reset acceleration gap to `1.19e-10`; the largest constraint force
gap is `3.95e-10`. The remaining trace should compare the assembled Newton
gradient and cone-inclusive Hessian against their upstream inputs.

This improves but does not close the Gothic trajectory gap. At reset the
maximum qacc difference is now `1.40e-10`; the two islands both take three
Newton iterations, with first-improvement differences of `7.3e-14` and
`2.8e-13`. In the pinned MuJoCo 4.0.1 corpus, Rust source playback still fails
at checkpoint 10 (`qpos[0] = -5.710e-6` versus native `-7.345e-6`). Loading the
native MJB into Rust also fails there, though closer (`-7.229e-6`). The Rust
unit suite and reduced native regressions pass, but these trajectories show
that more arithmetic-order differences remain in the solver or its inputs.

The earlier narrowphase audit reported the following state before the libc++ mesh-order correction.

The ellipsoid narrowphase now uses MuJoCo's GJK simplex and EPA witness
calculation for compact geom pairs. The paired unit test covers contact
distance, position, normal, and acceleration through MJCF and native MJB
loading. The upstream `balloons/balloons.xml` case now agrees through step 100
from Rust source and in both MJB directions.

The capsule–mesh tests compare deep witnesses and the order of clipped contact
points on the same compiled hull. They also verify single-witness behavior
with multicontact CCD disabled. The rigid contact order test compares IDs,
distances, exclusions, and accelerations for predefined and automatic pairs
with midphase enabled and disabled.

In `welcome/welcome.xml`, Rust replay of the native MJB now matches through
step 100. Native replay of the
Rust-exported MJB diverges at reset even though the four contacting letter
meshes have identical compiled vertices, positions and orientations. Two
slightly nonplanar polygons on `u_01` begin at different vertices. Replacing
the cyclic vertex order and associated normals with upstream's moves the
native replay's reset `qacc[6]` from 8.955459579642 to 8.953691362047.
Upstream's value is 8.953691362254. Replacing the adjacency graph alone leaves
the original difference.

The `cube/cube_3x3x3.xml` mesh has the same 26 polygon vertex sets in both
compilers. In native replay of the Rust MJB, replacing only the starting
vertices of those polygons reduces the maximum position difference at
step 100 from roughly 0.003 to less than 1e-15. Substituting just the graph
or the polygon normals leaves the original difference. Matching polygon
start vertices requires matching the order of the triangulated hull facets.

The compiler now emits collision hulls for the same mesh uses as upstream.
Visual meshes with authored faces can omit the hull. Collision-enabled
mesh geoms, explicit mesh contact pairs, mesh sites, convex mesh inertia,
and meshes that need generated faces still create one. A paired unit test
checks the graph and polygon arrays in both exported MJBs.

The direct-sheet effective inertia solve uses the compiled flex vertex
order to compute the block preconditioner's sparsity pattern. It preserves
the couplings allowed by the flex edge graph and symbolic fill, and adds
the absolute magnitude of omitted couplings to the block diagonals. The
conjugate gradient solve uses the model's iteration budget and tolerance.
A curved sheet regression checks accelerations from MJCF and a native MJB
at a one-iteration budget where tightening the native solve changes the
result. The iteration reuses the primal solver's nonzero inertia index.

Newton now scales its stopping criteria and line search by the trace of the
physical inertia. The effective metric still defines the search direction and
curvature. In a native-MJB replay of `flex/bag.xml` with only one sphere
enabled, the 203 constraint rows matched at reset while the first step differed.
With the physical scaling, that replay and the original native-MJB replay
agree through step 10. The `discrete_newton_contact.xml` regression covers
the same behavior on a small flex sheet and a free sphere. IPC reuses
the step's smooth acceleration across constraint proposals, which share
the same effective metric and smooth force. Both bag source trajectories
still differ at step 100 in the full audit.

For standalone slider triples in direct volumetric flexes, the smooth
effective-metric solve uses the flex stiffness diagonal in the backbone
preconditioner. Both engines now agree at reset in native-MJB replay for
`flex/floppy.xml` and `flex/press.xml`. Both fixtures pass all three
trajectory paths through step 100. The tetrahedral flex regression compares
accelerations at a one-iteration budget from both MJCF and native MJB.

The subsequent box contact changes use upstream's quaternion normalization
tolerance for simulation poses and apply it before, rather than after, the
quaternion step. Box–box separation axes and contact witnesses are computed
in box-local coordinates. Paired tests compare face and edge contacts,
positions, normals, and distances at the margin. Rust matches the upstream
MJB's 228 contacts at reset in `replicate/stonehenge.xml`.

The compiler now follows upstream's evaluation order for authored Euler
rotations, quaternion composition, and mass and diagonal inertia of solid
boxes and spheres. The paired compiler test compares initial coordinates,
body poses, masses, and inertia exactly for rotated and offset replicas,
including replicas inside a rotated frame. `replicate/stonehenge.xml` now
passes through step 100 from Rust MJCF and in both MJB directions. The
focused audit also passes `balloons/balloons.xml` and the reduced exact-margin
fixture. `arch/gothic.xml` and `arch/roman.xml` still diverge.

The inertia factorization now skips work outside each row's nonzero profile,
and the primal solver visits only nonzero entries for inertia and Jacobian
products. The factor updates each row through the nonzeros of earlier pivots
in pivot order. A differential unit test compares the profiled factor and solves
against dense Cholesky, including fill between existing nonzeros. The
focused audits now complete for `replicate/particle.xml` and both
`100_humanoids.xml` worlds. `sleep/100_humanoids.xml` passes every stage.
The awake humanoid model still differs at reset.

`replicate/particle.xml` now passes through step 100 from Rust MJCF and in
both MJB directions. The last difference was in late-step accelerations.
The continuous solver applies the physical mass reciprocal to isolated
degrees of freedom and uses the same four-accumulator reduction as MuJoCo
for CG dot products. Sphere contacts use upstream's squared-distance
cutoff and normalize with a reciprocal. Automatic rigid pairs with no
dynamic body are filtered out. An explicit pair can still report such a
contact, which the differential test checks alongside a moving body's
contacts.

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
| Discrete Newton scaling | `discrete_newton_contact.xml` | The sphere's angular acceleration on the first step is approximately `-0.7022` on the second angular axis. Compare the models and trajectories using MJCF and both MJB transfer paths. |

For unreduced failures, the fixture path and first failing field in the TSV
are the reproduction. A trajectory discrepancy by itself does not isolate a
solver or collision bug. The C run of the Rust-exported MJB is useful evidence
for localization. If it also diverges, compare upstream and Rust-compiled
model data before changing the Rust solver.

## Remaining work

The flex contact trace now includes flex elements as well as geom pairs. It
exposed a coincident sphere/line case where upstream chooses its normal by
crossing the sphere's local z axis with the capsule axis. Rust's fixed-axis
fallback reversed the normal and shifted the contact point; Rust now follows
the upstream construction. Tracing the remaining reset solver gap showed that
the discrete metric omitted DER rod joint diagonals from its constraint
regularization. Rust now includes those joint terms while keeping flex vertex
stiffness separate, matching MuJoCo's `efm_sdiag` construction. The cable reset
`qacc[155]` now agrees within `5.83e-13`, `efc_diagA` within `2.28e-13`, and the
filtered 100-step audit passes all three trajectory paths.

The previous `flex/pulley.xml` trajectory gap came from a Rust-only shortcut
that returned padded core witnesses before running the rounded-shape GJK/EPA
path. MuJoCo applies support padding before penetration solving. Removing the
shortcut makes the focused 100-step audit pass for the source model and both
MJB transfer directions. The latest full-corpus TSV includes this fix; focused
details remain in [the Pulley follow-up table](mujoco-parity-pulley-results.tsv).

- [x] Fix MJCF section merging, position-servo `dampratio`, interpolated surface
  compilation, and the reduced box and heightfield contact regressions.
- [x] Match the native trajectories of the Rust exports for
  `humanoid/22_humanoids.xml` and `plastic/foil.xml`, and eliminate the
  native narrowphase arena failure in `flex/bunny_shell.xml`.
- [x] Match the effective-metric preconditioner and plane contact reduction
  on the bunny fixtures through step 100 in both backends and MJB directions.
- [x] Match the upstream-MJB trajectory of `welcome/welcome.xml` through step 100.
- [x] Match hull polygon ordering, polygon starting vertices, and support graph
  traversal for the audited corpus with the optional vendored C Qhull
  2020.2.r (8.1-alpha); the pinned upstream uses Qhull 8.0.2. The Rust build
  reproduces pinned libc++ unordered-map iteration for rounded normal groups.
  The full report has no compiled mesh metadata failures (polygon normals are
  compared within `1e-11`). Keep adding fixtures for unusual hulls.
- [ ] Match the remaining trajectories. RoboCasa and Transport first diverge at
  checkpoint 100; Tool Hang reaches checkpoint 100 on all three paths. The
  link-5/gripper mesh pair produces matching ordered contacts after clipping
  side normals use upstream's reciprocal-multiply normalization. A probe using
  upstream's exported CCD entry points confirmed matching EPA supports and
  world-space edge endpoints; sorting clipped contacts was rejected because it
  reversed an earlier pair. Rust constraint islands now follow MuJoCo's
  ascending canonical tree-root order, and Newton iteration counts match on
  the focused step. The Newton line search also uses MuJoCo's rationalized
  elliptic-cone cost difference, verified against the cone potential over 1000
  samples, and friction-loss line search uses MuJoCo's piecewise Huber cost
  difference and operation order. These changes have not closed the trajectory gap: the full audit
  still fails at checkpoint 100 on all three paths. After matrix-based feature
  transforms, source and native-MJB playback report candidate
  `qpos[9] = -0.0563019133` against native
  `-0.0564671550`; native playback of the Rust MJB reports `-0.0564473193`.
  Rust now assembles equality, DOF and tendon friction, joint and tendon limits,
  and contact rows in upstream's semantic order. The audit reconstructs the
  native dense constraint Jacobian through `mj_mulJacVec`, which correctly
  handles MuJoCo's compressed sparse format. At reset, the largest Jacobian
  row delta is `1.9e-13` and the largest `efc_aref` delta is `7.2e-13`; at step
  23 they grow to `1.9e-9` and `4.3e-6`, respectively. The latter is on a
  friction component of contact 15. Newton iteration counts still match at
  `[1, 11]`, but the first improvement on island 1 differs by `1.6e-4`.
  The remaining gap therefore appears after reset as states and contact targets
  drift; it is not explained by a gross Jacobian decode or row-order mismatch.
  A fresh trace through step 26 localizes the amplification: reset acceleration
  differs by `6.3e-11`; after step 1, the largest velocity difference is
  `4.0e-12`. It grows to `5.3e-8` at step 20 and `3.0e-7` at step 23. By step
  25, the two states have crossed different contact transitions: native reports
  218 contacts and Rust 215, with the largest acceleration difference at
  `qacc[18]` (`1.47e3`). This confirms the late large trajectory error follows
  gradual numerical drift and a changed contact manifold. The exact solver
  contribution to the small early drift remains open; step 25 is too late to
  use for localizing it. The step-22 detail trace confirms constraint rows are
  still semantically aligned. `efc_D` differs by at most `5.7e-14`, the largest
  dense Jacobian row by `5.5e-10`, and the largest `efc_aref` by `7.0e-6` on a
  tangent row. The island iteration counts are both `[1, 6]`; island 1's first
  Newton improvement differs by `2.3e-4`. The corpus runner now forwards the
  worker's solver, row, diagonal, and Jacobian detail diagnostics, so future
  traces retain these measurements. The same row's target position differs by
  `5.9e-11`, while `efc_vel` differs by `6.8e-8`; the target gap is therefore
  primarily in contact velocity, not penetration depth or impedance diagonal.
  Rust's impedance curve now follows MuJoCo's power shortcuts and midpoint
  branch exactly, with a bitwise test. This did not change the Tool Hang reset
  trace. Its largest normal-row regularizer gap is instead linked to contact
  317's position rounding: native records `-6.23546518929788242e-4` and Rust
  `-6.23546518929871726e-4`, a difference of `8.35e-17`. The resulting
  impedance differs by `6.33e-15`, and the normal `efc_D` by `2.32e-12`.
  Contact 317 is the gripper finger-pad/finger pair. Continue tracing its
  narrowphase distance arithmetic; the friction rows amplify the normal
  regularizer difference. A focused trace shows the two geoms' positions and
  rotation matrices are bit-identical at reset, so the residual contact point
  and normal difference is introduced after the raw CCD witness. `mj_geomDistance`
  and Rust's un-clipped CCD witness agree on the contact distance and witness
  points within `4e-16`. Manifold reconstruction now transforms local feature
  normals and vertices through the compiled geom rotation matrix, matching
  MuJoCo's `localToGlobal` path. The face-pair selection now uses upstream's
  `mjFACE_TOL` (`0.996`) and the clipped witness path follows `witnessOnFace`'s
  projection, direction dot product, and per-contact witness subtraction. It
  then normalizes each witness difference with MuJoCo's `mju_normalize3` order,
  rather than reusing the clipping-face normal. This reduces the reset contact
  point and normal differences to rounding noise; several records now match
  exactly. Mesh face vertices and normals also use the matrix-based world
  transform from upstream. Link 5/link 7 contact 305 now matches point
  coordinates to printed precision and its normal to below `3e-16`; geom
  quaternions, world rotation matrices, and compiled polygon normal arrays
  match exactly in this fixture. The clipped witness midpoint now follows
  upstream's `(x1 + x2) * 0.5` operation order after constructing both
  witnesses. On Tool Hang, this changes the first-island Newton improvement
  trace, but reset acceleration and the first ten trajectory checkpoints
  remain effectively unchanged; midpoint arithmetic alone does not explain
  the gap. Reset acceleration still differs by
  `6.34e-11`, and all three Tool Hang trajectories still fail at checkpoint
  100. The source and native-MJB paths now report `qpos[9] = -0.05630116217089`
  against native `-0.05646715501260`; Rust playback of the Rust MJB remains
  `-0.05644731925192`. This contact fix did not close the gradual solver/state
  drift. The position-specific trace isolated reset contact 308 (link 5 against
  the right gripper hand): its raw CCD witness tuple is bit-identical to Rust's.
  It selects an edge-on-face feature (polygon 107 on the first mesh). Rust now
  transforms support-edge vertices through the geom matrix and reconstructs
  the edge witness pair in MuJoCo's `witnessOnFace`/`mjc_penetration` operation
  order. Contact 308's point and distance now match upstream at printed
  precision, and the maximum reset constraint-position gap is zero. Its normal
  still differs by roughly `3e-16`. Native and Rust body and inertial frames
  agree. Mesh-frame accumulation now uses upstream's quaternion matrix and
  multiplication order; geom 76's local pose and world transform are bitwise
  identical in this fixture. Reset acceleration remains `6.34e-11` apart, so
  this transform mismatch was not the remaining source. The compiled Rust mesh
  vertices were already float32-rounded, ruling out an additional runtime
  mesh-vertex conversion as the cause. The reset trace now points back to the
  solver's tiny smooth-acceleration and line-search differences; Newton takes
  the same `[6, 15]` iterations, but the initial island improvements differ by
  up to `3.65e-8`. The largest reset `qacc_smooth` gap is `1.53e-13`; passive
  and applied generalized forces match exactly, bias differs by at most
  `4.0e-15`, and actuator force differs by at most `2.68e-13`. Body inverse
  weights still differ by up to `1.46e-11`.
  A full-matrix trace measures a maximum `qM` gap of `4.44e-15`; the exported
  body mass and inertial position arrays match exactly, while the largest
  principal-inertia gap is `8.88e-16` on `robot0_mount_pedestal`. The largest
  DOF inverse-weight gap is `5.09e-11`. Matching upstream's six-component
  inertia accumulation and Jacobi eigenvalue iteration did not change these
  Tool Hang values. A subsequent port of the builtin OSC plugin's 32-sweep
  Jacobi pseudoinverse and matrix-vector accumulation order reduced the reset
  generalized actuator-force delta from `2.68e-13` to zero and the maximum
  smooth-acceleration delta from `1.53e-13` to `2.84e-14`. A paired controller
  test checks per-actuator and generalized forces within `1e-14`. The full
  corpus at that revision had 95 full passes, 19 trajectory divergences, and no
  timeouts at a 300-second per-case limit. Tool Hang remains a trajectory
  failure. At step 100, native
  `qpos[9]` is `-0.05646715501260`; Rust source playback is
  `-0.05633867618744`, Rust playback of native MJB is `-0.05631573963963`, and
  native playback of Rust MJB is `-0.05647434343825`. The native playback of
  Rust MJB gap fell from `1.98e-5` to `7.19e-6`. The updated results are in the
  libc++ table.
- [x] Match the early IPC solve for the bag's contacts against free spheres.
  Use physical inertia for Newton's convergence scaling and check the reduced
  sheet-and-sphere trajectory.
- [x] Skip IPC feature sweeps between flex owners that cannot collide by their
  masks or self-collision setting. A standalone `flex/bag.xml` audit completes
  in 209 seconds; under parallel corpus load, native-MJB playback for both bag
  models still reaches the 240-second deadline.
- [x] Recheck the full Indoor scene from its last matching checkpoint. The
  refreshed corpus now passes every stage for `release/indoor/model.xml`; an
  isolated rerun also passes all stages, including all three trajectories.
- [ ] Match the exported principal inertias, inertial orientations, and
  reference body and DOF inverse weights for `plastic/roller.xml` and
  `plastic/torsion.xml`. Rust now uses MuJoCo's ancestor-pattern sparse LDL
  factorization and solve for reference body weights, with a dense-solve
  regression test. The exported inertia and inverse-weight arrays still differ
  by floating-point roundoff, including a maximum body inverse-weight delta
  of `2.64e-11` in torsion. The Rust symmetric sparse
  mass product now follows MuJoCo's diagonal-first, descending-column
  accumulation order. On torsion this reduced the reset max acceleration
  delta from `2.632e-6` to `3.846e-7`, but trajectories still diverge by step
  10. Sparse constraint-row dot products and the Hager–Zhang beta expression
  now also follow upstream's reduction and operation order. The focused audit
  identifies the largest reset force mismatch at `efc_force[25]`, a
  frictionless capsule-cylinder contact row for contact 1. Rust now composes
  body, geom, and site positions through MuJoCo's rotation-matrix transform
  order. The contact geoms' runtime world transforms and contact distance
  now match exactly. The row's `aref` gap fell from `2.842e-13` to
  `1.421e-14`; its inverse-regularizer gap fell from `5.15e-14` to
  `5.33e-15`. At reset, the largest constraint-force gap is `1.06e-6` on that
  row. Rust CG now uses MuJoCo's four-lane dot reduction and compact island
  order for line-search inner products. The reset `qacc[240]` gap fell from
  `7.61e-7` to `5.77e-7`; CG iteration counts still match, while the first
  improvement differs by `6e-11`. The source trajectory still fails at reset.
  Native playback of the Rust MJB now matches reset and fails at checkpoint
  10; the Rust MJB trajectory also fails at checkpoint 10. Continue tracing
  the discrete CG/line-search response and compiled body weights. A later
  update now retains and incrementally advances the primal `Ma` and `Jaref`
  values after each CG/Newton line-search step, matching upstream's update
  sequence instead of recomputing from accumulated acceleration. In torsion,
  reset max acceleration error fell from `3.64e-6` to `9.42e-8`, and the
  reset parity stage passes. The corpus moved from 93 to 94 full passes and
  from 18 to 17 trajectory divergences. Torsion still diverges at checkpoint
  10 (`qpos[221]`), so incremental state updates reduce but do not close the
  accumulated trajectory gap.
  The rectangular-rod regression was traced to rod-box contact axes being
  reconstructed from a quaternion after MuJoCo had retained the raw rotation
  matrix. That round trip shifted a plane-contact witness by `6.69e-17`; its
  nearly hard constraint then amplified the residual mismatch. Rust now keeps
  the raw matrix internally and follows MuJoCo's plane-contact point update
  order while preserving the public `FlexBox` shape. The 12-step plane,
  sphere, capsule, box, and rod-pair differential fixture passes again.
- [ ] Resolve the Roman arch's second-step contact reduction mismatch. After
  step 1, the largest qpos difference is `3.21e-16`; contact transforms and
  contact witnesses for geom pair 6/7 still agree to roundoff. At step 2 the
  six-vertex clipped mesh contact polygon is reduced to different four-point
  manifolds: native retains two interior points while Rust retains the four
  outer corners. The changed support points produce a `3.88` qacc difference.
  Replacing Rust qpos with native qpos before step 2 makes that solve agree to
  `5.45e-11` in qacc, so this is a roundoff-sensitive hull4/contact selection
  branch driven by state drift, after the reset solve. The Roman traces can be
  reproduced with `MUJOCO_PARITY_TRACE_PRESTEP_COLLISION=1`; adding
  `MUJOCO_PARITY_TRACE_FORCE_NATIVE_QPOS=1` controls the qpos difference. A
  direct differential test of 2,051 deterministic quaternion updates matches
  upstream `mju_quatIntegrate` bit-for-bit, including small angular rates; the
  remaining state drift points back to the solver's qacc and constraint-force
  residual.
- [x] Match `flex/bag.xml` through step 100. Rust previously
  emitted an extra zero-distance contact between two tangent bag spheres at
  reset. Round contacts now follow MuJoCo's strict `distance < margin` rule;
  the reset contact count and order match (60 each) and contact geometry agrees
  within `3.34e-16`. The full bag audit still diverges at checkpoint 100:
  `qpos[0]` differs by `3.06e-6`, with the first recorded state mismatch at
  checkpoint 13. Forcing qpos, qvel, activation, and plastic state to the native
  values before that step makes the smooth acceleration agree within
  `2.19e-13`. A stronger replay also copies all per-vertex IPC multipliers and
  ages: before step 13, qpos/qvel, all 3,164 flex-position coordinates, and IPC
  state then match exactly. Before the thinner-radius candidate correction,
  the IPC endpoint still left a `6.61e-10` per-vertex multiplier gap with
  identical contact ages, despite accepting its first proposal with full sweep
  progress. That trace isolated the remaining difference to contact generation
  or the endpoint solve, but did not distinguish between them.
  Active-set identity now follows upstream's role-aware canonicalization for
  triangle and edge pairs; the bag's 100-step source and MJB trajectories are
  unchanged by that correction. Reordering pairs by their previous-step
  activity did not materially change the gap, so
  the remaining mismatch is inside IPC contact generation or its endpoint
  solve. The CCD audit found two deviations and brought both in line with
  MuJoCo: static corner/triangle and geom-edge/flex-edge pairs use the maximum
  motion of the flex vertices, while only flex-flex pairs add both sides'
  maximum motion; candidate search uses three times the thinner flex radius for
  flex-flex pairs (6 mm for the bag's 2 mm flex), `0.003 m` for static geometry
  on the initial sweep, and `0.009 m` for all pairs on later sweeps. A full
  source/MJB audit after matching the thinner-radius margin still reports the
  same checkpoint-100 `qpos[0]` mismatch (`3.06e-6`), so correcting the broad-
  phase reach alone did not resolve the bag regression. A new trace found a
  second mismatch: Rust had used the three-times-wider BVH query threshold as
  its final pair-admission band. It now applies MuJoCo's narrower per-contact
  band and relative-motion bound. At step 13 the native and Rust candidate
  sets now contain the same 2,064 initial and 2,016 post-sweep pairs, with no
  set differences; the ordered feature/role sequence also now matches exactly.
  The remaining solver mismatch was warmstart initialization: native resets
  unconstrained DOFs to smooth acceleration after selecting a global
  warmstart, while Rust had kept the warmstart value for those DOFs. Rust now
  mirrors that reset. At step 13, native and Rust solver improvements agree
  within `2.52e-13`, the largest `qacc` gap is `6.42e-12`, and the complete
  source/MJB audit passes all eight stages through step 100. A focused
  native/Rust regression covers an unconstrained free body alongside a limited
  tree. The matching warmstart reset also resolves `flex/bag_hoop.xml`; both
  upstream IPC cases now pass source, metadata, MJB-transfer, and all three
  100-step trajectory stages.
- [x] Match `flex/pulley.xml` at the cable-cylinder contact. Running the full
  rounded-support GJK/EPA path resolves the witness mismatch; all focused
  source and MJB-transfer trajectories pass through step 100.
- [x] Match `flex/gripper_trilinear.xml` through all source, metadata, MJB
  transfer, and trajectory stages. Requiring a flex attachment's three slide
  DOFs to be its complete tree prevents its flex diagonal from being added to
  qH when the upstream engine leaves that articulated tree's flex stiffness
  outside the qH backbone.
- [ ] Pass the full corpus in strict mode. The last full 126-entry audit
  run at the 60-second per-stage limit recorded 94 passes, 16 trajectory
  divergences, 12 expected builtin-plugin rejections, and five timed-out
  stages. Results for the current implementation are in
  [`mujoco-parity-latest-results.tsv`](mujoco-parity-latest-results.tsv).
  The full run timed out on `flex/bag.xml`, `flex/bag_hoop.xml`,
  `humanoid/100_humanoids.xml`, `plastic/clay.xml`, and
  `release/robocasa/model.xml`; the dedicated bag runs from the earlier solver
  revision do not verify the current revision. Sparse effective-metric delta
  indexing reduced the clay discrete constraint solve from about 17 seconds to
  0.8 seconds per forward pass before the current preconditioner change. The
  crate-root API, model editing, and stepping pass with Rust-only, native-only,
  and combined features. The
  Rust-only unit suite passes 83 tests; the current combined native differential
  suite has 310 passing tests, no failures, and four ignored tests.
  Keep the feature matrix green as corpus mismatches are resolved.

  For `plastic/roller.xml`, the qH diagonal and flex stiffness entries match at
  the inspected DOFs. The grouped 3-by-3 flex CSR product matches the upstream
  effective-metric product exactly for the reset-state probe, and a portable
  2-by-2-by-2 grid regression checks the product and preconditioner against
  native. The discrete-island partition now unions flex-coupled trees even
  without sleep support. An unconstrained flex-metric island now copies its
  smooth acceleration directly, matching MuJoCo's zero-row primal-solver
  return; a two-flex native differential test verifies that behavior.
  The roller trajectory still fails at checkpoint 10 (`qacc[0]` differs by
  `3.31e-5`). Replaying that checkpoint with identical native state makes
  smooth and constrained acceleration agree within `1.03e-13`, indicating
  accumulated sensitivity to per-step floating-point drift rather than a
  same-state constraint-solver discrepancy. The full 126-entry corpus was
  rerun at the 60-second stage limit: 94 pass all stages, 16 have source
  trajectory divergences, 12 are expected plugin rejections, and four runner
  failures. For constrained discrete solves, primal CG now applies the physical
  mass product first and adds the effective-metric delta afterward, matching
  MuJoCo's operator order; its sparse column maps are cached for the solve.
  This reduces `plastic/torsion.xml`'s reset qacc gap from `1.11e-7` to
  `8.41e-8`, but its checkpoint-10 qvel divergence remains and the full corpus
  totals are unchanged. The detailed rows are in the latest results TSV above.

  Constraint reference acceleration arithmetic now follows upstream's
  discrete stiffness, impedance, and division order. A paired differential
  regression checks every `efc_aref` entry exactly on the discrete flex/contact
  fixture. The focused regression passes. The MPR port now performs libccd's
  portal encapsulation and support feasibility checks before extracting
  penetration. Omitting those phase-2 checks produced false contacts for
  separated shapes. Capsule, cylinder, and box support now choose the positive
  extent on a zero direction component, matching MuJoCo's support tie rule.
  Legacy contact normals also follow MuJoCo's surface-normal correction. The
  cylinder support function now computes radial coordinates in upstream's
  `component / norm * radius` order rather than normalizing a vector first;
  the paired convex witness regression still passes.
  The native differential convex witness case, same-state contact-frame check,
  and explicit MPR separation/overlap tests pass; this also clears the
  heightfield flex-contact case. The combined suite now has 310 passes, no
  failures, and four ignored tests. `urdf_legacy_ccd_matches_native_after_mjb_transfer`
  previously exposed a `2.27e-13` initial Newton-gradient gap. Disassembly of
  pinned upstream `mj_mulJacTVec` showed it clears the generalized output and
  accumulates each sparse constraint row in compiled order. Rust had instead
  reduced each transposed DOF row independently. Matching upstream's row-wise
  order makes the tested gradient, momentum and constraint-gradient
  components, row gradient, smooth force components, Hessian, factor, and
  solve direction identical at the initial regression state; the formerly
  failing full rollout now passes. The latest full-corpus audit still records
  16 trajectory divergences and four runner failures, so this focused fix does
  not establish corpus-wide parity.
  (The fixture disables native CCD, so its
  speculative flag does not activate the speculative pipeline.) Replaying the
  exact native state keeps contact fields within `5e-15`, smooth acceleration
  and constraint references within `1e-12`, the constraint Jacobian within
  `5e-15`, and constraint forces within `1e-10`. The differential regression
  now replays every native pre-step state through both engines, checks the
  regularizer, constraint forces and contact frame, then checks the one-step
  qpos/qvel transition. Body reference weights and constraint regularizers are
  bit-identical; the derived constraint metric differs by one ULP and force
  values by at most about `2.2e-13` on the first replay. These same-input checks
  pass at `1e-10` or tighter, including the state immediately before the rollout
  divergence. The Rust dense Newton factor/solve now follows upstream's
  short-row scalar reductions, four-lane long-row reduction, and triangular
  solve order; the initial Newton direction agrees with `mju_cholFactor` and
  `mju_cholSolve` within `1e-14`. Free-joint angular Jacobian axes now come
  directly from the rotation-matrix columns, matching MuJoCo's construction
  and reducing the first same-state qacc residual from `4.43e-12` to
  `1.95e-12`. The rollout now passes after matching the row-wise sparse
  transpose accumulation described above. No trajectory tolerance was
  relaxed; the other full-corpus trajectory divergences remain open.

  A follow-up Roman Newton trace now separates the initial gradient into mass,
  smooth-force, and constraint contributions. Momentum matches exactly, the
  smooth-force maximum gap is `1.11e-16`, and the constraint-gradient gap is
  `1.82e-12` at DOF 2. Its largest row contribution is elliptic-contact row 3:
  the warmstart residual matches exactly, while the derived gradient differs
  by `1.82e-12` at magnitude `6.54e3`. The independently traced contact
  regularizer differs by one ULP. Upstream's pinned
  `mj_constraintUpdate_impl` computes the middle-cone term as
  `D/(mu*mu*(1+mu*mu))`, then applies it to the scaled normal residual and
  friction; Rust uses the same formula and operation order. This evidence
  narrows Roman's remaining initial direction gap to the one-ULP constraint
  metric/input path rather than the cone formula, sparse transpose accumulation,
  momentum, smooth forces, or line-search choice. It remains an unresolved
  numerical parity issue; no tolerance or expected result has been changed.
  The same Roman replay shows that total `body_mass` is bit-identical, while
  the largest qpos0 `body_invweight0` difference is `3.20e-14` in the
  rotational weight for body `right_b1`; several neighboring bodies show the
  same pattern. Upstream constructs these weights with `mj_jacBodyCom`, a
  six-right-hand-side `mj_solveM`, and `mju_mulMatMatT` to form inverse spatial
  inertia diagonal means. Rust currently derives reference weights from its
  own mass matrix and per-axis LDL solves. Roman's body-simple classifications
  match exactly, but its traced mass matrix differs by up to `1.61e-15` at
  `qM[19630]`. Upstream assembles that matrix with the composite rigid-body
  algorithm (`mj_crb`), while Rust currently sums each body's projected
  inertia. This gives a broader, concrete target: port upstream's composite
  inertia accumulation and use it for both runtime mass assembly and qpos0
  reference weights. The already matching elliptic-cone expression should not
  be changed to compensate for this matrix difference. A direct first CRB
  prototype was tested and reverted: it left Roman's body-weight gap
  unchanged and caused five native differential regressions (including URDF
  acceleration, fluid integration, body-wrench sensing, and the attached-model
  fixture). The existing 310-test combined suite passes again after the revert.
  The next implementation needs to match MuJoCo's compiled inertia frames,
  simple-DOF handling, and sparse factorization inputs before replacing runtime
  mass assembly.

## Earlier strict trajectory verification

The current full 126-entry audit is recorded in
[`mujoco-parity-latest-results.tsv`](mujoco-parity-latest-results.tsv). It
reports 94 entries passing all stages, 16 Rust-source trajectory divergences,
12 expected builtin-plugin-policy rejections, and four cases that hit the
60-second per-stage limit. The mesh eigensolver change now uses MuJoCo's
eigenvalues directly instead of recomputing them through the rounded principal
rotation; a focused MJB regression confirms exact equality for the compiled
body mass and inertia fields. The fresh arch audit still has Roman and Gothic
trajectory divergences, so that compiler improvement has not yet resolved
their runtime differences.

The current combined native differential suite passes 312 tests, with four
ignored and no failures. Rust-only tests pass 83 cases, and native-only tests
pass 25 cases; the three public API integration tests pass under both backend
features. The native-only run exposed a test-only cfg error in the shared
simulation wrapper, which is now limited to builds that enable both backends.
These results verify the feature matrix and covered regressions, not complete
MuJoCo feature parity.

The runtime rigid-body mass matrix now follows upstream's composite rigid-body
algorithm. Its first probe mishandled full inertia tensors by treating their
raw diagonal as principal moments; deriving the principal axes and moments
from those tensors fixed the attached-URDF matrix error from `4.20e-2` to
`2.22e-16`. The body projection loop now computes bias forces only, avoiding
the duplicate projected mass assembly. The combined suite passes with this
runtime path. On Roman, the largest mass-matrix difference fell from
`1.61e-15` to `1.11e-16`, and the largest body reference-weight difference is
`1.78e-15`; reset `qacc` still differs by `7.68e-11`, and its checkpoint-10
trajectory remains outside tolerance. The latest full audit has the same
94 passes, 16 trajectory divergences, 12 expected plugin rejections, and four
runner timeouts, so the CRB port improves matrix parity without resolving the
remaining corpus failures.

The current Roman trace was rerun against the pinned library after matching
`mjuu_normvec`'s component-wise quaternion divisions in the principal-axis
solver. The focused mesh-hull/inertia transfer regression and CRB mass-matrix
test pass, but Roman's reset `qacc` gap remains `7.683e-11`, its body inverse
weight gap remains `1.776e-15`, and its checkpoint-10 trajectory values are
unchanged. This rules out that normalization operation as the cause of the
Roman discrepancy; the full-corpus table has not been rerun after this
compiler-level operation-order alignment.

The Roman reset was then compared with its `noslip_iterations=0` variant. With
NoSlip disabled, the primal Newton result is within `8.9e-15` in `qacc` and
the accepted step, which isolates the large normal-run divergence to the
NoSlip pass. The initial continuous-only NoSlip change did not affect Roman,
which uses the discrete integrator.

The discrete NoSlip path now uses the qH backbone diagonal, including the
flex-specific diagonal, and the sparse LDL whitening used for MuJoCo's
`efc_Y`. A direct reset trace compares Rust against native `qH`/`qLD` and
`efc_Y`: factor values differ by at most `1.78e-15`, whitened Jacobian entries
by `2.57e-16`, and Delassus entries by `4.44e-16` (down from `5.55e-16`). The
RHS gap remains `2.05e-15`. Roman still diverges by checkpoint 10 (`qpos[0]`
native `6.66e-6`, Rust `-1.43e-5`). Synchronizing both engines to the same
pre-step state makes the sensitive `[6, 7]` contact witnesses and points
agree, confirming that this contact change is triggered by small accumulated
state drift near a margin. The focused elliptic sliding/spinning/rolling
regression and full combined suite pass (312 passed, 4 ignored); the NoSlip
matrix/RHS rounding path remains under investigation.

The NoSlip residual reduction was also aligned with dense `mju_dot` semantics:
zero entries retain their original column positions in the four-lane sum. The
Roman trace confirms the native `efc_AR` path is dense (its sparse row pointers
are null), so this is the correct reduction for that model. A focused unit test
now distinguishes this from compacting numeric zeros. It does not reduce the
reset `qacc` gap or checkpoint-10 divergence, and therefore rules out this
reduction detail as the remaining Roman cause. The combined Rust/FFI suite
passes after this change (312 passed, 4 ignored).

Roman's NoSlip-disabled Newton state was then used to isolate primal force
initialization. Feeding Rust's `J*qacc - aref` residual vector into upstream
`mj_constraintUpdate` reproduces the Rust force vector exactly, ruling out the
elliptic force conversion. The native and Rust sparse Jacobian column patterns
also match on the inspected rows, while their coefficients differ by up to
`2.78e-16`; applying upstream `mj_mulJacVec` to Rust's exact `qacc` still leaves
a residual gap up to `1.35e-15`. This points the remaining difference to
Jacobian value construction/reduction rather than the force formula.

Rust's rotational point Jacobian now follows upstream `mj_jac`'s operation
sequence: form `cdof` at the subtree COM, then translate to the point. The
combined suite remains green (312 passed, 4 ignored), but this operation-order
port did not close Roman's reset `qacc` gap (`7.68e-11`) or checkpoint-10
trajectory divergence. The new trace helpers retain the force-conversion,
same-acceleration residual, and sparse-pattern comparisons for follow-up.

The follow-up compared kinematic inputs directly: Roman's subtree COM and
spatial DOF vectors (`cdof`) are bit-identical to native. The remaining
coefficient gap was in the contact frame projection. Porting MuJoCo's explicit
3D projection and reciprocal-scale tangent construction made the inspected
Jacobian rows match bit-for-bit and made native `mj_mulJacVec` on Rust's `qacc`
match Rust's residual on those rows. Normalizing and replacing the contact's
normal vector itself caused a legacy URDF CCD differential regression, so the
Rust constraint keeps the narrowphase normal while using the upstream tangent
and bitangent construction. Roman's reset `qacc` gap is now `3.52e-11`; its
checkpoint-10 trajectory still diverges (maximum `qpos` difference `2.15e-3`).
The combined suite passes again (312 passed, 4 ignored). The remaining Roman
error is now concentrated in the primal Newton acceleration and NoSlip force
update, rather than contact Jacobian construction.

The reference sparse LDL implementation clamps pivots below upstream's
`mjMINVAL` before inversion, matching `mj_factorI`. Mesh-derived geom inertia
now uses MuJoCo's equivalent-box formula rather than multiplying its
moment-per-volume values directly. This makes Roman's body-1 compiled inertia,
sparse mass input, complete LDL factor, and all reference body weights match
the native backend bit-for-bit. The discrete constraint path also follows
upstream's solref product order and divides `R` by the implicit factor; Roman
elliptic rows 0–5 now match native `diagA`, `R`, and `D` exactly. The combined
suite passes (312 passed, 4 ignored).

Roman still does not have trajectory parity. Its reset `qacc` gap is
`4.18e-11`; the maximum inspected Newton-gradient gap is `9.09e-13` at DOF 49.
The largest remaining Jacobian coefficient gap is `2.22e-16` on contact 45,
whose contact normal differs by a few bits after mesh-face clipping. The
checkpoint-10 maximum `qpos` gap is currently `1.86e-3` (the earlier
`2.15e-3` measurement predates the inertia and regularizer fixes). The native
and Rust contact counts begin to diverge at step 2, so this normal/Jacobian
rounding remains capable of changing later contact branches.

For contact 45 (geoms 13 and 14), the compiled mesh face lists and polygon
normals match bit-for-bit. The clipped contact point and distance also match;
the remaining difference is in the final normal, which differs by roughly
`2e-16`. That narrows this branch to witness construction/normalization during
multi-contact generation rather than mesh compilation or face-normal data.

The NoSlip implementation now follows MuJoCo's regularization operation order:
it accumulates `0.5 * force * force * R`, forms the residual from `AR`, then
subtracts `R * force`. Rust had evaluated the equivalent regularized matrix
directly and divided by its diagonal for friction-loss updates. The combined
native/Rust unit suite passes (312 passed, 4 ignored), but Roman's reset qacc
gap and step-2 trajectory divergence are unchanged. This removes those
NoSlip arithmetic differences as the cause of the remaining Roman drift.
At reset, the largest force gap is contact 84's tangential row 253: its
pre-update residual differs by `2.16e-12`, and the final force by `1.38e-10`.
Calling upstream `mju_QCQP2` with Rust's captured inputs returns the same
friction force bit-for-bit as Rust, which points the remaining contact-force
gap to the residual or Delassus inputs rather than the QCQP2 solver.

The mesh face-face clipping port now follows `witnessOnFace`'s signed
operation order directly: it dots the projected witness delta with the
incident face normal, then constructs the second witness using the negated
distance. This is more faithful to upstream than computing the equivalent dot
against a negated axis. The Roman contact normal and trajectory measurements
did not change, so this arithmetic discrepancy was not the remaining source
of that case's drift. The collision witness/normal mismatch remains open.

The corpus trajectory comparison now checks every contact's position, normal,
and distance with a `1e-12` absolute/relative bound at every checkpoint.
Previously it checked only contact count, geom IDs, exclusion, and an
approximate distance. The detailed trace also prints any bit-level contact
difference. Roman's first such difference is reset contact 6 (geoms 3 and 4):
the normal's second component is `-0.223306289248455664` upstream and
`-0.223306289248455608` in Rust; position and distance match. This face-face
mesh contact gives a reproducible narrowphase target even though its error is
below the trajectory comparator's tolerance.

For the discrete Newton repro, sphere-versus-flex-triangle contact used
nalgebra's component-wise `try_normalize` after separately measuring the
distance. Upstream's `sphereTriangle` calls `mju_normalize3`, which computes
the length once and multiplies all components by its reciprocal. The Rust
path now follows that sequence. The initial contact point and distance match
the FFI output bit-for-bit, the normal is within `2.5e-16`, and the reduced
native/Rust trajectory regressions pass. A focused differential test locks in
this witness behavior.

The NoSlip friction-loss sweep now mirrors the pinned solver's inverse-diagonal
update and improvement expression, including its interval-clamp branch order
and division by the cached inverse diagonal. This removes an algebraically
equivalent but differently rounded multiplication from the Rust path. The
combined native/Rust suite passes (314 passed, 4 ignored), including the
cross-backend NoSlip regressions. Replaying `arch/roman.xml` against the pinned
4.0.1 library still fails at checkpoint 10 with the same `qpos[0]` values
(`6.658578187556e-6` native, `1.704187004114e-4` Rust), so this operation-order
alignment does not resolve the Roman force-residual discrepancy.

The rigid-body bias accumulation now sums each DOF's body wrenches before
projection and uses MuJoCo's six-component `mji_dot6` reduction order. On the
Roman reset this brings the maximum `qfrc_bias` difference to zero. The ordinary
rigid-body smooth solve also now uses the ported tree-structured sparse LDLᵀ
factor/solve path. With that path, Roman's `qacc_smooth` matches bit-for-bit and
the maximum `efc_b` difference falls to `8.88e-16`; the constrained reset
`qacc` gap remains `4.18e-11`. The LDLᵀ route is limited to models without
flexes because applying it to the effective-metric flex path caused six
regressions. Restoring that path returned the combined test suite to 314
passes, with four ignored tests; the three public API tests and doctests pass.
Roman's remaining force delta is downstream of identical contact-84 Jacobian
rows, right-hand-side entries, and local Delassus block, so the next target is
the global NoSlip residual reduction and the primal force state entering that
pass.

The Roman face-face contact normal discrepancy came from comparing different
stages of MuJoCo's contact pipeline. `mjc_ccd` normalizes its witness normal;
`mj_setContact` then calls `mju_makeFrame`, which normalizes the stored frame
normal again. Rust now mirrors that second normalization for native-CCD
contacts before building contact rows. Roman reset contact normals 44 and 45
now match the FFI output bit-for-bit. The reset acceleration gap moved from
`4.177e-11` at DOF 124 to `3.821e-11` at DOF 130, so this fixed the contact
normal discrepancy but not the remaining solver drift. The normalization is
limited to the native-CCD path; the legacy URDF CCD trajectory regression
continues to pass. The combined suite passes with 314 tests, 4 ignored, plus
three public API tests and four doctest checks.

Contact friction-frame construction now consumes that already-normalized
native-CCD normal directly. The prior Rust path normalized it once more while
building tangents, unlike `mju_makeFrame`. With NoSlip disabled, Roman's reset
acceleration gap is now `6.91e-15` (previously `1.60e-14`) and accepted Newton
steps differ by at most `5.33e-15`. With NoSlip enabled, reset `qacc` still
differs by `5.12e-11`; the remaining discrepancy is in the contact-force
solve. The combined suite passes with 316 tests, 4 ignored, three public API
tests, and four doctest checks.

The line-search curvature guard now matches `PrimalEval`: upstream replaces
curvature only when it is non-positive, while Rust previously also clamped
positive values below `mjMINVAL`. A regression covers positive curvature
below that threshold. The combined native/Rust suite passes with 317 tests,
four ignored tests, three public API tests, and four doctest checks.

A fresh Roman corpus run passes source compilation, metadata, and both MJB
transfer directions; the Rust source and native-MJB trajectories still fail
at checkpoint 10, while the Rust-MJB trajectory passes. At the sensitive
pre-step state, copying native `qpos`, `qvel`, and warmstart into Rust yields
identical contacts for the inspected geoms 6/7 pair and a next-step `qacc`
gap of `4.66e-11`. The unsynchronized run begins with a `5.12e-11` reset
acceleration gap and later changes that near-margin pair's collision branch.
The line-search clamp correction does not account for the Roman NoSlip force
discrepancy, which remains unresolved.

The island line-search reductions were initially changed to preserve global
DOF lane positions. That was based on treating the vectors as full-model arrays.
Inspection of the pinned solver shows that `PrimalPointers` packs each island
into local buffers and sets the solver's `nv` to that island's DOF count, so
the reductions must use compact island order. The old global-lane regression
therefore encoded the wrong expectation and was replaced with a packed-order
test that also compares against upstream `mju_dot`.

The 100-step `sleep/dominos.xml` source trajectory was rerun after restoring
packed island reductions and passes. Its islands include global starts at DOFs
6, 12, 18, and onward, exercising the mapping from global DOFs to local solver
buffers while comparing the Rust path against the pinned FFI backend.

NoSlip's pyramid and elliptic contact updates now form QCQP right-hand sides
with MuJoCo's `mju_dot` reduction, and evaluate block cost changes using the
same matrix-vector reduction order as `costChange`. The native QCQP and full
combined suites pass (318 tests, four ignored, three public API tests, four
doctest checks). Roman's reset `qacc` gap remains `5.12e-11` with the same
primal line-search improvement differences, confirming this NoSlip operation
order was not the source of its initial force discrepancy.

A new kernel differential feeds identical mass-matrix values and a sensitive
vector to Rust's sparse Newton `M*v` implementation and MuJoCo's FFI kernel;
the outputs match bit-for-bit. This verifies the primal mass product in
isolation, though it does not establish equality of all line-search inputs or
solve the Roman discrepancy. The combined suite now passes 319 tests, four
ignored, three public API tests, and four doctest checks.

The discrete `plastic/roller.xml` trace found a rounding-order difference in
the effective `qH` diagonal. MuJoCo accumulates the base diagonal and then adds
the assembled flex diagonal; Rust had added each flex contribution directly
to the base. Rust now tracks flex diagonal additions separately and forms `qH`
in upstream order. On roller, the full `qH/qLD` factor and `qacc_smooth` now
match bit-for-bit, while the assembled flex metric also compares bit-for-bit.
The constrained reset acceleration still differs by `2.84e-14`, and the
second CG improvement remains one ULP apart; by step 4, the maximum acceleration
gap is `2.80e-9`. A small interpolated-grid regression now requires bitwise
equality for both the full `qH` factor and effective preconditioner. The same
roller differences occur in debug and release test profiles, and the parity
trace reports the first differing factor entry for future cases.

The [pinned 4.0.1 solver source](https://github.com/google-deepmind/mujoco/blob/4ed093a9f06b170bd1564942fa37e1bb907d93e3/src/engine/engine_solver.c#L1070-L1142)
sets an island context's `nv` to `island_nv` and points its state vectors at
packed island buffers. The Hager–Zhang reductions at
[lines 3443–3484](https://github.com/google-deepmind/mujoco/blob/4ed093a9f06b170bd1564942fa37e1bb907d93e3/src/engine/engine_solver.c#L3443-L3484)
therefore use compact island order too. Rust now uses compact reductions for
both CG and primal line-search norms, slopes, and curvature. The roller island
contains two contiguous DOFs, so this correction does not by itself explain
its remaining one-ULP difference.

The `plastic/torsion.xml` reset mass-matrix gap was traced to world-space
inertial centers: Rust used quaternion point transforms where MuJoCo's
`mj_comPos` uses the body rotation matrix and then adds the body position.
Rust now follows that operation order in subtree-center and CRB assembly. The
reset subtree centers, `qM`, sparse reference-factor input/factor, body inverse
weights, and `dof_M0` match the pinned backend bit-for-bit. The CRB differential
test now requires bitwise equality. The 100-step torsion trace still shows
later solver/trajectory drift (at step 100, the largest `qpos` gap is
`6.00e-6` and the largest `qacc` gap is `2.34e-2`), so the corrected reset
mass assembly does not close this model's trajectory parity.

Rust's primal line search now also groups rows in MuJoCo's `PrimalEval` order:
equalities, friction-loss rows, then limits and contacts. A focused unit test
checks this packing rule. Re-running the torsion audit still fails at checkpoint
10 with the same `qvel[1]` difference (`5.06e-7`), and its first island's
equality/contact rows were already in that order. The remaining early CG
line-search cost discrepancy therefore needs to be traced within row cost
arithmetic or reductions; grouping alone does not explain it. The reset trace
shows both solvers use 66 iterations on the first island and their first two
improvements match. At CG iteration 2, both use two line-search evaluations,
but upstream reports improvement `2.31094442186531114e3` while Rust reports
`2.31094442186531205e3`. This isolates the first observable solver mismatch to
the line-search result before later CG directions amplify it.

The rigid-body Rust CG preconditioner now gathers the upstream global sparse
`qLD` factor into each island and solves it with the Rust `mj_solveLD` port,
matching `PrimalPointers`' `mju_blockSparse`/`mju_gather` setup. This replaces
the island-local Cholesky preconditioner. The torsion reset trace still reports
the same first improvement mismatch, so the preconditioner path alone does not
close the line-search gap. Rust-only tests pass 88/88 and the combined
Rust/FFI library suite passes 320 with four ignored after this change.

The CG line search now also computes the rigid-body `Mv` with the packed
island matrix and search vector, following MuJoCo's compact `mju_mulSymVecSparse`
context. The native differential test feeds both kernels the same mass matrix
and checks a three-DOF island against an independent body bit-for-bit. The
torsion reset trace still has the same iteration-2 improvement delta, so the
compact multiply is now covered but is not the remaining source.

A fresh `plastic/torsion.xml` trace forces native qpos, qvel, activation,
plastic state, and flex positions into Rust before the reset forward solve.
Those inputs and the resulting smooth acceleration match exactly. The mass
matrix, contact Jacobian, reference accelerations, and constraint metric
diagonal also match exactly, while the final constrained acceleration differs
by `1.69e-8` and contact force row 25 differs by `4.99e-9`. The solver takes
the same 66 and 51 iterations on its two islands; the first recorded CG line
search improvement difference is at iteration 2. This localizes the current
torsion discrepancy to the primal CG solve after matching its compiled model,
state, and smooth dynamics inputs.

The same reset was rerun with the CG iteration budget capped at 1, 2, 3, and 4.
After matching the covered-flex diagonal accumulation order, native and Rust
accelerations match exactly at budgets 1 and 2, then differ by at most
`7.11e-15` and `1.20e-10` at budgets 3 and 4. The solver statistics report
identical scaled gradients through the first three updates. This narrows the
remaining roundoff difference to the subsequent CG direction or line-search
update; the fix reduces but does not eliminate the torsion trajectory gap.

The budget probe also compares constraint forces. At budget 2, qacc matches
bit-for-bit, but native and Rust force outputs differ by `6.82e-13` at
frictionless contact row 24. The recomputed row residuals and `D` values match;
at budget 3, row 25 differs by `3.98e-13`, and by budget 4 its force gap is
`3.49e-11` as qacc first separates. An experiment changed Rust's primal cache
to store `J*qacc - aref` directly, matching MuJoCo's residual representation.
It increased the final budget-66 acceleration gap from `1.69e-8` to
`8.82e-8` and caused an existing URDF CCD differential test to fail, so that
change was reverted. The first differing line-search input or update remains
unidentified.

After this packed-order correction, Rust-only passes 90 tests, native-only
passes 25, and the combined Rust/FFI suite passes 322 with four ignored. Each
configuration also passes the three public API tests and all four doctest
checks. The 100-step dominos replay passes; Roman reset remains at a
`5.12e-11` acceleration difference, and roller reset remains at `2.84e-14`.

## Full audit after the CG and transpose-accumulation changes (2026-12-13)

The complete 126-entry audit ran against the pinned 4.0.1 library and model
checkout with a 300-second per-case timeout. It recorded 86 entries passing all
stages, 12 expected rejections for upstream plugins outside the supported
builtin set, and 28 trajectory mismatches. There were no source-compilation
rejections or runner timeouts. The upstream group had 65 complete passes, 12
expected plugin rejections, and 24 trajectory mismatches; the repository
release group had 10 passes and four trajectory mismatches; all 11 reduced
reproductions passed. The detailed outcomes are in
[`mujoco-parity-latest-results.tsv`](mujoco-parity-latest-results.tsv).

The combined core suite now passes 322 unit tests, three public API tests, and
four doctest checks (four unit tests are intentionally ignored). The discrete
effective-metric product now carries MuJoCo's direct `efm_diag` separately
instead of recovering it solely from a dense matrix difference, and filters the
subtraction remainder when the assembled diagonal is exactly `M + efm_diag`.
A damping/spring regression now requires bitwise equality with the upstream
effective-metric product. A regression also verifies the compiled-row scatter
order for `Jᵀf`. These changes do not complete trajectory parity:
`plastic/torsion.xml` still first diverges at checkpoint 10, but the focused
checkpoint-10 `qvel[0]` error fell from `2.22e-6` to `3.46e-7`. An earlier CG
budget trace showed the first material mismatch after the first two
acceleration updates; the latest trajectory still needs a same-state trace
after the transpose-accumulation change. The full report also shows a small
improvement for `plastic/roller.xml` at checkpoint 100; no first-outcome
regressions appeared in the 126-case comparison against the preceding audit.

## Full audit after sphere tangency parity (2026-12-13)

The 126-entry audit now records 88 complete passes, 12 expected rejections for
upstream plugins outside the supported builtin set, and 26 trajectory
mismatches. No source-compilation rejections or runner timeouts occurred.
The upstream group has 67 passes, 12 expected plugin rejections, and 22
trajectory mismatches; the release group has 10 passes and four trajectory
mismatches; all 11 reduced reproductions pass. This is two more complete
passes and two fewer trajectory mismatches than the preceding full audit.

The sphere-sphere narrowphase now follows MuJoCo's inclusive squared-distance
test, preserving contacts at exact tangency. This resolves the reset contact
gaps and all audited trajectories for `flex/basket.xml` (78 contacts) and
`replicate/newton_cradle.xml`. The regression covers exact tangency and the
first excluded distance. The combined suite passes 323 unit tests, three
public API tests, and four doctest checks (four unit tests are intentionally
ignored). See the refreshed
[`mujoco-parity-latest-results.tsv`](mujoco-parity-latest-results.tsv) for all
126 outcomes. The Rust-only configuration also passes 91 unit tests, three
public API tests, and four doctest checks.

### Historical diagnosis before SAP candidate filtering

A reset-only trace against the current code still finds one extra bag contact:
upstream has 60 flex contacts, while Rust also reports sphere pair `[4, 5]` at
zero distance. The source trajectory agrees after reset, but the corpus audit
fails at checkpoint 0 on the contact count. A two-sphere fixture with radius
`0.035` at exact tangency produces no upstream contact, while a replicated
45-sphere fixture produces 78 upstream contacts that the inclusive Rust
cutoff matches. The cutoff therefore remains sensitive to the model geometry
and this one-contact bag mismatch is unresolved. The replicated-sphere and
IPC pair-order regression tests pass; the full library suite currently passes
325 tests with four ignored.

The bag pair trace rules out several suspected causes: the native and Rust
models agree bit-for-bit on both geom world positions and agree on the sphere
radius (`0.035`) and zero margin. Both native bodies also have the same parent,
weld ID, six DOFs, and collision masks (`contype=1`, `conaffinity=1`); the
native exclusion table does not contain the pair. This points to candidate-pair
generation: MuJoCo 4.0.1 first builds body/flex candidates using its
covariance-aligned sweep-and-prune broadphase, while the Rust contact collector
at that point enumerated geom pairs directly. The upstream broadphase also sorts
its primary-axis endpoints as `float`, which can affect boundary pairs.

## Rigid body broadphase candidate follow-up (2026-12-13)

The Rust contact path now constructs MuJoCo's covariance-aligned frame using a
port of `mju_eig3Tol`, builds body bounds from the compiled geom AABBs, and
applies the upstream sweep-and-prune endpoint ordering (including its `f32`
primary-axis values) before rigid geom narrowphase. The focused reset audit now
reports 60 contacts on each backend for `flex/bag.xml`, 78 on each backend for
`flex/basket.xml`, and 3 on each backend for `replicate/newton_cradle.xml`.
The standalone 45-sphere replicated tangency regression still passes. The
bag's full Rust-source trajectory stage passed in the non-trace audit, but the
native MJB trajectory stage exceeded the 180-second worker limit. The basket
and cradle checks were reset-only. These results do not establish full MJB
trajectory parity for the three models.

Primitive, mesh, and heightfield AABB audits also pass end to end for
`box_margin.xml`, `interpolated_mesh.xml`, and `sloped_heightfield.xml`.

Rigid contact collection now iterates the broadphase body-pair set before
testing attached geom pairs, instead of scanning every geom pair and rejecting
most afterward. With this path, the full Rust-source trajectory audit for
`flex/bag_hoop.xml` passes; that case's native MJB trajectory still exceeds the
180-second worker limit. The box, mesh, and heightfield corpus regressions also
continue to pass all audit stages.

Flex self-collision candidate generation now builds padded element AABBs and
uses the upstream largest-axis choice, `f32` SAP endpoint ordering, and one
million candidate cap. The native line-flex self-contact differential passes.
The audited `flex/coil.xml` and `flex/drape.xml` trajectory differences remain
at their previous checkpoints, so this matching candidate implementation did
not resolve those solver/contact trajectory gaps.

Cross-flex contact generation now also sweeps expanded element bounds before
narrowphase, preserving the previous lexicographic pair order. Its focused
unit test compares every emitted pair against the former Cartesian range
predicate over sparse flexes. This removes the all-elements-by-all-elements
scan when two flexes are spatially separated; full trajectory parity remains
to be re-audited. A focused 4.0.1 audit is now runnable against a clean model
checkout. It confirms that all five compile/metadata/MJB stages pass for
`flex/coil.xml`, while the same three trajectory mismatches remain at
checkpoint 10 or 100. The reset trace narrows the initial difference to a
`1.19e-13` passive-force delta and a `1.26e-11` smooth-acceleration delta; the
mass matrix and contact geometry match to roundoff. Splitting flex spring and
Rayleigh force accumulation to follow the upstream order, and using fused
multiply-add for the passive flex-contact rank-one force, did not change those
checkpoint failures. They remain open rather than being attributed to
broadphase. After these computation-order changes, the combined core suite
passes 326 unit tests, three public API tests, and four doctests (four unit
tests are intentionally ignored).

This is an incremental broadphase implementation: rigid body pairs use the
ported geom AABBs, and flex/geom narrowphase now uses conservative world-axis
body-flex bounds to avoid testing spatially separated pairs. The flex bounds
are not yet computed in MuJoCo's covariance frame or integrated into the same
SAP sweep, so broadphase ordering and performance are not yet 1:1.

## Full audit with speculative broadphase sweeps (2026-12-13)

The strict 126-entry audit against the pinned MuJoCo 4.0.1 reference completed
with 90 entries passing every stage, 12 expected rejections for plugins outside
the builtin set, and 24 trajectory mismatches. There were no source compile
failures or worker timeouts. Compared with the preceding full audit, two
trajectory failures are now complete passes (`flex/bag.xml` and
`flex/bag_hoop.xml`), with no remaining first-outcome regressions.

The audit caught a missed speculative baseball/bat collision in
`speculative/flipper.xml`: native body bounds include each geom's translational
and rotational sweep over the timestep. The Rust covariance SAP now expands
the geom AABBs by those swept intervals. The focused flipper audit and the full
corpus both pass it. The broadphase also now preserves MuJoCo's zero-valued
override-margin sentinel, which falls back to the geom margin and gap.

The strict audit with the leaf OBB and static-body filters completed again
with 90 entries passing every stage, 12 expected builtin-plugin rejections,
and 24 remaining trajectory mismatches. The aggregate count is unchanged, but
the changed coverage is material: Robocasa now has the same 126 initial geom
contacts on both engines (its trajectory still diverges at checkpoint 100),
and the earlier Stonehenge, speculative chain, and flipper contact regressions
pass again. The audit recorded one 300-second worker timeout during
`plastic/clay.xml`'s native MJB trajectory stage. An isolated retry completed
that case in 332 seconds, with the same checkpoint-100 trajectory mismatches.
Results are in
[`mujoco-parity-latest-results.tsv`](mujoco-parity-latest-results.tsv).

The Rust rigid narrowphase now applies MuJoCo's leaf `mj_collideOBB` test to
geom AABBs before discrete collision generation, with a one-ULP allowance for
exact touching bounds. This removes the 14 extra Robocasa box pairs while
preserving Stonehenge's exactly touching stones. The OBB gate does not suppress
swept speculative contacts. Static-static body pairs are filtered using the
DOF count on the weld representative, matching upstream's `filterBodyPair`.
Focused audits for Robocasa, Stonehenge, speculative chain, and flipper verify
these cases; the full corpus audit also completed with no timeouts.

A focused `replicate/particle_free2d.xml` trace provides a concrete example of
the remaining solver sensitivity. At the reset solve, both engines use the
same iteration counts on all 12 islands. Their recorded improvement sequences
first differ by a few ULPs (maximum absolute difference `5.82e-11` for an
improvement near `7.48e4`); the first island's second improvement is
`0.7617127014994238` in native and `0.7617127014994232` in Rust. At checkpoint
10, the reported state remains close (`qpos` max gap `5.42e-11`, `qvel` max
gap `3.48e-10`), but a near-zero z component of contact 2's normal has opposite
signs. The contact position z values then differ by `5.86e-8`. This case
passes the current audit tolerances, so it is diagnostic evidence of a
roundoff-sensitive branch rather than one of the 24 remaining corpus failures.
The source-level CG and line-search algorithms have been compared, but the
first differing floating-point input or operation has not yet been isolated.

With the pinned library path set through `MUJOCO_CORE_LIBRARY`, the crate suite
passes 331 unit tests, three public API tests, and four doctests (four unit
tests are intentionally ignored). The requested parity remains incomplete:
24 audited trajectories still differ, and the flex/body broadphase remains a
separate conservative world-axis pass rather than MuJoCo's unified covariance
SAP.

## Flex/body candidate bound follow-up (2026-12-13)

Rust now computes per-geom world AABBs and per-flex vertex bounds expanded by
the flex radius, rod-box padding, and mixed contact margin. It admits a
body/flex pair when at least one collidable geom on the body overlaps the flex
bounds; world-body pairs stay unconditional, and plane contacts remain in
their dedicated path. Flex/geom narrowphase skips pairs absent from this
candidate set. Unit tests cover a nearby pair and a separated pair. The
`flex/basket.xml` audit passes all three trajectory paths through checkpoint
100 with the bound filter active. The latest 42-entry flex-corpus audit reports
35 full passes, one expected SDF-plugin rejection, four trajectory mismatches
(`belt.xml`, `coil.xml`, `curved_rods.xml`, and `drape.xml`), and two runner
timeouts (`bag.xml` and `bag_hoop.xml`). The four mismatches retain their
previous first-difference signatures. Retrying the two timed-out cases with a
240-second per-stage limit let the Rust source trajectories pass, but then
timed out on later Rust/native MJB trajectory stages. These are unresolved
runtime audit results, not parity passes. The report is
[`mujoco-parity-flex-body-results.tsv`](mujoco-parity-flex-body-results.tsv).

## Effective-metric solver follow-up (2026-12-13)

The qH sparse-LDL effective-PCG path is now selected only when a specialized
direct-sheet factor was not built. This preserves the direct-sheet metric at
iteration limits. PGS no longer enters effective PCG solely because of tendon
couplings; its flex-elasticity path remains eligible. The parity-audit unit
group passes (23 passed, 3 ignored), including the direct-sheet iteration-limit
case and reduced regressions. The full `mujoco-core` suite passes 331 unit
tests, three public API tests, and four doctests (four unit tests are ignored).

`flex/belt.xml` still fails its trajectory audit. A forced identical native
state immediately before step 2 produces matching qacc within `9.38e-13`,
matching constraint force within `8.27e-19`, and matching `Jqacc-aref` within
`3.47e-17`. A separate controlled-forward trace after applying the first-step
controls finds the actual initial divergence before integration: the effective
RHS is bitwise identical (norm squared `1.6e-3`), but smooth qacc differs by
`6.92e-11` at DOF 24. The independently applied effective preconditioners first
differ at DOF 0; at DOF 24 they produce `2.77e-15` natively and `1.23e-14` in
Rust. Physical mass and the recorded discrete diagonal additions match bitwise,
but the first qH factor entry differs by two ULPs (`3.29356020814480094e-2`
native, `3.29356020814480163e-2` Rust). The first-step position update merely
carries an existing solve error (`6.92e-17` in qpos); it does not create it.
The trajectory later grows to `2.36e-5` qpos gap at step 2. Checkpoint 10
differs by `7.83e-7`, and checkpoint 100 by `1.16e-5`. The qH assembly or
factor arithmetic remains unresolved.

### Belt qH factor localization

The controlled-forward audit reports the full qH factor difference count. For
the Rust source, native MJB, and Rust MJB loads, respectively, 34, 6, and 36
of 5,852 factor values differ after following MuJoCo's body-frame block
projection order. Using the already accumulated `M + efm_sdiag` diagonal
directly before adding the flex diagonal reduces factor differences in the
source and native-MJB paths. The Rust-MJB count is unchanged; the trajectory
checkpoints are also unchanged. The source-loaded
trace now compares vertex-flex `efm_K` separately from DER twist terms, which
upstream stores in `efm_sdiag` and rank-one coupling. Across the 801 native CSR
entries and 445 nonzero Rust entries, 165 coordinates differ; the largest
absolute difference is `2.22e-16`. The box-section compiler now carries both
axis rigidities, as `ComputeRodBending` does upstream (including equal rigidities
for circular sections). The source-loaded belt has bit-identical compiled rod
parameters. The current controlled-forward trace reports two differing qH
diagonal inputs and four differing factor values. The belt source
trajectory still first diverges at checkpoint 10 with qpos[0] native
`-2.273099644040e-6`, Rust `-1.490775118322e-6`; controlled first-forward
qacc differs by `6.92e-11`. The cause remains unresolved. Rebuilding the qH
diagonal in upstream order for MuJoCo's covered simple triples did not remove
the trajectory divergence.

The new qH component trace localizes the diagonal input differences to flex
stiffness: belt mass and `efm_sdiag` match bit-for-bit, while `efm_K` differs
at the compared diagonal entries by up to a few ULPs. Pinned MuJoCo source in
`mj_rodChain` accumulates the two adjacent material-frame contributions
side-by-side as `k1*m1[c]*m1[d] + k2*m2[c]*m2[d]`; Rust now follows that
operation order. Rust also now forms the discrete scale as `h*h + h*damping`
and computes the rod hinge binormal/Jacobian in MuJoCo's scalar sequence.
Those source-order changes leave the current dense-flex metric comparison
unchanged: 28 of 801 native CSR entries differ, with a maximum absolute
difference of `2.22e-16`. The controlled qH trace still reports two differing
diagonal inputs and four factor entries. In the current trace 6 of 342
rod-chain `Wk/Wd` values differ
by at most `2.22e-16`; body transforms, qpos0, joint axes, twist angles, and
plastic state match bit-for-bit. The material-frame rod test passes, but the
belt still fails at checkpoint 10. The remaining two qH diagonal differences
are 1–2 ULPs; the resulting controlled qacc gap is `6.92e-11`. Rod-chain frame
transport or the block scatter into articulated coordinates remains to be
isolated. The clamped-root runtime path now recomputes the root director from
qpos0 and the current body pose as upstream does; this does not change the
belt's current metric or factor differences.

## Belt material-frame and qH follow-up (2026-12-14)

The belt trace now compares the frames returned by `mj_rodChain` with the
frames constructed by the Rust engine. The mismatch was in normalizing each
edge tangent: Rust used nalgebra's norm and vector division, while MuJoCo uses
the scalar `mju_norm3` sum followed by multiplication by the reciprocal norm.
Porting that operation order, together with scalar `mju_makeFrame`, parallel
transport, and cross-product operations, makes all 138 frame values bitwise
identical. The flex vertex positions already matched bit-for-bit. This closes
the previous rod weight discrepancy: all 342 `Wk/Wd` entries now match, as do
the two qH diagonal inputs and all 5,852 qH factor entries.

The belt trajectory still fails at checkpoint 10 with qpos[0] native
`-2.273099644040e-6`, Rust `-1.490775118322e-6`. A controlled identical-state
forward still reports a `6.92e-11` smooth-qacc gap, while the effective RHS,
physical mass, qH factor, and qH diagonal now match. The remaining mismatch is
in effective-preconditioner application; full belt trajectory parity remains
unresolved. The audit harness retains the rod-frame trace to guard this
regression.

## Belt twist preconditioner follow-up (2026-12-14)

The effective preconditioner also performs MuJoCo's exact tridiagonal solve on
isolated rod twist chains after the qH solve. Rust now identifies eligible
chains from the sparse mass factor and kinematic tree structure, then applies
the same tridiagonal LDL recurrence during initial and subsequent PCG
preconditioning. For the belt, all 19 twist-DOF preconditioner outputs now
match upstream bit-for-bit. The audit's first trajectory mismatch moves from
checkpoint 10 to checkpoint 100. At the controlled forward, the largest
reported qacc difference is `2.55e-11` at twist DOF 75. The remaining
preconditioner differences begin at rigid-body DOF 0 (native
`3.52109644271677406e-15`, Rust `9.72053477606906680e-15`). A direct call to
upstream `mj_solveLD` and the Rust qH sparse solve produce bit-identical
vectors for the same RHS, so this residual is not in the qH LDLᵀ solve. The
upstream effective-preconditioner path can additionally use its specialized
`effChol` flex-block factor before applying the rod twist solve; reproducing
that block selection and solve is the next unresolved step. This does not
establish full belt parity.

## Belt effective-flex factor ordering experiment (2026-12-14)

Changing only the scalar coordinate permutation inside the dense Rust flex
Cholesky (from reversed xyz within each reversed vertex to xyz) leaves the
controlled-forward preconditioner discrepancy unchanged: the first difference
remains at rigid-body DOF 0 (`3.52109644271677406e-15` native versus
`1.73935166398192496e-15` Rust), and the maximum controlled qacc gap remains
`2.55e-11`. The belt checkpoint-100 candidate qpos changes from
`1.427324834784e-5` to `3.770446684671e-6` against native `2.374316632998e-5`,
so the alternate ordering makes the trajectory gap larger. The experiment was
reverted. This rules out a simple within-vertex permutation as the remaining
cause; the next implementation needs to reproduce the upstream sparse block
assembly (including diagonal compensation for omitted stiffness blocks) and
its blocked factor/solve arithmetic.

A first attempt to add that compensation built allowed block pairs from compiled
flex edges and rod hinges, then applied reverse-order symbolic fill. It improved
the controlled preconditioner at DOF 24 (`1.88e-15` Rust versus `2.77e-15`
native, from `1.43e-15`), but left the first mismatch at DOF 0 essentially
unchanged and worsened the checkpoint-100 qpos gap (`1.20e-5` versus
`9.47e-6`). That approximation was reverted: its symbolic pattern does not yet
match MuJoCo's `effCholBegin` graph construction and blocked row layout. The
experiment confirms that factor input compensation alone is insufficient; the
symbolic ordering and block numeric/solve path need to be ported together.

## Belt blocked effective-flex factor port (2026-12-14)

The Rust effective-flex path now uses the native flex vertex order, derives the
allowed 3×3 block graph from flex edges and the exact rod hinge spans, applies
symbolic fill, assembles dropped-block diagonal compensation, and ports the
reverse-order blocked numeric factor and two-pass blocked solve. MuJoCo's
applicability rules are also represented in the compiled flex metadata so
interpolated, grid, and volumetric cases keep their native path. The reduced
interpolated-flex regression passes again.

On `flex/belt.xml`, model/MJB phases 0–4 pass, and all 5,852 qH factor entries
and the direct qH solve still match bit-for-bit. The controlled-forward qacc
gap remains `2.55e-11`; the first effective-preconditioner difference is DOF 0
(`3.52109644271677406e-15` native versus `2.09489476527930916e-15` Rust), and
at DOF 24 it is `2.77e-15` versus `4.82e-15`. The trajectory gap at checkpoint
100 has fallen from `9.47e-6` to `8.68e-7` qpos, but it still fails parity. The
remaining work is to match the sparse symbolic pattern/assembly accumulation
and numeric descendant update order exactly; this port is progress, not a
claim of full parity.

The follow-up factor audit established that the remaining belt factor issue was
the mass source: during the discrete solve, `Data::mass` is the assembled
effective metric (`M + K`), while upstream `effCholFill` combines physical `M`
with `K`. The Rust flex factor now receives physical mass explicitly. The belt
factor matches all 5,852 entries bit-for-bit, and the controlled-forward qacc
gap remains `2.55e-11`; the long trajectory still fails at checkpoint 100
(`qpos[0]` native `2.374316632998e-5`, Rust `1.939810900744e-5`). Thus this fix
closes the local factor mismatch, not the trajectory discrepancy.

## Discrete CG flex-factor applicability correction (2026-12-14)

The two failing solver parity tests exposed a second applicability issue. The
Rust effective-flex Cholesky candidate set was based on
`discrete_flex_qh_dof`, which also includes ordinary XYZ slider triples. On a
rigid model with a fixed tendon, that path replaced the upstream qH solve for
the slider body with a flex-block solve and lost its cross-body coupling. The
candidate set now must also occur in the compiled flex vertex order before a
flex Cholesky can be built. The flex block continues to use physical mass as
recorded above.

The limited-iteration discrete CG case and the Newton/CG/noslip option parity
case now pass. In the failing CG model, the upstream and Rust qH solve for the
effective-metric RHS are bit-identical once the erroneous flex-block override
is removed. The complete core library suite with the pinned reference library
now passes: 331 passed, 0 failed, 4 ignored.

The belt flex trajectory remains unresolved: phases 0–4 pass, the controlled
forward factor still matches all 5,852 values, and the controlled qacc gap is
`2.55e-11`, but checkpoint 100 has qpos[0] native `2.374316632998e-5` versus
Rust `1.939810900744e-5`. Matching a local factor or a single forward state
does not establish long-horizon parity.

## Rod torsion Jacobian operation order (2026-12-14)

The belt rod torsion row now preserves the physical coefficient `kt` separately
and follows upstream's expressions for both the center Jacobian row
`kb * (inv_left - inv_right)` and effective weight `scale * 2 * kt`. The prior
Rust center row subtracted two already-scaled vectors. On the controlled belt
forward this did not change the 26 flex-metric diagonal differences (maximum
`1.11e-16`) or the first-step qacc gap (`2.55e-11`). It does change later
rod-force evolution: at step 12 the maximum qpos gap is `1.80e-16`. This
source-order correction does not close trajectory parity.

## Grouped flex CSR operator in the smooth solve (2026-12-14)

The Rust effective-metric product now applies simple flex stiffness in grouped
3x3 vertex blocks, following `mj_effMulAdd`'s CSR row accumulation, and removes
those entries from the generic dense-delta pass to avoid applying them twice.
The belt audit still reports 26 flex-stiffness diagonal ULP differences
(maximum `1.11e-16`), identical 5,852-entry factors and identical effective
RHS/preconditioner inputs. On the controlled forward, the native qacc gap is
still `2.55e-11`; applying each engine's effective operator to its own result
leaves maximum residuals of `1.67e-16` native and `2.01e-16` Rust. The
checkpoint-100 trajectory still fails, now first reporting qpos[1] native
`-2.622116959999e-4` versus Rust `-2.595047169909e-4`. The complete core
library suite remains green (331 passed, 0 failed, 4 ignored), but this
operator-order port has not established long-horizon parity.

A focused comparison against the pinned C runtime further narrows the
assembly discrepancy: all 19 rod-hinge Jacobians match bit-for-bit, as do the
per-hinge torsion coefficients and each hinge's nine diagonal stiffness
contributions. The remaining ULP differences therefore enter while multiple
hinge blocks are accumulated into the final sparse flex metric, rather than in
rod geometry or single-hinge stiffness construction.

## Correction: belt flex-metric trace (2026-12-14)

The conclusion above was based on a faulty trace. Rust recorded flex terms as
`combined_metric - base_metric`; subtracting the base introduced rounding that
is not present in the assembled matrix. The trace now reads the actual
`discrete_flex_stiffness` matrix. Compared by row and column with upstream's
`efm_K` CSR matrix, all shared nonzero coefficients match exactly. The native
matrix stores 801 entries and Rust has 445 nonzero entries; the extra native
slots are explicit zeros. Flex-metric coefficient accumulation is therefore
not the cause of the belt trajectory drift.

The trajectory still fails at checkpoint 100 (`qpos[1]` native
`-2.622116959999e-4`, Rust `-2.595047169909e-4`). At step 1, qpos differs by
`2.56e-17` and qacc by `2.55e-11`; through step 12, qpos remains within
`1.39e-16`. The next investigation must compare the remaining force and
integration stages rather than infer a stiffness-matrix assembly error from
the earlier delta-based trace.

## Hyperbolic arch forced-state diagnosis (2026-12-14)

The corpus mismatch in `arch/hyperbolic.xml` first appears as a contact-normal
difference at checkpoint 10 for contact 18, geom IDs `[5, 6]`. A forced-state
probe at the same checkpoint copies native qpos, qvel, and warmstart into Rust.
The two engines then produce bit-identical contact witnesses and all four
contacts for that geom pair. This rules out a narrowphase mismatch at identical
state for this failure. At the preceding forward solve, the largest smooth
acceleration difference is `8.49e-15`; the bias-force difference is
`5.68e-14` at DOF 110, while the mass matrix differs by at most `3.33e-16`.
Thus the contact mismatch follows small articulated dynamics drift, rather than
different contact construction. A trial implementation that replaced the
existing bias projection with a direct spatial RNEA accumulation was worse
(checkpoint 10 moved from contact-only drift to a `1.15e-7` qacc difference)
and was reverted. The parity trace now includes the mismatching contact geom
IDs, and the forced-state probe can target a step with
`MUJOCO_PARITY_TRACE_PRESTEP_AT_STEP`.

## Hyperbolic arch RNE and constraint-solver follow-up (2026-12-14)

The diagnosis above predates the current RNE implementation. After correcting
the top-level body root mapping and using each body's principal inertia
rotation, the Rust engine now uses spatial RNE accumulation for its production
bias force. The combined library suite passes with this path enabled (332
passed, 4 ignored), including a direct free/ball-joint bias-force comparison
against the native engine. On a forced identical state before step 3, the RNE
inputs match to roundoff (`cvel` maximum absolute difference `3.94e-31`; `cinert` and
`cdof` match exactly), and the reconstructed bias differs by `2.47e-32`.

That does not close the trajectory gap. The same-state forward has a maximum
smooth-acceleration difference of `2.22e-16`, while constraint force differs
by `3.07e-10` and qacc by `8.69e-13`. Both engines take three Newton iterations;
their first recorded solver improvement differs by `1.81e-13`. The unforced
audit still first reports a contact-normal mismatch at checkpoint 10 for geom
IDs `[5, 6]`. The remaining hyperbolic discrepancy is therefore in the
constraint-solver result and its later state accumulation, not in RNE bias or
contact generation at identical state.

## Correction: CRB and sparse contact-velocity order (2026-12-14)

The forced-state trace exposed two additional operation-order differences. The
CRB builder now reuses the same spatial `cinert` tensors as RNE rather than
reconstructing them with a separate inertial-center transform. This makes all
entries of the hyperbolic model's full mass matrix bit-identical at the forced
state (the previous trace found 79 ULP differences). Sparse contact velocity
now reduces the stored structural columns, including zero-valued entries, and
dense mode reduces the full row. A four-hinge sparse-contact differential test
checks these row velocities bit-for-bit against native.

After both fixes, the forced state has bit-identical `qM`, `J`, `aref`, contact
position/velocity rows, `R`, `D`, and impedance; smooth acceleration differs by
only `3.94e-31`. The first Newton improvement still differs by `1.83e-13`, and
the constraint force by `2.22e-10`. The unforced checkpoint-10 contact-normal
mismatch is unchanged. The full combined library suite passes: 333 passed, 0
failed, 4 ignored. The remaining local discrepancy is now isolated to Newton
objective/iteration arithmetic after its assembled inputs match.

## Correction: identical Newton warmstart in the forced-state probe (2026-12-14)

The previous forced-state comparison copied qpos and qvel but omitted the
solver warmstart. It therefore did not start both Newton solves from identical
states. The probe now also copies `State::Warmstart`. The RNE velocity port
also groups all three ball-joint and free-joint angular contributions before
adding them to the parent cvel, matching `mj_comVel`'s `mju_mulDofVec` order.
At the forced state, `cvel`, `cinert`, `cdof`, and bias now match bit-for-bit.

With qM, J, aref, contact position/velocity rows, R, D, impedance, smooth
acceleration, and warmstart all matching, the first Newton improvement still
differs by `3.95e-14`; the resulting constraint force differs by `2.76e-10`.
The unforced trajectory remains unchanged and fails at checkpoint 10 on
contact 18's normal for geom IDs `[5, 6]`. The combined library suite passes
(333 passed, 4 ignored). The remaining forced-state difference is now inside
Newton's solve or line-search arithmetic, rather than different physical or
constraint inputs.

## Pinned 4.0.1 elliptic cone arithmetic check (2026-12-14)

The previous section's diagnosis is narrowed by checking the pinned
`4.0.1/src/engine/engine_core_constraint.c`, rather than an older release:
4.0.1 forms the contact Hessian from the normalized tangent vector and reuses
`mu * (N / T)` when adding the tangent diagonal. The Rust implementation now
follows that exact expression order. The native differential test exercises
four middle-cone residuals with different normal magnitudes and tangent
directions; the Rust contact force, Hessian and Cholesky factor match the
pinned library bit-for-bit for all four.

This closes a test-coverage gap but does not close the trajectory mismatch.
With the physical state and warmstart copied before step 3, the first Newton
improvement still differs by `3.95e-14`; the final constraint force differs by
`2.76e-10` and qacc by `8.76e-13`. Since the Hessian differential test now
covers the source-defined cone expression, the next trace should compare the
Newton Hessian assembly/factor solve and the line-search residuals at the first
iteration, before their slightly different residuals produce slightly
different contact Hessians.

## Newton search-vector comparison (2026-12-14)

The forced-state trace now records the full Rust DOF search vector alongside
the input vector passed to MuJoCo's `mju_mulMatVecSparse`. On the first
Newton iteration, those vectors already differ (for example, DOF 1 differs by
about `2.9e-14`) before either engine computes `J * step`. This means the
previously observed `Jv` drift cannot be attributed solely to sparse dot
reduction order. The active gradient rows and residuals inspected in the
probe are bit-identical. A follow-up comparison factors the same Rust-assembled
174-DOF Hessian through the pinned native `mju_cholFactorNumeric`: symbolic
patterns match, but numeric factor entries differ by up to `4.73e-13`. In
reverse factorization order, the first difference appears at row 170, column
169; the earlier row-38 report was the first mismatch found by an ascending
row scan, not the first operation that diverged.
Applying native `mju_cholSolveSparse` and the Rust sparse solve to the Rust
factor produces bit-identical results, so the Rust triangular solve is not the
source of the difference. The first interposer comparison was not a valid
final-Hessian comparison: MuJoCo can factor the base `M + J'DJ` matrix and then
apply elliptic cone terms through sparse Cholesky updates, while the Rust trace
captured its cone-folded matrix. The numeric-factor interposer sees the
cone-inclusive matrix only on MuJoCo's cone-fold path. That comparison is
inconclusive about the complete Newton Hessian and must not be used to
attribute the remaining drift to input differences. Source inspection did
identify a concrete parity gap in base matrix assembly: Rust accumulated each
constraint outer product row by row, while MuJoCo uses
`mju_sqrMatTDSparseNumeric`, including transpose supernodes. Rust now ports that
sparse accumulation order. A differential regression constructs a sparse
Jacobian with shared supernodes, zeros, and a wide range of diagonal weights,
then compares every lower-triangle value to the pinned native kernel bit for
bit. The opt-in factor trace separately asserts exact symbolic pattern,
transpose and supernode parity, plus a scaled `1e-12` numeric-factor bound on a
shared Hessian. Neither check proves trajectory parity; cone folding/update
and full solver-step parity remain open.

## Full corpus rerun (2026-12-14)

The current worktree was audited against all 126 pinned manifest entries in an
optimized combined Rust/native build with a 180-second per-case deadline. Both
backends load 114 supported models; the other 12 manifest entries reject
third-party plugin sources as configured. All 114 supported models pass
metadata checks and both MJB transfer directions. Three slow cases exceeded the
runner deadline during trajectory checks. Among completed trajectory stages,
25 Rust-source runs, 24 native-MJB runs, and 11 Rust-MJB runs fail parity. The
native-MJB and Rust-MJB failure counts each increased by one because
`plastic/paper.xml` now reaches those stages; its results were previously
unavailable. See
[`mujoco-parity-latest-results.tsv`](mujoco-parity-latest-results.tsv) for the
per-model results. The run did not enable `MUJOCO_PARITY_STRICT`, since the
trajectory mismatches and runner deadlines remain unresolved.

## Aligned hyperbolic Newton factor trace (2026-12-14)

The cone-input diagnostic now labels each Rust Newton pass by island and
iteration, which allows it to be paired with the native constraint-update
calls. On the first 84-DOF island pass, contact order and all 56 cone residual
blocks match. A direct trace of the sparse Newton Hessian then shows the native
and Rust 84-by-84 inputs are bit-identical. Their numeric sparse Cholesky
outputs are not: 2,987 of 3,570 lower-triangle values match exactly, with a
maximum absolute difference of `1.08e-11` at the first diagonal (`484.00358520943263`
native, `484.00358520944343` Rust). Rows 81–83 match; the first reverse-order
factor difference appears at row 80. An explicit fused multiply-add variant
made this factor comparison worse and was reverted. This isolates a concrete
remaining solver-kernel difference, but does not yet prove that it accounts
for the full trajectory divergence.

The follow-up split Rust's Hessian structure into upper rows for symbolic
analysis and lower rows for numeric initialization. That split alone left the
first factor trace unchanged. The actual fix was to carry structural support
from the solver inputs through Hessian construction: articulated mass ancestry,
all sparse constraint-Jacobian outer-product supports, and discrete-metric
entries now define the sparse factor input even when a numeric value is zero.
Before using that structure, factorization verifies that it covers every
realized nonzero; islands where the current structural builder misses a
coupling retain the numeric-derived pattern. This guard was needed to preserve
the discrete Newton/no-slip regression in the 4-DOF fixture.
On the aligned 84-DOF case, both the Hessian and Cholesky lower patterns now
match MuJoCo row for row. The numeric factor difference fell to 262 of 3,570
lower-triangle entries, with maximum absolute error `1.29e-13` (previously
2,987 entries were exact and the maximum was `1.08e-11`). The focused trajectory
still fails at checkpoint 10 on `contact[18].normal[1]` with the same reported
values, so exact sparse pattern parity did not close this trajectory mismatch.
Repeating the fused multiply-add experiment with the corrected pattern increased
the factor differences to 635 entries and `1.92e-11` maximum error; that variant
was reverted as well. A follow-up trace compared the transpose-factor
descendant order and LT maps: descendant order is identical, and each native
global L address maps to the same Rust row-local offset. The remaining factor
error therefore occurs in numeric updates after matching Hessian, L, and LT
structure. Rewriting Rust updates as explicit negated-product additions to
mirror the pinned library's vectorized instruction sequence left the same 262
factor entries different; that no-op experiment was reverted.

The direct FFI factor comparator now supplies MuJoCo the same structural-zero
support used by the Rust factorizer. Building its input pattern from numeric
nonzeros had produced misleading symbolic differences. With the corrected
input, the hyperbolic trace has zero mismatches in L patterns, LT descendant
order, LT maps, and supernode sizes. Numeric values still differ, by at most
`1.29e-13` in the 84-DOF trace. The native-backed Cholesky/solve unit test also
passes on dense and sparse fixtures, and a new structural-zero fixture matches
the upstream factor exactly while checking symbolic rows, LT order/maps, and
supernodes. This isolates the remaining solver gap on the hyperbolic model to
numeric factor updates; it does not resolve the model trajectory mismatch.

A forced two-step trace compared every factor value through the native C
numeric kernel. MuJoCo labels a supernode by its highest row, so its size-three
block beginning at row 82 contains row 80; the first Rust trace had labeled the
block by row 80, which initially obscured the correspondence. On the compared
factor, row 80 differs by only about `8e-28`, while row 79, column 74 is the
largest numeric difference: native `-2.93241032900696738e-2` versus Rust
`-2.93241032901979289e-2` (about `1.29e-13`). The structural patterns,
descendant order, LT maps, and supernode sizes still match. Rust asserts each
descendant's local factor index maps to the same supernode column as MuJoCo's
LT map; that invariant holds. The remaining discrepancy is in numeric factor
updates and has not yet been isolated to a specific operation.

## Leaf-row reverse-factor boundary parity (2026-12-14)

The native numeric kernel has a leaf-row fast path: if the final row has no
descendants and its input pattern already contains its complete factor row,
MuJoCo factors that row by itself even if symbolic analysis marked it as part
of a wider supernode. Rust previously consumed the full symbolic width. The
reverse pass now applies the same split before factoring the remaining rows;
a focused unit test covers the split condition.

The direct native FFI comparison for the hyperbolic trace now reports exact
equality for every recorded sparse factor value, with identical L/LT patterns
and supernode data. The model still diverges at checkpoint 10 on
`contact[57].normal[2]` (`0.271175046990038582` native versus
`0.271175046993048452` Rust). The full 126-entry audit completed with a
180-second per-case deadline: 25 Rust-source trajectories, 24 native-MJB
trajectories, and 11 Rust-MJB trajectories still fail; three cases hit the
runner deadline. The refreshed per-entry output is in
[`mujoco-parity-latest-results.tsv`](mujoco-parity-latest-results.tsv).

## Forced-state elliptic solver trace (2026-12-14)

After confirming the sparse factor values match, a forced-state comparison
copied position, velocity, activation, plastic state, and warmstart from native
to Rust immediately before the forward solve. At that same input, mass,
constraint Jacobian, reference acceleration, regularizer, diagonal, impedance,
and smooth acceleration matched exactly. Contact geometry was also identical
when evaluated at the same state. The first measured mismatch is inside the
elliptic/Newton solve: the first island's native and Rust improvement values
were `1246.2516759771145` and `1246.2516759770856`, then constraint force
differed by up to `9.985e-10` and acceleration by `1.545e-12`.

The solver completed six iterations in each backend. An instrumented MuJoCo
solver build showed that factorization and solving an identical factor/RHS
produce exact matches. A follow-up corrected the test trace: it now records the
constraint-gradient component directly instead of reconstructing it from the
total gradient, which introduced cancellation error. With the corrected trace,
momentum, smooth force, row residuals, row gradients, constraint gradient, and
total gradient are all bit-identical at the forced input. The accepted Newton
direction differs by at most `3.6e-15`; the first improvement value differs by
about `2.9e-11`, and the maximum improvement difference over six iterations is
`4.184e-10`. Final constraint force differs by up to `9.985e-10` and
acceleration by `1.545e-12`. The next comparison is therefore the objective
and line-search evaluation (`PrimalEval`/`PrimalPrepare` in C versus
`line_search::evaluate_point` in Rust), not gradient assembly. This remains
diagnostic evidence rather than a parity fix; the 100-step trajectory fails.

A later trace found that the original constraint-gradient comparison used the
wrong reduction: Newton's primal solver multiplies a transposed sparse Jacobian
with a four-lane reduction, while the generic `mj_mulJacTVec` helper scatters
rows sequentially. Rust now uses the solver's sparse reduction, with a unit
test covering empty, tail, and cancellation-heavy inputs. On the forced first
island pass, native and Rust momentum, smooth force, constraint force, total
gradient, and search direction now match bit for bit. This closes that measured
solver-input gap.

## Incremental Newton updates and remaining trajectory gap (2026-12-14)

Rust now updates the sparse Newton Hessian and Cholesky factor incrementally.
The sparse rank-one update and downdate path has a native FFI unit test that
matches the upstream factor bit for bit. Follow-up traces show the first two
search vectors match bit for bit on the 84-DOF hyperbolic islands. On the
174-DOF island, the first search vector matches, but the next differs in 166 of
174 entries, by at most `1.70e-11`. Thus the rank-update kernel test closes one
operation; it does not establish parity for a complete Newton pass.

The earlier 100-step hyperbolic run failed at checkpoint 10 on
`contact[22].normal[1]`. A contact-level trace showed the first divergence
after an accepted Newton step: native and Rust had identical alpha and search
direction, but Rust differed in the residual by one ULP. The cause was the
stored quantity. Upstream stores `J*qacc - aref` in `Jaref` and updates that
residual in place; Rust stored `J*qacc`, updated it, then subtracted `aref` on
each preparation. Rust now stores and updates the residual in the upstream
order. The targeted 100-step hyperbolic audit now passes all eight stages,
including trajectories from the source and both MJB transfers.

This resolves that observed hyperbolic trajectory failure, but parity remains
incomplete because the full physics and model-tooling surface is not covered
by this one case. Other corpus mismatches and runner timeouts are still
recorded above and require their own differential investigations.

The next focused case, `arch/gothic.xml`, passes both loaders, metadata, and
both MJB transfer directions but still diverges during the trajectory. From
identical native state, the first native and Rust line-search evaluations
match bit for bit. The first accepted Newton step differs by up to
`2.878e-12`; on the following search, native and Rust choose alphas
`1.00005921990259194` and `1.00005921990237834`. The trajectory audit then
fails at checkpoint 10 (`qpos[0]` for source and native-MJB paths, and a
contact normal for Rust-MJB). The precise source of this direction difference
is still open. The updated latest-results table records the hyperbolic pass;
the other recorded mismatches remain.

## Flex source topology through MJB (2026-12-14)

The MJB reader now preserves flex source topology that the writer needs to
re-export: element-to-edge mappings, shell indices, texture coordinates and
their element indices, source RGBA, and the flat-skin flag. Previously every
MJB-imported flex had `source: None`, so Rust MJB re-export failed for models
containing flexes. A native-backed unit test round-trips both an interpolated
shell and a textured direct flex and checks the serialized topology and
appearance arrays exactly.

The focused run covered all 42 upstream flex manifest entries with trajectory
checks limited to checkpoint 0. All 41 supported models passed source loading,
metadata, both MJB transfer directions, and the initial-state checks; the SDF
flex was rejected by both backends under the configured builtin-only plugin
policy. This verifies transfer and initial-state parity for the flex corpus,
not its longer trajectories. The full 100-step trajectory mismatches listed
above remain unresolved.

## Gothic reset contacts and corrected legacy CCD audit (2026-12-14)

A fresh reset trace found four missing world-geom to dynamic-body contacts in
Gothic. Rust had filtered any pair whose bodies both had empty ancestor lists;
this incorrectly classified some top-level dynamic bodies with world geoms.
The fixed-body DOF-count filter already removes pairs that cannot produce
constraint forces, so the ancestor-list shortcut was removed. Reset contact
counts now match at 60 per backend, and forcing the native reset state gives
matching reset accelerations within `6.4e-12`. The full Gothic source trajectory
still diverges at checkpoint 10 (`qpos[0]`: native `-7.345e-6`, Rust
`-6.715e-6`); this filter fix does not close the trajectory gap. A native FFI
unit test now locks the simpler world-plane/top-level-free-sphere case and
checks both backends return the same contact.

An earlier run reported a capsule-cylinder legacy CCD mismatch with
`filterparent="disable"`: native emitted no contact while Rust reported
penetration. That run used the instrumented MuJoCo shared library, whose
`ccdMPRPenetration` export is a constant stub, so the result did not represent
the upstream legacy CCD implementation. The differential now also checks a
minimal MJCF reproducer against the uninstrumented pinned library.

The minimal MJCF reproducer confirms that case with two top-level free bodies.
Its compiled native model has `nativeccd` and `filterparent` disabled, both
geoms have enabled contact masks, and Rust/native geom rotations and capsule /
cylinder support points agree to `2e-15`. The apparent collision mismatch was
an oracle artifact: the instrumented shared library at
`/tmp/libmujoco-instrumented-lines.so` has a constant-stub export for
`ccdMPRPenetration`, so its legacy-CCD result is not representative of upstream.
Rerunning the same test against the uninstrumented pinned library
(`/tmp/libmujoco.so`) passes, including contact traces. Do not use the
instrumented binary for legacy-CCD parity audits. The remaining URDF test
failure against the uninstrumented library is at an exact Newton-gradient
assertion. Relaxing that diagnostic to a strict `1e-12` absolute comparison
shows the source of its remaining failure: at step 2, same-state qacc still
matches within `4e-13`, but the independently rolled-out Rust and native states
have diverged enough to produce a `1.03e-4` qacc difference and a `5.28e-8`
contact-trace difference. This is a separate trajectory-sensitivity issue,
not a capsule-cylinder contact mismatch.

The full native-bindings library suite was rerun against the uninstrumented
library: 341 tests passed, 2 failed, 4 were ignored. Besides the URDF solver
trajectory above, `noslip_matches_native_after_newton_cg_and_pgs` fails for
the `cg.xml`, Newton, discrete, elliptic, one-iteration case with a large
acceleration difference. Those two failures are the current focused solver
targets; the legacy capsule-cylinder reproducer passes.

After the reset-filter fix, the fresh Gothic 4.0.1 audit passes source loading,
metadata, and both MJB transfer directions. Its reset contacts and qacc now
match, but the 100-step trajectory still fails at checkpoint 10 on all three
Rust trajectory paths: source qpos differs at `qpos[0]`, the native-MJB path
also differs at `qpos[0]`, and the Rust-MJB path differs at a contact normal.
These current results supersede earlier notes that reported selected Gothic
paths passing through step 100.

### Sparse Newton factorization follow-up

The discrete tendon coupling in the sparse elliptic `cg.xml` case exposed a
missing entry in the supplied Hessian pattern. Falling back to numerical
nonzeros discarded structural zeros required by subsequent contact updates.
Combining both patterns fixes `noslip_matches_native_after_newton_cg_and_pgs`.
The release library suite with native bindings and the uninstrumented 4.0.1
library now reports 343 passed, 1 failed and 4 ignored. The remaining failure
is `urdf_legacy_ccd_matches_native_after_mjb_transfer` at step 2, with a
rollout acceleration difference of about 1.03e-4 and a same-state acceleration
difference of 3.98e-13. The Gothic audit has not been repeated since this fix.

### Dense primal solver and full corpus rerun

Dense Newton and CG now follow the packed island order for Jacobian products
and accumulate transposed products in row order. The legacy CCD URDF test
passes with an exact initial constraint-gradient check. The release-mode
native-bindings library suite passed 344 tests with 4 ignored.

[Corpus results after the dense solver fix](mujoco-parity-dense-results.tsv)
cover all 126 manifest entries against the pinned 4.0.1 library. The upstream
group had 64 passes, 12 expected plugin rejections, 19 source trajectory
mismatches and 6 cases that timed out before a comparison failed. One of the
19 mismatches, `plastic/paper.xml`, also exceeded the 60-second limit during
the native MJB trajectory. Both Gothic and Roman diverged at checkpoint 10.
All 11 reproductions passed. Ten of the 14 release fixtures passed, with
trajectory differences in indoor, robocasa, robomimic-tool-hang and
robomimic-transport. Expected rejections do not verify plugin behavior.
That audit used the vendored C Qhull implementation.

### Actuator and sensor plugin coverage

The Rust engine now implements the 4.0.1 `mujoco.pid` actuator and
`mujoco.sensor.touch_grid` sensor. Both upstream examples moved from expected
rejection to the regular corpus audit. The [plugin audit](mujoco-parity-plugin-results.tsv)
passes source loading, metadata, both MJB transfers and all three trajectories
for both examples. Separate tests exercise integral and slew limits, filtered
early activation, and nonzero force and torque in all six channels on a rotated
site welded to the contacting body. Touch grids preserve optional reference
frames across XML and MJB transfer. Plugin measurements refresh even when
the body carrying the sensor site is asleep. Viewer overlays are outside
the core compliance scope.

For native comparisons, keep the official wheel's `plugin/libactuator.so` and
`plugin/libsensor.so` beside the library selected by `MUJOCO_CORE_LIBRARY`,
preserving the `plugin/` subdirectory. The Rust implementations require neither
plugin library. Bare MJB files without plugin metadata use the official 4.0.1
wheel's registration order (touch grid slot 5, PID slot 6), followed by the
project controllers in slots 7–9. The loader checks the compiled state count
against the recognized controller configuration. For different registration
orders, hermetic MJB export records plugin kinds so loaders can remap slots.

The default release library suite passed 106 tests. The native comparison
build passed 349 tests with 4 ignored. A separate rerun of the replicate
group confirmed that `particle_free2d.xml` now passes all stages following
the simple-body reference inertia and plane-ellipsoid support fixes.

### Signed distance fields

The Rust backend implements the MuJoCo 4.0.1 bolt, bowl, gear, nut and
torus fields, plus plugin-free distance queries on oriented triangle meshes.
For native comparisons, install the upstream wheel's `plugin/libsdf_plugin.so`
alongside the actuator and sensor plugins. The official bare MJB slots for
these five fields are 0 through 4 in the order above.

All ten remaining plugin rejections moved to the regular corpus audit.
The [per-stage results](mujoco-parity-plugin-results.tsv) record the earlier
surface nets implementation. All ten models loaded and transferred in both
directions, but their vertex counts differed from MuJoCo's.

Rust now uses marching cubes on MuJoCo's sampling grid for analytic fields.
Downstream tasks use the resulting vertices for sampled contact checks.
The compiled layout audit checks vertex and triangle counts, and the native
comparison checks vertex positions and triangle indices for the five default
analytic fields. Both engines reject scaling
an analytic plugin mesh through its asset or an enclosing frame. Contacts use the field directly for primitives and pairs of fields,
and minimize the field over triangles or flexible elements for surface
contacts. Planes use mesh support points. For mesh-backed fields, Rust
queries the oriented mesh directly and exports an adaptive distance octree
for the native runtime. Differences in tessellation, inertia, field sampling
and contact selection can affect motion. The torus regression checks for
free passage through the hole and contact against the inner wall.

The plugin-free cube regression checks the inside and outside signs of both
the oriented mesh and the serialized octree after MJB transfer. The release
library suites passed 108 tests in the default build and 351 tests with
native comparisons enabled (4 ignored).

### Pure Rust convex hulls

The default engine uses Rust for both unrestricted mesh hulls and
`maxhullvert`. It keeps face adjacency as the hull grows and queues each
facet's most distant outside point. The mesh compiler uses the resulting
triangles for convex inertia, collision support, polygon grouping and MJB
export. No C compiler is needed for Qhull in the default build.

The optional `native-qhull` feature enables the vendored C implementation.
Use it to reproduce the earlier Qhull-specific graph comparisons. Independent
triangulations can choose different diagonals across a planar face, store
vertices in different orders and change which support point wins a tie.
Those differences can affect contact selection. The corpus audit continues
to report ordered metadata and numerical differences.

The Rust regression checks that every hull edge has exactly one reverse
edge and that the full hull contains all inputs, including duplicates and
interior points. The native comparison suite checks capped vertex selection
on thin solids, MJB transfers and the directed boundaries of every roof
facet at three scales. CI also checks the exact triangle sequence with
`native-qhull`.

The [pure Rust hull audit](mujoco-parity-rust-hulls.tsv) ran all 126
manifest entries with the default 60-second per-case deadline. All 126
passed source loading in both engines and both MJB transfer checks.
81 passed every stage. The first difference was metadata for 27 entries
and a Rust source trajectory for 12. Six reached the deadline before a
difference was recorded. Eight trajectories in total reached the deadline,
including two with earlier differences. This run predates the separate
URDF mass scaling fix below.

The incremental hull now swaps the first two facet indices when reversing
the face winding, following the Qhull export convention. The first index
affects which points survive contact manifold reduction. In the 14-model
release audit, every model loaded and transferred in both MJB directions.
Six models moved their first strict trajectory difference from reset to
step 10 in both the Rust source and Rust-exported MJB paths. Robomimic Can
still differs at reset, and the native-MJB trajectories had the same
outcomes as before.

### Total mass scaling

The compiler now scales cached principal moments together with the inertia
tensor when applying `settotalmass`. A rotated box regression checks both
representations before and after MJB transfer. The web URDF regression
checks accelerations with mass and inertia bounds and a welded body.

After this fix, 110 default release library tests and 353 release tests
with native comparisons passed (4 ignored in the comparison build).
All 36 web conformance tests passed. The web crate also checked successfully
for `wasm32-unknown-unknown`.

### Split simulation steps

`Data::step1()` and `Data::step2()` expose the two phases of MuJoCo's
control loop. The first phase prepares contacts, samples position and
velocity sensors, and runs the control callback. The callback sees current
contact and limit readings for those stages. Force sensors retain their
previous readings until the acceleration stage. After the first phase,
tasks can inspect constraint rows and contact exclusions. Explicit fixed pairs remain
visible even when the model has no degrees of freedom. In that case MuJoCo
skips constraint creation and retains collision-stage exclusions.
Time stays fixed. Set controls, generalized forces or applied body wrenches
at this point.
The second phase computes actuation, solves for acceleration, samples
acceleration sensors, commits histories and integrates. As in upstream
MuJoCo, a split RK4 step uses Euler. Use `step()` for full RK4.

Both phases are available on the Rust and native data types, through
`DataView` (including raw views), and on `MjData`. The owned wrappers
also have `try_step1()` and `try_step2()`. Calling the second phase without
a pending first phase returns an error on the fallible APIs. Resetting,
forwarding or taking an ordinary step cancels a pending phase.

Differential tests compare sensor and callback timing, controls, generalized
acceleration, velocity and position over repeated split steps with Euler,
RK4, implicit, implicitfast and discrete. A contact regression checks that
the contact is visible before the touch force is measured. The public API
test computes a motor command from the first phase's joint reading.

### Generalized positions, inertia and transition derivatives

`Model::integrate_pos`, `differentiate_pos` and `normalize_quat` operate on
caller-owned position arrays. Free translations use world coordinates.
Angular increments are local to the ball or free joint. Differentiation
returns the shortest rotation in velocity coordinates, so a quaternion
sign change alone contributes zero velocity.

After `forward` or `step1`, use `Data::full_m` for the dense row-major
inertia matrix and `mul_m` for a matrix-vector product. `solve_m` accepts
a batch of consecutive right-hand sides. With the factorization
`M = Lᵀ D L`, `mul_m2` applies `sqrt(D) L` and `solve_m2` applies
`sqrt(inv(D)) inv(Lᵀ)`. The latter accepts a replacement diagonal scale.
The Rust backend factors the current physical inertia on demand. Tests
compare coupled joints, an independent slider, batches and custom scales
against the 4.0.1 library.

`Data::transition_fd(eps, centered)` returns a `Transition` containing
row-major matrices. The state width is `nx = 2*nv + na`, with positions
represented in velocity coordinates. The control and sensor widths are
`nu` and `ns`. The four derivatives are:

| Field | Output | Input | Shape |
| --- | --- | --- | --- |
| `a` | next state | state | nx × nx |
| `b` | next state | controls | nx × nu |
| `c` | sensor readings | state | ns × nx |
| `d` | sensor readings | controls | ns × nu |

The Rust backend evaluates full perturbed steps on scratch data. The native
backend calls `mjd_transitionFD` on a scratch copy of the integration state.
Callbacks may run many times. Their own external side effects persist.
A one-sided difference is used when only one perturbation stays in range.
If neither direction is available, the corresponding column is zero.

The transition API rejects RK4, sleep and history buffers as in 4.0.1.
It also rejects plastic state because the 4.0.1 derivative workspace
allocates only position, velocity and activation slots while the physics
state includes plastic references. The native backend checks matrix sizes
against the native arena. Tests compare forward and centered derivatives
for Euler, implicit, implicitfast and discrete, including ball and free
rotations, a filtered actuator, control bounds and direct sensor effects.

### Inverse dynamics derivatives

`Data::inverse_fd(acceleration, eps, subtract_actuation)` evaluates forward
differences on a scratch copy of the integration state. As in
`mjd_inverseFD`, each row represents one perturbed DOF. Position increments
use tangent coordinates for ball and free joints. The columns represent
generalized forces (`df_dq`, `df_dv`, `df_da`), scalar sensor outputs
(`ds_dq`, `ds_dv`, `ds_da`) or packed inertia entries (`dm_dq`).
`mass_entries` gives the zero-based row and column of each packed entry.
Enabling actuator subtraction evaluates actuation at each sample and
subtracts its generalized force. Sensor and actuator callbacks can have
external side effects. RK4, sleeping and no-slip iterations are unsupported.

### Contact queries

After forward dynamics, iterate over `0..data.ncon()` and use
`data.contact(id)` for the signed separation, world-space midpoint, frame
axes and optional geom IDs. A flex side has no geom ID. The indices include
flex contacts and gap contacts, so they can differ from the geom-only
`DataView::contacts()` list. Query `data.contact_force(id)` for the three
force components followed by three torque components in that frame.
The normal component includes adhesive pull. Unconstrained and invalid
indices yield zero. Contact records are retained even without sensors,
which adds per-contact storage and force recovery work to those models.

### Object and subtree motion

After `Data::forward()`, call `object_velocity(kind, id, local)` or
`object_acceleration(kind, id, local)` to obtain angular components followed
by linear components at the frame origin. Both return `None` for invalid IDs
and unsupported object types. `ObjectType::Body` uses the inertial frame
and `ObjectType::XBody` uses the regular body frame. Geoms, sites and
cameras use their own frames. Set `local` to true for object axes or false
for world axes. Linear acceleration includes MuJoCo's negative gravity
offset, so a stationary world frame reports positive vertical acceleration
under downward gravity. No sensors are required. Native acceleration queries
refresh the post-constraint cache on each call.

`Data::subtree_vel()` returns a vector indexed by body ID. Each entry
contains the subtree center of mass, its velocity and angular momentum
about that center, all expressed in world axes. The world entry includes
all branches. The Rust backend shares these calculations with frame and
subtree sensors.

### Direct geometry queries

Refresh poses with `Data::kinematics()` or `forward()` after editing positions.

- `geom_distance(first, second, cutoff)` returns signed separation and two
  world-space surface points in argument order, independent of collision
  masks. Penetration is negative. A miss returns the cutoff and zero points.
  The Rust implementation shares the geometry sensor algorithms. Convex
  pairs can return different valid witnesses when the minimum is nonunique.
- `inside_site(site, point)` tests a world-space point. Mesh site hull
  planes are cached even when no sensors use the site.
- `multi_ray(origin, directions, options, cutoff)` returns one optional
  hit per input direction. It shares visibility filters with `ray()`.
  Zero directions miss. The cutoff rejects bounding spheres entirely
  beyond range. It does not clip a ray at that length, so a plane or
  a large geom can return a hit farther away. Rust filters candidates
  once per batch and tests the retained geoms for each ray.

The safe API rejects nonfinite inputs and invalid geometry or site IDs.

### Jacobians and force projection

The `Data` Jacobian helpers write row-major 3-by-nv matrices. Refresh
kinematics after position changes and run forward dynamics after velocity
changes before querying time derivatives or constraints.

- `jac_body`, `jac_body_com`, `jac_geom` and `jac_site` give linear and
  angular Jacobians at the respective frame origins. `jac_point_axis`
  takes a world-space point and direction attached to a body. Its second
  matrix maps generalized velocity to the rate of change of that direction.
- `jac_dot` computes the time derivative of the linear and angular point
  Jacobians. The Rust implementation walks up the joint chain and accounts
  for rotating quaternion axes and relative point motion.
- `jac_subtree_com` maps generalized velocity to subtree center-of-mass
  velocity. Use it for subtrees with positive mass. `angmom_mat` maps
  generalized velocity to angular momentum about the subtree center.
- `apply_ft` adds the generalized force from a world-space force and torque
  applied at a body point to an existing nv-element slice.
- `nefc()` counts scalar constraint rows. `mul_jac_vec` maps an nv-vector
  to those rows. `mul_jac_t_vec` maps row forces back to generalized forces.

### Compiled model queries

`Model::name2id(kind, name)` and `Model::id2name(kind, id)` use the
compiled object tables. Body and XBody share one table. Unknown names,
unnamed objects, unsupported types and invalid IDs return `None`. Compiled
light IDs include inactive lights. Plugin IDs cover every plugin instance,
including instances that do not implement a controller. Use
`controller_id()` for the controller API. The Rust engine uses insertion
order for plugin IDs and honors the compiled plugin table when loading
binary models, even when JSON metadata is in a different order.

`Model::actuator_input_name(id, input)` returns the MuJoCo signature label
for an actuator-local input slot, including servo and orientation inputs.
It returns `None` for inputs without a defined label. `control_names()`
continues to provide display labels for the full control vector.
`Model::total_mass()` sums all body masses except the world.

### Generalized forces and activation rates

After `forward()`, the following `Data` accessors expose force components
in generalized velocity order, including on models without sensors.

- `qfrc_bias()`, `qfrc_passive()`, `qfrc_spring()`, `qfrc_damper()`,
  `qfrc_gravcomp()`, `qfrc_fluid()` and `qfrc_adhesion()` report bias,
  total passive force and individual contributions. Gravity compensation
  may be routed through actuators.
- `qfrc_applied_mut()` edits the same storage as `State::AppliedForce`.
  Read it with `qfrc_applied()`. `qfrc_actuator()` gives projected forces
  and `act_dot()` gives activation derivatives.
- `qfrc_smooth()` reports physical force before constraints. The discrete
  integrator keeps its effective metric corrections separate from this
  output. `qacc_smooth()` reports the unconstrained acceleration.
- `efc_force()` borrows the force vector in scalar constraint row order.
  `qfrc_constraint()` returns an owned vector in generalized coordinates.
  The Rust engine computes this projection on demand.
- `qfrc_inverse()` exposes the last explicit `inverse_dynamics()` result.

Retaining this breakdown adds per-DOF storage. Primal solves recover row
forces even when no contact or force sensor requests them.

### Actuator and tendon transmissions

`Model::actuator_info(id)` describes the compiled transmission, input limits,
force and activation bounds, length ranges, and the ranges indexing
`ctrl()`, `act()` and `actuator_force()`. A stateless actuator has no
activation range. `Data::act_mut()` edits the activation state directly.

Actuator defaults share a single control model per class. A general actuator
inherits the class’s most recent definition. A shortcut uses the closest
ancestor with a matching shortcut or a compatible general gain. Mechanical
settings such as gear components carry across shortcut types.

The Rust MJCF loader supports pressure-driven cylinders with filtered
activation and velocity-dependent dampers. Fixed and affine general
actuators accept position, velocity and pressure input signatures.
Position and PID servos can inherit control limits from a joint or tendon.
Integrated velocity servos inherit activation limits. The target can supply
these bounds even when its own limit constraint is disabled.

After `forward()`, `actuator_length()` and `actuator_velocity()` are in output
order. In particular, an orientation actuator has three output rows even
when it accepts four quaternion controls. `ten_length()` and
`ten_velocity()` use tendon ID order. Velocity outputs describe the latest
velocity evaluation, including when a subsequent integration step changes
the stored generalized velocities. Disabling actuation zeros actuator
velocities while preserving tendon velocities.

`actuator_moment()` and `tendon_jacobian()` return owned sparse snapshots
with one column per DOF. Use `row()` for nonzero coefficients, `mul()` to
compute speeds, `mul_transpose()` to project forces, or `to_dense()` for
row-major matrices. Force projection alone omits any joint-level force
clamping and separately routed gravity compensation. After `kinematics()`,
`transmission()` can refresh lengths and moment arms without advancing
time. Body adhesion relies on the current contacts, so use `forward()`
when contacts must also be recomputed.

### Constraint evaluation

After `forward()`, `constraint_rows()` returns an owned snapshot in solver
order, including the source object, position error after subtracting the
margin, velocity, reference acceleration, regularization, impedance and
friction loss. Contact source IDs index `Data::contact()`. Temporary
solver rows without a persistent source use `ConstraintSource::Internal`.
`constraint_jacobian()` returns a sparse snapshot even for dense models.
Sparse models retain flex edge equality rows whose Jacobian is structurally
present and currently evaluates to zero.
Sparse contacts between two single-body sides omit degrees of freedom shared
by both ancestor chains.
Spatial equality blocks retain zero axes when the block participates in the
solve. Dense row counting reserves space for rows discarded at instantiation.
Ball-joint limits use the local X axis at zero rotation when the configured
margin enables a solver row at that pose.

Use `constraint_residual(acceleration)` to form the constraint Jacobian
product minus the reference acceleration. `constraint_update(&residual,
true)` evaluates MuJoCo's constraint potential and returns the cost, one
state per row and the coupled Hessian blocks for elliptic contacts in
the cone state. Passing false omits those blocks. The update replaces
`efc_force()`, `qfrc_constraint()` and the forces used by contact queries.
It does not advance time, change acceleration or resample sensors.
Call `forward()` to restore the usual forward dynamics outputs.

### Kinematic trees, sleep and constraint islands

`Model::kinematic_trees()` lists the body and velocity ranges and compiled
sleep policy of each tree. `Data::sleep_status()` returns one awake flag
per tree, a state for each body (static, asleep or awake), and the global
indices of awake degrees of freedom. Mocap bodies count as awake.

`Data::islands()` groups tree, velocity and constraint row indices by
connected component. Use the row indices with `Data::constraint_rows()`
from the same evaluation. Disabling island discovery yields an empty list.
When a step puts trees to sleep, its constraint rows can still describe
the pre-sleep solve. The next forward evaluation filters sleeping rows.

### Recursive Newton-Euler dynamics

After `forward()`, use `Data::rne(false)` for the rigid-body bias forces
or `Data::rne(true)` to include the current generalized acceleration.
This corresponds to upstream `mj_rne` and excludes armature inertia.

`Data::rne_post_constraint()` returns one `BodyDynamics` per body,
including the world. The fields correspond to `cacc`, `cfrc_int` and
`cfrc_ext`. They use world axes at the root subtree center of mass.
Acceleration stores angular then linear components and includes negative
gravity. Both wrenches store torque then force, the reverse of the order
used by `applied_body_wrenches_mut()`. No force sensor is required.

### Explicit energy and forward/inverse checks

After `forward()`, call `Data::energy_pos()` or `Data::energy_vel()`
to evaluate potential or kinetic energy independently. Each updates
its own entry in `energy()` even when the automatic energy flag is off.

Use `Data::compare_fwd_inv()` after `forward()` and before integration
to check the current solve without enabling automatic checks on every
step. It stores and returns the two norms in `solver_fwdinv()` and
preserves the forward constraint forces. The first norm compares
constraint forces and the second compares applied and inverse forces.
A constrained comparison updates `qfrc_inverse()`. With no constraint
rows, both norms are zero and the previous inverse forces are retained.

### Forward dynamics with stage reuse

`Data::forward_skip(skip, skip_sensors)` mirrors `mj_forwardSkip`.
Start with `forward()`, then choose the last stage whose inputs remain
unchanged. Each call solves for acceleration without advancing time.

| Inputs changed since the previous evaluation | Stage to reuse |
| --- | --- |
| Positions, mocap poses, or a reset or integration step | `ForwardSkip::None` |
| Velocities with unchanged position inputs | `ForwardSkip::Position` |
| Controls, activation or applied forces only | `ForwardSkip::Velocity` |

Passing `true` for `skip_sensors` preserves all sensor readings and skips
user sensor callbacks. Otherwise only sensors in the evaluated stages run.
The control and actuator callbacks remain active in both cases.

The Rust backend reuses rigid contacts for both partial evaluations. It
recomputes poses together with body velocities when velocities change.
For discrete flex models, it refreshes passive forces before rebuilding
contact contributions even when the velocity stage is reused.

### Inverse dynamics with stage reuse

`Data::inverse_skip(acceleration, skip, skip_sensors)` computes and stores
generalized inverse forces while preserving the previous `qacc()`.
Use `DynamicsSkip::None` for the initial evaluation, `Position` after
a velocity change, and `Velocity` for a new acceleration alone.
`ForwardSkip` remains an alias for the same stage selection.

When sensor evaluation is enabled, only the evaluated stages refresh
their readings. Acceleration sensors see the acceleration used by the
inverse solve, including the discrete inverse correction when enabled.
The control callback does not run. The existing `inverse_dynamics()`
method evaluates all stages with sensors skipped.

Rust reuses the constraint rows for acceleration-only changes with
continuous integrators. Discrete models refresh the effective metric
and constraint rows because the metric can depend on control inputs.
The inverse finite-difference implementation also reuses earlier stages
for acceleration and velocity perturbations.

### Solver diagnostics

`Data::solver_stats()` returns convergence records for the first 20 solver
islands. With island discovery disabled, a constrained solve uses one slot.
Each `SolverStats` reports the total iteration count and retains the first
200 `SolverIteration` records. No-slip sweeps follow the main solver's
iterations in the same history.

Records include scaled improvement, gradient norm, normalized line slope,
active and changed constraint counts, line search evaluations and Newton
updates. Dual sweeps report zero for gradient, line search and Newton fields.
The Rust update count tracks quadratic state transitions and cone updates.
Sparse matrix storage and refactorization decisions vary between engines,
so `nonzeros` and `updates` can differ even for the same motion.

### Numerical checks and warning history

Use `Data::warning(WarningKind::BadControl)` to read the count and most
recent information for a warning category. `record_warning(kind, info)`
updates the same counters. A data reset clears the history. After an
automatic reset, the triggering warning remains with count one.

`check_pos()`, `check_vel()` and `check_acc()` apply the model's
automatic reset policy. Position checks cover all coordinates. Velocity
and acceleration checks skip sleeping degrees of freedom. Resetting for
invalid acceleration also runs forward dynamics. With automatic reset
disabled, the checks still record invalid values.

Actuation applies delays and control limits before checking for invalid
values. If any effective input is invalid, the entire effective control
vector is zeroed for that evaluation. The stored control vector remains
unchanged. For singular physical inertia the Rust engine can fall back
to reverse LDL factorization with a minimum pivot and record the first
clamped degree of freedom.

Rust tracks warning counters in memory. For an explicitly sized arena, it
checks contact storage, base solver arrays, temporary space for counting and
instantiating constraint rows, island construction and projection. It includes
weighted flex contact Jacobians, interpolated strain cell workspace, and the
fixed backbone, tendon, actuator and fluid arrays for the effective metric.
The projection budget includes stack allocations for
symbolic assembly and for numeric projection during the position stage or
deferred discrete evaluation.
The flex budget includes packed passive-contact rows, the Jacobian scratch
live during their allocation, and the sparse stiffness arrays for vertex
attachments and interpolated cells. The general assembly budget includes
scratch live during the CSR allocation. Native logging, other stack scratch
and the remaining effective-metric workspace are backend-specific. The
forward-stage budget also covers the flex DOF index, the sparse factor
reservation for eligible rod and sheet vertices in simple or general
assembly, and the per-island flex lists allocated when the factor is
unavailable.

### Control and sensor histories

Use `Model::ctrl_history_info(actuator_id)` and
`Model::sensor_history_info(sensor_id)` to inspect sample count, vector
dimension, delay, default interpolation and sensor interval.

`Data::read_ctrl(id, time, interp)` and `Data::read_sensor(id, time, interp)`
query the buffer at `time - delay`. Pass `None` to use the model setting
or override it with `Interpolation::Hold`, `Linear` or `Cubic`.
Queries outside the time range return the nearest endpoint. Objects
without a history buffer return their current values. An unknown ID or
nonfinite query time returns `None`.

`init_ctrl_history(id, times, values)` and
`init_sensor_history(id, times, values, phase)` take one flat array of
sample vectors in chronological order. Supply all samples. Explicit
timestamps must be finite and strictly increasing. Passing `None` keeps
the current timestamps and ring cursor, even after wraparound. The sensor
phase is the last computation time used for interval scheduling. The
control initializer preserves the existing timing slot. A failed
initialization leaves the history unchanged.

### State copying and live keyframes

`Data::copy_state_from(&source, mask)` copies the selected components
between data instances created by the same model. It preserves unselected
components and copies history cursors, timestamps and values when the
mask includes history. Run `forward()` to refresh derived quantities.
For transfers between separately loaded models, use `state()` and
`set_state()` with compatible layouts.

`Model::keyframe_count()` includes unnamed slots allocated by `nkey`.
`Model::keyframe(index)` returns an owned snapshot. Use
`Model::set_keyframe(index, &data)` to save time, generalized positions
and velocities, activation, controls, mocap poses and plastic state to an
existing slot. Its name stays unchanged. Data instances created before
and after the edit see the new contents on `reset_keyframe(index)`.
The edit persists through `to_hermetic_mjb()`, including when the source
model was loaded from an MJB.

### Branching a simulation

Use `Data::try_clone()` to branch a rollout or `dst.copy_data_from(&src)`
to overwrite data created from the same model. Both preserve cached
contacts, sensor readings, solver results, history and pending split
steps. If the source just completed `step1()`, either branch can call
`step2()` immediately. The branches share the compiled model, including
keyframe edits, and can evolve independently.

Copying does not invoke user callbacks. A new branch starts without
callbacks. An existing destination keeps its own callbacks.

### Selecting saved state and resetting inputs

`data.extract_state(&packed, source, subset)` implements `mj_extractState`.
It reads the supplied snapshot in the model's component order, including
variable-width history fields. An incorrect source length or a requested
field absent from the source mask returns an error.

`data.reset_ctrl()` implements `mj_resetCtrl`. Quaternion orientation
targets return to the identity quaternion. Other controls return to zero.
Activation and history buffers retain their values, so delayed inputs can
still affect subsequent steps.

### Body-local poses

After updating kinematics, use `data.local_to_global(body, local, frame)`
to transform a pose. `SameFrame::None` applies the full body transform.
`Body` and `Inertia` return the corresponding world pose directly.
`BodyRotation` and `InertiaRotation` transform the local position in the
body frame and use the selected frame's world rotation. An unknown body
index returns `None`.

### Solver and contact queries

`Model::is_sparse()` resolves automatic Jacobian selection at 60 degrees
of freedom. `is_pyramidal()` reports the friction cone mode and
`is_dual()` indicates whether PGS or no-slip refinement requires a dual
problem.

`Model::max_contact(a, b, has_margin)` returns the upstream contact
capacity for a pair of geom IDs before filtering. Invalid IDs return
`None`. The bound accounts for SDF initialization samples, native CCD
and multicontact settings. MuJoCo 4.0.1 returns the same bound with
either margin flag. Use `Data::ncon()` to count actual contacts.

### Direct integration

Call `data.forward()?` to evaluate the current dynamics, then choose
`data.euler()?`, `data.runge_kutta()?` or `data.implicit()?` to advance
one timestep. The choice applies only to that call. RK4 uses the current
evaluation as its first stage and evaluates three more stages, including
control callbacks. The implicit call requires a model configured for
`implicit` or `implicitfast` and uses the configured variant.

Between evaluation and integration, `qacc_mut()` and `act_dot_mut()`
allow edits to the generalized acceleration and activation derivative.
Euler uses the supplied acceleration when velocity integration is
explicit. With implicit damping it solves for acceleration from forces.
A successful direct integration ends any pending split step. Use
`step()` for the complete pipeline including state checks and IPC.

### Evaluating a single sensor stage

`Data::evaluate_sensor_stage(stage)` covers `mj_sensorPos`,
`mj_sensorVel` and `mj_sensorAcc` through `SensorStage::Position`,
`Velocity` and `Acceleration`. It uses the current dynamics outputs.
To prepare those outputs without sampling sensors, call
`data.forward_skip(ForwardSkip::None, true)?` first.

Only readings and user sensor callbacks for the requested stage are
evaluated. The call reads existing sample histories without recording a
new sample, leaves simulation time unchanged and preserves a pending
split step. The model's sensor disable flag applies to all three stages.

### Re-evaluating forces and constraints

With current position and velocity quantities from `forward()`, change
controls and run the following stages in order.

1. `data.fwd_actuation()?` evaluates actuator callbacks, activation
   derivatives and actuator forces. It leaves control and sensor callbacks
   alone. Skip this stage when only applied forces changed.
2. `data.fwd_acceleration()?` updates `qfrc_smooth` and `qacc_smooth`
   while preserving the previous constrained `qacc`.
3. `data.fwd_constraint()?` solves the constraints and updates `qacc`
   and constraint forces. Use `evaluate_sensor_stage` separately to
   refresh acceleration sensors.

These calls leave time unchanged. For continuous integrators, `step1()`
also prepares the earlier stages. The Rust backend can assemble the
discrete metric during `fwd_acceleration()` after `step1()`. Native MuJoCo
4.0.1 needs additional internal preparation for discrete integration.
Use `forward()` to prepare the native discrete metric and repeat it if
the metric changes. Calling the native acceleration stage directly
after discrete `step1()` can give an incorrect smooth acceleration.

### Position and velocity stages

`data.fwd_kinematics()?` refreshes poses, camera and light frames,
flex geometry and tendon paths without rebuilding contacts.

`data.fwd_position()?` includes kinematics and updates the mass matrix,
contacts, constraint Jacobian and actuator transmissions. Follow with
`data.fwd_velocity()?` to evaluate velocities, bias, passive forces
and constraint references. If only generalized velocities change,
repeat the velocity stage using the existing position and contacts.

For continuous integrators, follow these two calls with
`fwd_actuation()`, `fwd_acceleration()` and `fwd_constraint()` to run the
forward calculations without advancing time. These stages leave control
and sensor scheduling to the caller. Use `evaluate_sensor_stage()`
where readings are needed. Position-stage energy sensors can be
evaluated after both stages to sample current kinetic and potential
energy. The native discrete metric preparation caveat above also applies
when calling the position and velocity stages directly.

### Inverse dynamics by stage

Call `data.inv_position()?` after changing positions, then
`data.inv_velocity()?` after changing positions or velocities. These
prepare the mass matrix, contacts, constraint Jacobian, passive forces
and velocity-dependent references for inverse dynamics.

To evaluate constraint forces for multiple accelerations at the same
position and velocity, write each acceleration into `data.qacc_mut()`
and call `data.inv_constraint()?`. Read `efc_force()` for forces in row
order or `qfrc_constraint()` for generalized forces. This stage leaves
`qacc`, time, sensor readings and the last `qfrc_inverse` unchanged.

Use `inverse_dynamics(&acceleration)` for total generalized forces and
the full pipeline's discrete metric and acceleration conversions.

### Standalone collision detection

After changing positions, run `data.fwd_kinematics()?` and
`data.collision()?` to inspect rigid and flex contacts without solving
dynamics. Read the results with `ncon()` and `contact(index)`. Each
collision pass invalidates previous constraint rows and contact forces.
Contacts can exist while `nefc()` is zero.

For a manual position pipeline, call `make_m()` and `factor_m()` after
kinematics to build and factor joint-space inertia. Then call
`collision()` and `make_constraint()`. The latter groups constraint
assembly, island construction and projection into one call. Refresh
contact-dependent actuator moment arms with `transmission()` and run
`fwd_velocity()` before using velocity-dependent references. Use
`fwd_position()` for the complete position stage including wake handling.

### Adding custom contacts

`Data::add_contact(ContactSpec)` returns the appended contact ID and
invalidates constraint rows. Each `ContactSide` identifies a geom or a
vertex or element local to a particular flex. Supply a right-handed
orthonormal frame with the first row pointing from the first side toward
the second. `ContactSpec::new` defaults to three contact dimensions.
The caller can set friction, impedance, reference parameters, inclusion
margin, adhesion, surface velocity and exclusion before insertion.

For continuous dynamics, call `fwd_position()`, append the contacts,
then run `make_constraint()`, `transmission()`, `fwd_velocity()`,
`fwd_actuation()`, `fwd_acceleration()` and `fwd_constraint()`.
Read forces with `contact_force(id)`. A fresh collision pass, including
one performed by `forward()` or `step()`, replaces custom contacts.
An excluded contact remains visible without generating solver rows.

Both backends can report a full contact buffer when the model specifies
an arena size. Upstream applies contact surface velocities only when that
feature is active in the compiled model.

### Inspecting contact inputs and solver rows

`data.contact_spec(id)` returns an owned `ContactSpec` for a detected or
manually added contact. It includes both sides, the world-space frame,
the inclusion margin, friction, adhesion, surface velocity and solver
parameters. Flex vertex and element indices are local to their flex.
Resolve the contact again after collision detection because IDs may
change.

Use `data.contact_row_range(id)` to index `data.efc_force()` or the rows
of the constraint Jacobian. It returns `None` before assembly and for
unknown contacts or contacts without solver rows. For a contact in the
gap, adhesion can leave a single normal row. A pyramidal contact with
six active dimensions has ten rows.

### Plugin configuration and state

Use `model.plugin_count()` and `model.plugin_kind(id)` to enumerate compiled
instances, including anonymous ones. For a supported plugin,
`model.plugin_config(id, attribute)` returns `Some("")` for an unset declared
attribute and `None` for an unknown attribute or invalid ID.

`data.plugin_state(id)` and `data.plugin_state_mut(id)` use the same IDs as
controller references. Stateless instances have empty slices. A regression
test loads an SDF, an OSC controller and an anonymous PID actuator together
from XML and MJB to check that the controller keeps its compiled ID.
Pure Rust configuration lookup uses the built-in plugin schemas.

`DataView::set_controller_reference` copies the first position coordinate
of each listed joint into successive plugin state slots in the supplied order.
Unlisted trailing slots retain their values. Invalid joint IDs and oversized
requests leave state unchanged. The one-argument `Data` method uses the
controller’s configured joints.

### Picking deformable geometry

After forwarding the model, call `data.ray_flex(id, origin, direction, options)`
for one flex. The returned vertex index is local to that flex. Add
`model.flexes()[id].vertices.start` to index `data.flex_positions()`.
Edge capsules take precedence over vertex spheres. Skin mode includes
edges on sheets and volumes and selects the outer tetrahedron layer.
Disable skin to pick a particular layer with the face flag.

Pass world-space vertex positions in skin index order to `Skin::ray`.
Both queries return the parameter along the supplied ray, so use a unit
direction for a distance in world units.

### Individual geom rays and signed-distance fields

`data.ray_geom(id, origin, direction)` targets a single geom, including a
transparent geom or one hidden behind another object. The native backend
dispatches to `mju_rayGeom`, `mj_rayMesh` or `mj_rayHfield`. Native MuJoCo
keeps its individual SDF routine private, so use `data.ray` or
`data.multi_ray` for native SDF queries.

Rust traces the signed-distance field for individual geoms, scene rays,
batched rays and rangefinders. As in upstream, the search stops after
40 steps and can miss a grazing intersection. Normals use finite differences.

### Recompiling a running simulation

Use `let mut updated = spec.recompile_with_data(&data)?;` to compile an
edited XML specification into an owned model and data pair. Access the
new model with `updated.model()` and call `updated.try_forward()?` before
reading derived quantities. The original simulation remains usable even
when the edit fails to compile.

The transfer covers time, the common user-data prefix, compatible joint
positions and velocities, applied forces, warm starts, body wrenches,
mocap poses, equality switches, control and activation values, history
buffers, plastic state and plugin state. New state slots retain the
compiled defaults. State is transferred in simulation units, without
rescaling when the model changes size. Reinstall any per-data callbacks
on the new simulation.

The XML wrapper matches named objects by kind and name and anonymous
objects by kind and compiled index. Use `rename_object` to preserve the match across renames.
Editing the name attribute directly, reusing an old name or reordering anonymous elements can transfer state
to a different object. Give elements stable names before structural edits.
Upstream's mutable specification can retain object identity across edits.

### Editing existing XML elements

Use `spec.set_element_attributes(tag, name, changes)` to edit a unique
element in the source document. Each change pairs an attribute key with
`Some(value)` to set it or `None` to remove it. A missing or ambiguous
selection leaves the document unchanged. Compile to validate the resulting
MJCF. Changing the name attribute directly leaves references unchanged.

Use `spec.rename_object(ObjectType::Joint, "x", "travel")?` to update
a declaration and typed references across the entry and its includes.
The operation rejects duplicate names within the selected object type.
It leaves unrelated names, custom text and opaque plugin settings intact.
The wrapper records the rename sequence so `recompile_with_data` can
transfer compatible state from an earlier compilation of that sequence.
This history lives in memory and is lost when reloading exported XML.
Generated names and references inside separately attached models are
outside the traversal.

Adding children, deleting elements and updating attributes search nested
XML includes on disk and in the VFS. The editor looks in the main model's
directory first, then the including document's directory. It rejects
duplicate selections and repeated includes. Edits stay in memory and
subsequent compilations use the updated buffers at their original paths.
Use `to_xml_string()` for the entry document and `edited_includes()` for
the changed dependencies. The latter returns absolute paths for disk
sources and virtual keys for VFS sources. Archive members and custom
resource providers are outside this editor's include lookup.

Typed edits include `body_mut(name).set_pose`, `set_geom_pose`,
`set_site_pose`, `set_geom_size`, `set_joint_axis` and `set_joint_range`.
These select elements under worldbody. Supply local positions and WXYZ
quaternions. Pose edits replace explicit alternate orientations and
fromto definitions. Set a size separately if it depended on fromto.

### Attaching child specifications

Register a child once with `parent.add_model("arm", &child)?`. To use an
existing model asset on disk or in the parent's VFS, call
`parent.add_model_file("arm", "parts/arm.xml")?` instead.

```rust
use mujoco_core::prelude::*;

let mut parent = MjSpec::new();
let child = MjSpec::from_xml_string(
    r#"<mujoco><worldbody><body name="link"><geom size=".1"/></body></worldbody></mujoco>"#,
)?;
parent.add_model("arm", &child)?;
parent.world_body_mut().attach(Some("arm"), Attachment::Whole, "left/")?;
parent.world_body_mut().attach(Some("arm"), Attachment::Body("link"), "right/")?;
let model = parent.compile()?;
```

Use `frame_mut` or `body_mut` for a named destination. Select
`Attachment::Frame(name)` to copy a frame. Pass `None` as the model for a
previously declared local body or frame. The compiler applies the prefix
and resolves references when the parent is compiled.

Registration captures the current XML and virtual files. Disk snapshots
follow nested MJCF model files, XML includes and URDF mesh references.
Each model uses its own compiler directories and path-stripping settings.
Archive assets are copied as whole files. Resources outside those archives
and custom resource providers can still require access at compile time. Use `resource_buffers()` to
inspect the in-memory dependency paths and contents alongside the entry
XML. The buffers can include unrelated files from a supplied VFS.
Later changes to the child spec do not update registered copies.

### Attachment suffixes

Use `attach_with_suffix(Some("arm"), Attachment::Whole, "robot/", "_left")`
to give a child joint named `axis` the compiled name `robot/axis_left`.
The same affixes apply to the copied sensors, actuators and their references.
Local subtree copies support suffixes as well.

The editor serializes nonempty suffixes with a mujoco-core extension,
`<attach ... suffix="..."/>`. Upstream 4.0.1 supports suffixes through
`mjs_attach` but its XML reader only accepts prefixes. The native wrapper
replaces suffixed tags in the parent document and its virtual XML includes
with temporary frames and calls that API after parsing. A suffix inside
a separately parsed child model or an unmodified disk include can still
reach the upstream reader. Use prefix-only attachments for portable MJCF
or export the compiled model as MJB.
