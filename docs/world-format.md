# TSX world format

A `.tsx` world is an ES module. Its default export takes a single `self` argument
and returns a `<mujoco>` element. Read the resolved world parameters from
`self.props`. Lowercase tags map to MJCF elements. Capitalized JSX components
can render elements, fragments, or arrays of elements. Use strings, finite
numbers, booleans, name references, or arrays of those values for attributes.
`null` and `undefined` omit an attribute.

```tsx
export const parameters = {
  radius: {type: "number", default: 0.1},
};

export function distribution({rng}) {
  return {radius: rng.float(0.08, 0.12)};
}

type BallProps = {radius: number};

function Ball(self: {props: BallProps}) {
  return <geom type="sphere" size={self.props.radius}/>;
}

export default function World(self: {props: BallProps}) {
  return <mujoco><worldbody><Ball radius={self.props.radius}/></worldbody></mujoco>;
}
```

Use `.ts` for TypeScript modules without JSX. The compiler erases TypeScript
types before running the world. Use your editor or `tsc` for type checking.
Include extensions in relative imports, such as `./geometry.ts`. An
extensionless repository alias such as `@robots/arm` resolves to `arm.tsx`.
Existing `.jsx` and `.js` modules are also supported.

The literal `parameters` export accepts `number`, `string`, and `bool`.
Put it before executable statements. Imports and type-only declarations may
precede it, and type annotations, `as const`, and `satisfies` can wrap literals.
Supply a `default` or resolve the parameter at build time. A caller's parameter
value takes precedence over the optional `distribution` result, which takes
precedence over the literal default. `bundle.schema` in Python and
`bundle.schema()` in Rust read declarations without evaluation. The `rng`
imported from `mjcf` is seeded separately from
the distribution stream and provides `float`, `integer`, `normal`, `bool`,
`vector`, `choice`, and `fork`. `integer(low, high)` excludes `high`.

Worlds run in Boa 0.21, which can panic ("Object already borrowed") when its
collector finalizes a `Map` or `Set` iterator while that collection is in use. In
long-lived collections, list entries with `forEach` rather than `for…of`, spreads or
`new Map(otherMap)`; iterating a temporary collection once is safe.

## Component names and references

Each component instance has its own namespace. Give it a stable path with
`<Robot name="left"/>`. Instances without a name get deterministic names such
as `component-1`. Within a scope, objects of every kind, default classes,
component IDs, and aliases share one name table. Duplicate names are errors.
Use `/` to separate components in a path.

`self.children.travel` references a local member, and
`self.children.left.drive` references a member of the `left` instance. You can
pass either reference to another component through a prop. The compiler
resolves references after rendering. Strings in MJCF reference attributes,
such as `joint="travel"`, resolve within the element's own scope.

`self.alias("control", self.children.left.drive)` adds another public name for
the same object. In Python, use `world.exports["left/drive"]` to get the
emitted MJCF name for a call such as `data.actuator(...)`. Rust exposes the
same mapping.

`inline(render)` from `mjcf` gives a component its own `self.props` and uses
the caller's namespace for the elements it renders. Its `name` prop is available
in `self.props`. JSX passed through `self.props.children` keeps the scope where
the caller authored it.

Plugin config strings are literal. Use JSX references where the plugin expects
object names, for example
`<config key="joints" value={[self.children.arm_x, self.children.arm_y]}/>`.

## Imports and composition

- Import JavaScript components, MJCF element trees, or JSON and YAML data.
  Use relative paths or repository aliases such as `@robots/arms/robot.xml`.
- Use `<Robot name="left"/>` to instantiate an imported MJCF tree in a new
  scope, or insert `{Robot}` to use the surrounding scope. Place it inside
  `<worldbody>` where its bodies should appear. Its top-level sections merge
  into the enclosing document. Models that are merged must agree on global
  settings and define defaults in named classes. Use MJCF
  `<asset><model .../></asset>` and `<attach>` for incompatible compiler settings.
- The `mjcf` host module exports `rename(node, prefix)`, `remove(node, tag, name)`,
  `update(node, tag, name, attributes)`, `withChildren(node, children)`, and
  `tree({tag, attributes, children})`. Give reusable assets explicit names when
  using `rename` so their references can be prefixed together.
- `load(alias)` reads XML, JSON, or YAML at build time. `exists(alias)` checks whether
  a mounted object exists and surfaces backend failures.
- A local entry point resolves local reads within its directory. A mounted
  entry point reads relative keys within its own mount. Paths in XML includes,
  attached models, and file-backed assets use the declaring file's location.
  Compiler asset directories are applied before models are merged. Generated
  MJCF and all the assets needed for compilation can be exported together.

## Asset repositories

Define project mounts in `sources.toml`.

```toml
[sources.robots]
path = "./parts/robots"

[sources.panda]
url = "s3://robot-assets/releases"
prefix = "v2"
```

`AssetRepository.discover(start)` walks upward from a file or directory and
uses the nearest `sources.toml`. Its containing directory is the project root.
Relative mount paths are resolved from that directory. Use
`AssetRepository.from_sources(path)` to load an explicit config.

Create an `AssetRepository()` and assign stores from `mujoco_world.obstore`
with `repo["robots"] = store`. Use `repo.mount("robots", store, prefix="v1")`
to select a subtree. The bundled obstore API provides local, memory, HTTP, S3,
GCS, and Azure stores along with operations such as `put` and `get`. In Rust,
`repo.mount(name, store, prefix)` takes an `Arc<dyn object_store::ObjectStore>`
from `object_store` 0.14.

`repo.load(source)` reads the entry and captures the current mounts. Use a
local path or a repository alias such as `@robots/arm`. Omitted extensions in
repository entry points and module imports mean `.tsx`. Use exact keys for
MJCF and `load()` or `exists()` data references.
`repo.load()` transforms the entry and its static module graph to JavaScript and
reads those files once. `bundle.compile()` only evaluates the cached modules:
modules imported dynamically, `load()` and `exists()` data, and asset files are
read on first use and cached in the bundle, so repeated compiles with new seeds or
parameters do no source transformation and little file I/O. Files up to 256 KiB are
always kept; larger asset files are kept up to `MUJOCO_WORLD_FILE_CACHE_MB`
(default 1024) and read again beyond it. A bundle is a snapshot; call
`repo.load()` again to pick up changed sources. Use immutable object keys or a
versioned prefix for reproducible builds.

To migrate a BCRL reference such as `content://robots/arm/robot.xml`, publish
the unpacked files at object keys under one prefix, mount that prefix as
`robots`, and change the reference to `@robots/arm/robot.xml`. Replace
manifest module aliases with explicit paths. Evaluate JSX from sources you trust.

## Tasks

Import `task`, `e`, and `dist` from `mjcf` to register episode behavior
while rendering a world. Use a world’s emitted names or public export paths
to identify MuJoCo objects. `task.initial` and `task.target` accept a joint
name, expression, and optional coordinate index or index list.
`task.observe(name, expression)` declares a named observation.
`task.observe(expression)` declares one unnamed observation array.
`task.controls(names, initial)` declares the action order and reset commands.
`task.state(name, initial, update)` declares a value carried across steps and
returns `e.state(name)`; every update reads the previous step's values.
`task.reward`, `task.success`, and `task.terminate` define the outcome, and
`task.separate(moving, fixed, distance, attempts)` redraws the initial positions
of `moving` joints until they are `distance` from `fixed`.

Each call adds to a typed task program held by the compiler, and expressions are
opaque values that only `e`, `dist`, and `task.state` create. The program's JSON
form travels in the model's `mujoco_world.task` custom text. One Rust evaluator
reads it in the browser viewer and in Python, so both support the same
operators and report the same results.

### Expressions, sub-goals and metadata

The `e` operators cover arithmetic (`add sub mul div neg abs sqrt exp`), comparison
and logic (`lt le gt ge and or not all any`), reductions (`sum amax amin norm dot`),
`minimum`/`maximum`, `clip`, `select`, geometry (`cross qmul qinv rotate unit`), state
reads (`qpos qvel pos quat state index`) and random draws (`uniform normal choice`).
`e.contact(a, b)` is true while a geom of `a` touches a geom of `b`; list geoms by name
or as `{body: name}` for every geom in a body's subtree, and leave `b` empty for any
other geom. `e.sampled_contact(a, b, slack)` instead tests sampled surface points
against box geoms. `e.bottom(body, quat)` is the depth of a body's collision geometry
below its frame after rotating it by `quat`, and `e.coverage(goal, pose, a, b)` is the
fraction of planar triangles `a` at `goal` covered by triangles `b` at `pose`.

Random draws use the reset seed. `dist.uniform`, `dist.normal`, and `dist.choice`
match `e.uniform`, `e.normal`, and `e.choice`, and `dist.constant(value)` wraps a
literal. Each draw reproduces NumPy's `default_rng([seed, draw])`, so a seed gives
the same episode everywhere. Arrays mixing literals and expressions concatenate;
literals are numbers, booleans, or flat arrays of them.

`task.subgoal(name, expression)` declares a named sub-goal; `step`, `record_tick` and
`evaluate` report them in `info["subgoals"]`. `task.instruction(...texts)` attaches
natural-language instructions (Python `task.instructions`), and `task.meta(object)`
merges free-form JSON metadata (Python `task.metadata`).

### Keyboard bindings

Register `task.keyboard(bindings)` inside a world or component to make its
declared task controls available from the keyboard in the browser viewer.
Each binding has a physical `KeyboardEvent.code`, a help label, and a command.
Use the same actuator names or public export paths as in `task.controls`.

```tsx
task.controls(["x"], [0]);
task.keyboard([
  {code: "ArrowLeft", label: "Move left",
   command: {type: "increment", control: "x", rate: -0.8, range: [-1, 1]}},
  {code: "ArrowRight", label: "Move right",
   command: {type: "increment", control: "x", rate: 0.8, range: [-1, 1]}},
]);
```

| Command | Fields and behavior |
| --- | --- |
| `increment` | `control`, signed `rate` in control units per simulation second, and optional `range` as `[min, max]`. Bindings for the same control share a range. |
| `set` | `control` and `value`. A press sets the command once. |
| `rotate` | `controls` ordered WXYZ, world `axis` of `"x"`, `"y"`, or `"z"`, and signed `rate` in radians per simulation second. The viewer updates the four coordinates as a unit quaternion. |

Key codes must be unique within the world. Held keys update commands during
playback and releasing a key leaves its command at the current value. The
bindings travel in the model's `mujoco_world.task` custom text, along with the
reset, observation, and reward definitions.

### Running tasks from Python

In Python, `world.model` is the shared `mujoco.MjModel`. A world that
registers a task also exposes `world.task`. Call `task.reset(seed=1234)`
to create an independent `mujoco.MjData`, `task.observe(data)` to read it,
`task.step(data, action)` to apply an action over one MuJoCo timestep, and
`task.target_qpos(data.qpos)` to compute planning coordinates.
The MJCF model defines physics, including `<option timestep="..."/>` and joint
damping. Task `settle` and `horizon` count individual model timesteps.

When you advance MuJoCo directly, call `mj_forward` to refresh derived poses,
then call `task.record_tick(data)` to update task state and get the outcome.
`task.evaluate(data)` reads observations, reward, success, and termination
without advancing simulation or task state.

To reconstruct a task from a MuJoCo model, call `CompiledWorld.from_model(model)`.
The returned world shares the supplied model. Its `task.keyboard` exposes the
authored bindings. Models compiled by this package carry the metadata in XML,
MJZ, and MJB exports.

```python
from pathlib import Path
from mujoco_world import AssetRepository, CompiledWorld

world = AssetRepository.discover().load("@pusht/pusht").compile()
world.write_mjz("pusht.mjz")
Path("pusht.mjb").write_bytes(world.to_mjb())
task = CompiledWorld.from_model(world.model).task
data = task.reset(seed=7)
```

Choose `mode="image"` or `mode="both"` and supply a `Rendering` callback
for image observations. See the [benchmark content guide](../content/README.md)
for a runnable example.

## TypeScript mirrors

Run `mujoco-world mirror @robots/arm @panda/demo` from the project or one of its
subdirectories. The command walks the imports from the specified roots and writes
`.mujoco-types/tsconfig.json` beside the discovered `sources.toml`. Run
`tsc -p .mujoco-types` from the project root, or extend the generated config
from your editor's `tsconfig.json`. Use `--sources` to select a config or
`--output` to choose another destination.

The mirror links local mounts and downloads reachable remote modules.
Local edits are visible immediately. Rerun the command to refresh remote
files or resolve new repository aliases. The mirror follows static imports,
re-exports, type imports, and literal `import()` calls. Computed imports are
resolved by the world compiler at runtime.

From Python, `repo.mirror_typescript(["@robots/arm"], ".mujoco-types")`
returns the generated config path. Rust provides the equivalent
`repo.mirror_typescript(&["@robots/arm"], directory)`.
