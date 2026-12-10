# JSX world format

A `.jsx` file is an ES module. Its default export takes a single `self` argument
and returns a `<mujoco>` element. Read the resolved world parameters from
`self.props`. Lowercase tags map to MJCF elements. Capitalized JSX components
can render elements, fragments, or arrays of elements. Use strings, finite
numbers, booleans, name references, or arrays of those values for attributes.
`null` and `undefined` omit an attribute.

```jsx
export const parameters = {
  radius: {type: "number", default: 0.1},
};

export function distribution({rng}) {
  return {radius: rng.float(0.08, 0.12)};
}

function Ball(self) {
  return <geom type="sphere" size={self.props.radius}/>;
}

export default function World(self) {
  return <mujoco><worldbody><Ball radius={self.props.radius}/></worldbody></mujoco>;
}
```

The literal `parameters` export accepts `number`, `string`, and `bool`.
Supply a `default` or resolve the parameter at build time. A caller's parameter
value takes precedence over the optional `distribution` result, which takes
precedence over the literal default. `bundle.schema` in Python and
`bundle.schema()` in Rust read declarations without evaluation. The `rng`
imported from `mjcf` is seeded separately from
the distribution stream and provides `float`, `integer`, `normal`, `bool`,
`vector`, `choice`, and `fork`. `integer(low, high)` excludes `high`.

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
  Use relative paths or a mounted URI such as `asset://robots/arms/robot.xml`.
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
- `load(uri)` reads XML, JSON, or YAML at build time. `exists(uri)` checks whether
  a mounted object exists and surfaces backend failures.
- A local entry point resolves local reads within its directory. A mounted
  entry point reads relative keys within its own mount. Paths in XML includes,
  attached models, and file-backed assets use the declaring file's location.
  Compiler asset directories are applied before models are merged. Generated
  MJCF and all the assets needed for compilation can be exported together.

## Asset repositories

Create an `AssetRepository()` and assign stores from `mujoco_world.obstore`
with `repo["robots"] = store`. Use `repo.mount("robots", store, prefix="v1")`
to select a subtree. The bundled obstore API provides local, memory, HTTP, S3,
GCS, and Azure stores along with operations such as `put` and `get`. In Rust,
`repo.mount(name, store, prefix)` takes an `Arc<dyn object_store::ObjectStore>`
from `object_store` 0.14.

`repo.load(source)` reads the entry and captures the current mounts.
`bundle.compile()` reuses the loaded entry and reads each dependency once per
build. Dependency updates in the captured stores are visible on subsequent
builds. Use immutable object keys or a versioned prefix for reproducible builds.

To migrate a BCRL reference such as `content://robots/arm/robot.xml`, publish
the unpacked files at object keys under one prefix, mount that prefix as
`robots`, and change the reference to `asset://robots/arm/robot.xml`. Replace
manifest module aliases with explicit paths. The JSX runtime handles authored
world construction. Use Python or another application layer for simulation
loops and task logic. Evaluate JSX from sources you trust.
