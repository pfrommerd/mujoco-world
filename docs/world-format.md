# JSX world format

A `.jsx` file is an ES module. Its default export takes a parameter object and
returns a single `<mujoco>` element. Lowercase tags map to MJCF elements.
Capitalized JSX components are functions that produce elements, fragments, or
arrays of elements. Arrays and fragments flatten into their surrounding section.
Use strings, finite numbers, booleans, or arrays of those values for attributes.
`null` and `undefined` omit an attribute.

```jsx
export const parameters = {
  radius: {type: "number", default: 0.1},
};

export function distribution({rng}) {
  return {radius: rng.float(0.08, 0.12)};
}

function Ball({radius}) {
  return <geom type="sphere" size={radius}/>;
}

export default function model({radius}) {
  return <mujoco><worldbody><Ball radius={radius}/></worldbody></mujoco>;
}
```

The literal `parameters` export accepts `number`, `string`, and `bool`.
Supply a `default` or resolve the parameter at build time. A caller's parameter
value takes precedence over the optional `distribution` result, which takes
precedence over the literal default. `parameter_schema` reads declarations
without evaluation. The `rng` imported from `mjcf` is seeded separately from
the distribution stream and provides `float`, `integer`, `normal`, `bool`,
`vector`, `choice`, and `fork`. `integer(low, high)` excludes `high`.

## Imports and composition

- Import JavaScript components, an MJCF document as an element tree, or JSON
  and YAML data. Use relative import paths or an explicit mounted URI such as
  `asset://robots/arms/robot.xml`.
- To place an imported `<mujoco>` inside another world's `<worldbody>`, insert
  it where its bodies should appear. Its top-level sections are merged into
  the enclosing document. Conflicting compiler settings or duplicate default
  classes fail with a source location. For components with incompatible
  compiler settings, use MJCF `<asset><model .../></asset>` and `<attach>`.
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

Pass an explicit mapping from mount names to `AssetRepository(store, prefix)`.
The store is an `obstore.store.ObjectStore` such as a local, memory, HTTP, S3, GCS,
or Azure store. The optional prefix selects a subtree of the backing store.
A Rust caller can mount an `Arc<dyn object_store::ObjectStore>` directly. Each
world build reads each resolved file once. Use immutable object keys or a
versioned prefix when results must reproduce across builds.

To migrate a BCRL reference such as `content://robots/arm/robot.xml`, publish
the unpacked files at object keys under one prefix, mount that prefix as
`robots`, and change the reference to `asset://robots/arm/robot.xml`. Replace
manifest module aliases with explicit paths. The JSX runtime handles authored
world construction. Use Python or another application layer for simulation
loops and task logic. Evaluate JSX from sources you trust.
