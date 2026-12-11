// Host runtime for JSX environment modules. Evaluated once per context, before any
// module, it hardens the realm and returns the entry points used by `setup.rs`.
(function () {
    "use strict";
    for (const name of [
        "Date", "Temporal", "Intl", "Promise", "Atomics", "SharedArrayBuffer", "WeakRef",
        "FinalizationRegistry", "eval",
    ]) {
        Object.defineProperty(globalThis, name, {value: undefined, configurable: false});
    }
    for (const prototype of [
        Function.prototype,
        Object.getPrototypeOf(async function () {}),
        Object.getPrototypeOf(function* () {}),
        Object.getPrototypeOf(async function* () {}),
    ]) {
        Object.defineProperty(prototype, "constructor", {value: undefined, configurable: false});
    }
    Object.defineProperty(globalThis, "Function", {value: undefined, configurable: false});
    Object.defineProperty(Math, "random", {value: undefined, configurable: false});

    const random = __random;
    delete globalThis.__random;
    const read = __load;
    delete globalThis.__load;
    const include = __include;
    delete globalThis.__include;
    const exists = __exists;
    delete globalThis.__exists;
    const modelName = __model_name;
    delete globalThis.__model_name;
    // Task bindings are native: expressions carry Rust values that `setup.rs` collects.
    const task = __task, e = __e, dist = __dist;
    delete globalThis.__task;
    delete globalThis.__e;
    delete globalThis.__dist;

    // ---------------------------------------------------------------- randomness

    function stream(name) {
        const float = (low = 0, high = 1) => {
            if (!Number.isFinite(low) || !Number.isFinite(high) || low > high) {
                throw new RangeError("Invalid RNG interval");
            }
            return low + (high - low) * random(name);
        };
        const integer = (low, high) => {
            if (!Number.isSafeInteger(low) || !Number.isSafeInteger(high) || high <= low) {
                throw new RangeError("Expected a nonempty integer interval");
            }
            return Math.floor(float(low, high));
        };
        return Object.freeze({
            float,
            integer,
            normal: (mean = 0, deviation = 1) => {
                if (!Number.isFinite(mean) || !Number.isFinite(deviation) || deviation < 0) {
                    throw new RangeError("Invalid normal distribution");
                }
                return mean + deviation * Math.sqrt(-2 * Math.log(1 - random(name))) *
                    Math.cos(2 * Math.PI * random(name));
            },
            bool: (probability = 0.5) => random(name) < probability,
            vector: (length, low = 0, high = 1) => {
                if (!Number.isSafeInteger(length) || length < 0 || length > 4096) {
                    throw new RangeError("Invalid RNG vector length");
                }
                return Array.from({length}, () => float(low, high));
            },
            choice: values => {
                if (!Array.isArray(values) || values.length === 0) {
                    throw new RangeError("choice requires a nonempty array");
                }
                return values[integer(0, values.length)];
            },
            fork: label => stream(name + "/" + JSON.stringify(String(label))),
        });
    }

    // ---------------------------------------------------------------- elements

    const elements = new WeakSet();
    const fragment = Object.freeze(function Fragment() {});

    function make(tag, attributes, children, file, line) {
        const node = Object.freeze({
            tag,
            attributes: Object.freeze(attributes),
            children: Object.freeze(children),
            file,
            line,
        });
        elements.add(node);
        return node;
    }

    const where = node => (node.file ? node.file + ":" + node.line + ": " : "");
    const fail = (node, message) => {
        throw new Error(where(node) + message);
    };

    const scopes = createScopes(make, fail, modelName);

    function scalar(tag, key, value) {
        if (scopes.isReference(value)) return value;
        if (typeof value === "string") return value;
        if (typeof value === "number") {
            if (!Number.isFinite(value)) {
                throw new TypeError("<" + tag + "> " + key + " must be finite");
            }
            return String(value);
        }
        if (typeof value === "boolean") return value ? "true" : "false";
        throw new TypeError(
            "<" + tag + "> " + key + " must be a string, number, boolean, name reference or array of them"
        );
    }

    function attribute(tag, key, value) {
        if (!Array.isArray(value)) return scalar(tag, key, value);
        const items = value.map(item => scalar(tag, key, item));
        return items.some(scopes.isReference) ? Object.freeze(items) : items.join(" ");
    }

    function flatten(items, out = []) {
        for (const item of items) {
            if (item === null || item === undefined || item === false || item === true) continue;
            if (Array.isArray(item)) {
                flatten(item, out);
            } else if (elements.has(item)) {
                out.push(item);
            } else if (typeof item === "string" && item.trim() === "") {
                continue;
            } else {
                throw new TypeError(
                    "MJCF elements contain only elements, got " +
                    (typeof item === "string" ? JSON.stringify(item) : typeof item)
                );
            }
        }
        return out;
    }

    function element(type, props, ...items) {
        const {__self, __source, ...rest} = props || {};
        const children = flatten(items);
        const file = __source ? __source.fileName : "";
        const line = __source ? __source.lineNumber : 0;
        if (type === fragment) return children;
        if (typeof type === "function" || (elements.has(type) && type.tag === "mujoco")) {
            if (children.length) rest.children = children;
            const render = typeof type === "function" ? type : self => {
                if (Object.keys(self.props).length) {
                    fail({file, line}, "an XML component accepts only its instance name");
                }
                return type;
            };
            return scopes.render(render, rest, {file, line}, flatten);
        }
        if (typeof type !== "string") throw new TypeError("Invalid JSX element type");
        const attributes = {};
        for (const [key, value] of Object.entries(rest)) {
            if (key === "children") {
                throw new TypeError("<" + type + "> does not accept " + key);
            }
            if (value !== null && value !== undefined) attributes[key] = attribute(type, key, value);
        }
        if (type === "include") {
            if (!__source || children.length || Object.keys(attributes).length !== 1 || !attributes.file) {
                throw new TypeError("An <include> requires only a file attribute");
            }
            return include(__source.fileName, attributes.file).map(imported).map(scopes.author);
        }
        return scopes.author(make(type, attributes, children, file, line));
    }

    // Trees parsed from imported .xml files arrive as plain data.
    function imported(data) {
        return make(
            data.tag, {...data.attributes}, data.children.map(imported), data.file, data.line,
        );
    }

    // ---------------------------------------------------------------- splicing

    // Top-level sections in canonical MJCF order. Single sections merge attributes;
    // repeated sections concatenate children.
    const ORDER = [
        "compiler", "option", "size", "visual", "statistic", "default", "extension", "custom",
        "asset", "worldbody", "deformable", "contact", "equality", "tendon", "actuator", "sensor",
        "keyframe",
    ];
    const SINGLE = new Set(["compiler", "option", "size", "statistic"]);
    const COMPILER_DEFAULTS = {angle: "degree", eulerseq: "xyz"};
    const DIRECTORY_OPTIONS = ["meshdir", "texturedir", "assetdir", "strippath"];
    const FACE_FILES = ["fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"];

    function filed(node, options, fields, directory) {
        const attributes = {...node.attributes};
        for (const key of fields) {
            let file = attributes[key];
            if (!file || file.startsWith("@") || file.includes("://")) continue;
            if (options.strippath === "true") file = file.split(/[\\/]/).pop();
            if (directory && !file.startsWith("/")) file = directory.replace(/\/+$/, "") + "/" + file;
            attributes[key] = file;
        }
        const children = node.children.map(child =>
            child.tag === "flexcomp"
                ? filed(child, options, ["file"], options.meshdir ?? options.assetdir)
                : filed(child, options, [], undefined)
        );
        return make(node.tag, attributes, children, node.file, node.line);
    }

    // Resolve compiler directories before composition so imported trees keep their paths.
    function folded(doc) {
        const compiler = doc.children.find(child => child.tag === "compiler");
        if (!compiler || !DIRECTORY_OPTIONS.some(key => key in compiler.attributes)) return doc;
        const options = compiler.attributes;
        const children = doc.children.map(section => {
            if (section === compiler) {
                const attributes = {...options};
                for (const key of DIRECTORY_OPTIONS) delete attributes[key];
                return make(section.tag, attributes, section.children, section.file, section.line);
            }
            if (section.tag !== "asset") return filed(section, options, [], undefined);
            const assets = section.children.map(asset => {
                if (asset.tag === "texture") {
                    return filed(asset, options, ["file", ...FACE_FILES], options.texturedir ?? options.assetdir);
                }
                if (["mesh", "hfield", "skin"].includes(asset.tag)) {
                    return filed(asset, options, ["file"], options.meshdir ?? options.assetdir);
                }
                return asset;
            });
            return make(section.tag, section.attributes, assets, section.file, section.line);
        });
        return make(doc.tag, doc.attributes, children, doc.file, doc.line);
    }

    function merged(tag, sections, model) {
        if (sections.length === 1) return sections[0];
        const first = sections[0];
        if (tag === "compiler") {
            // Sections that never state angle/eulerseq rely on MuJoCo's defaults.
            for (const [key, fallback] of Object.entries(COMPILER_DEFAULTS)) {
                const values = sections.map(s => s.attributes[key] ?? fallback);
                const odd = sections.find((_, i) => values[i] !== values[0]);
                if (odd) {
                    fail(odd, "<compiler> " + key + "=\"" + (odd.attributes[key] ?? fallback) +
                        "\" conflicts with \"" + values[0] + "\" in model " + JSON.stringify(model));
                }
            }
        }
        const attributes = {};
        const children = [];
        for (const section of sections) {
            for (const [key, value] of Object.entries(section.attributes)) {
                const previous = attributes[key];
                if (previous !== undefined && previous !== value) {
                    fail(section, "<" + tag + "> " + key + "=\"" + value + "\" conflicts with " +
                        JSON.stringify(previous) + " in model " + JSON.stringify(model));
                }
                attributes[key] = value;
            }
            if (SINGLE.has(tag) && tag !== "option" && section.children.length) {
                fail(section, "<" + tag + "> children cannot be merged");
            }
            children.push(...section.children);
        }
        if (tag === "default") {
            const classes = new Set();
            for (const child of children.filter(child => child.tag === "default")) {
                if (classes.has(child.attributes.class)) {
                    fail(child, "duplicate default class " + JSON.stringify(child.attributes.class));
                }
                classes.add(child.attributes.class);
            }
        }
        return make(tag, attributes, children, first.file, first.line);
    }

    // Replace every <mujoco> nested in the world tree by its bodies, hoisting the
    // rest of its sections, so each built document is standard, flat MJCF.
    function flat(doc) {
        doc = folded(doc);
        const hoisted = [];
        let changed = false;
        function place(node) {
            if (node.tag === "mujoco") {
                node = flat(node);
                changed = true;
                const bodies = [];
                // A model without <compiler> relies on MuJoCo's defaults.
                if (!node.children.some(section => section.tag === "compiler")) {
                    hoisted.push(make("compiler", {}, [], node.file, node.line));
                }
                for (const section of node.children) {
                    if (section.tag === "worldbody") {
                        bodies.push(...section.children);
                    } else if (section.tag === "keyframe") {
                        fail(section, "a spliced model cannot carry keyframes");
                    } else {
                        if (section.tag === "default") {
                            const main = section.children.find(child => child.tag !== "default");
                            if (main) {
                                fail(main, "a spliced model must keep defaults in named classes, " +
                                    "found <" + main.tag + "> in its main default");
                            }
                        }
                        hoisted.push(section);
                    }
                }
                return bodies;
            }
            if (!node.children.some(child => child.tag === "mujoco" || child.children.length)) {
                return [node];
            }
            const children = node.children.flatMap(place);
            return [make(node.tag, node.attributes, children, node.file, node.line)];
        }
        const sections = doc.children.flatMap(section => {
            if (section.tag === "mujoco") {
                fail(section, "place a nested <mujoco> inside <worldbody> or a <body>");
            }
            return section.tag === "worldbody" ? place(section) : [section];
        });
        if (changed && !sections.some(section => section.tag === "compiler")) {
            sections.unshift(make("compiler", {}, [], doc.file, doc.line));
        }
        const groups = new Map();
        for (const section of [...sections, ...hoisted]) {
            if (!ORDER.includes(section.tag)) fail(section, "unknown MJCF section <" + section.tag + ">");
            if (!groups.has(section.tag)) groups.set(section.tag, []);
            groups.get(section.tag).push(section);
        }
        // forEach rather than an iterator: see the note on Boa iterators in scopes.js.
        let single = true;
        groups.forEach(group => { if (group.length !== 1) single = false; });
        if (!changed && single) return doc;
        const model = doc.attributes.model || "";
        const children = ORDER.filter(tag => groups.has(tag))
            .map(tag => merged(tag, groups.get(tag), model));
        return make(doc.tag, doc.attributes, children, doc.file, doc.line);
    }

    // ---------------------------------------------------------------- renaming

    function rename(node, prefix) {
        if (!elements.has(node)) throw new TypeError("rename expects an MJCF element");
        if (typeof prefix !== "string") throw new TypeError("rename prefix must be a string");
        if (!prefix) return node;
        const defined = new Set();
        (function collect(n) {
            if (n.attributes.name !== undefined) defined.add(n.attributes.name);
            if (n.tag === "default" && n.attributes.class !== undefined) {
                defined.add(n.attributes.class);
            }
            n.children.forEach(collect);
        })(node);
        defined.delete("main");
        const renamed = value => (defined.has(value) ? prefix + value : value);
        return (function visit(n) {
            const attributes = {};
            for (const [key, value] of Object.entries(n.attributes)) {
                const own = key === "name" || (key === "class" && n.tag === "default");
                attributes[key] = own || scopes.referenceKind(n, key) ? renamed(value) : value;
            }
            return scopes.copy(n, attributes, n.children.map(visit));
        })(node);
    }

    function matching(node, tag, name) {
        let count = 0;
        (function visit(n) {
            if (n.tag === tag && n.attributes.name === name) count += 1;
            n.children.forEach(visit);
        })(node);
        if (count !== 1) {
            fail(node, "expected one <" + tag + " name=\"" + name + "\">, found " + count);
        }
    }

    // Copy of `node` without the named element (and its subtree).
    function remove(node, tag, name) {
        if (!elements.has(node)) throw new TypeError("remove expects an MJCF element");
        matching(node, tag, name);
        return (function visit(n) {
            const children = n.children
                .filter(child => !(child.tag === tag && child.attributes.name === name))
                .map(visit);
            return scopes.copy(n, n.attributes, children);
        })(node);
    }

    // Copy of `node` with attributes of the named element replaced.
    function update(node, tag, name, changes) {
        if (!elements.has(node)) throw new TypeError("update expects an MJCF element");
        matching(node, tag, name);
        return (function visit(n) {
            let attributes = n.attributes;
            if (n.tag === tag && n.attributes.name === name) {
                attributes = {...n.attributes};
                for (const [key, value] of Object.entries(changes)) {
                    if (value === null || value === undefined) delete attributes[key];
                    else attributes[key] = attribute(tag, key, value);
                }
            }
            return scopes.copy(n, attributes, n.children.map(visit));
        })(node);
    }

    // A copy of an element with new children, keeping its tag, attributes and source
    // location (so relative asset paths still resolve against the file it came from).
    // An MJCF element from a plain tree {tag, attributes, children, file?, line?}
    // (attribute values strings, numbers, booleans or arrays of them).
    const tree = data => {
        if (data === null || typeof data !== "object" || typeof data.tag !== "string") {
            throw new TypeError("tree expects {tag, attributes, children}");
        }
        const attributes = {};
        for (const [key, value] of Object.entries(data.attributes || {})) {
            if (value !== null && value !== undefined) attributes[key] = attribute(data.tag, key, value);
        }
        return scopes.author(make(
            data.tag, attributes, (data.children || []).map(tree), data.file || "", data.line || 0,
        ));
    };

    const withChildren = (node, children) => {
        if (!elements.has(node)) throw new TypeError("withChildren expects an MJCF element");
        return scopes.copy(node, node.attributes, flatten(children));
    };

    // Build-time content: `.json` values and `.xml` element trees from bundles.
    const load = uri => {
        const {kind, data} = read(uri);
        return kind === "xml" ? imported(data) : data;
    };

    const host = Object.freeze({
        task, e, dist,
        rng: stream(""), inline: scopes.inline, rename, remove, update, load, withChildren, exists, tree,
    });
    for (const [name, value] of [
        ["__mjcf", host], ["__mjcf_element", element], ["__mjcf_fragment", fragment],
        ["__mjcf_import", imported],
    ]) {
        Object.defineProperty(globalThis, name, {value, writable: false, configurable: false});
    }

    const plain = value =>
        value !== null && typeof value === "object" && !Array.isArray(value) &&
        Object.getPrototypeOf(value) === Object.prototype;

    return Object.freeze({
        sample(namespace) {
            if (namespace.distribution === undefined) return {};
            if (typeof namespace.distribution !== "function") {
                throw new TypeError("export distribution must be a function");
            }
            const sampled = namespace.distribution(Object.freeze({rng: stream("parameters")}));
            if (!plain(sampled)) {
                throw new TypeError("distribution() must return an object of parameter values");
            }
            return sampled;
        },
        build(namespace, params, file) {
            if (typeof namespace.default !== "function") {
                throw new TypeError("an environment module must export default function model(self)");
            }
            const doc = scopes.renderWorld(namespace.default, params, {file, line: 1});
            if (!elements.has(doc) || doc.tag !== "mujoco") {
                throw new TypeError("model() must return a <mujoco> element");
            }
            const {document, exports} = scopes.compile(doc);
            return {document: flat(document), exports};
        },
    });
})()
