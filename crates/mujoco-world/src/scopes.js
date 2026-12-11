// One namespace per rendered component. Nodes remember their authors even when
// the caller passes them through another component's props.children.
(function createScopes(make, failAt, modelName) {
    "use strict";

    const fail = failAt || ((node, message) => {
        throw new Error((node.file ? node.file + ":" + node.line + ": " : "") + message);
    });
    // Boa (0.21) panics when the collector finalizes a Map or Set iterator while its
    // collection is borrowed, so long-lived collections are listed with forEach, which
    // creates no iterator object.
    const listed = collection => { const out = []; collection.forEach(value => out.push(value)); return out; };
    const pairs = map => { const out = []; map.forEach((value, key) => out.push([key, value])); return out; };
    const authors = new WeakMap();
    const boundaries = new WeakMap();
    const inlineRenderers = new WeakSet();
    const references = new WeakMap();
    let sequence = 0;

    function scope(parent, name, source) {
        return {
            parent, name, node: source, order: sequence++,
            names: new Map(), aliases: [], nativePrefixes: new Set(),
        };
    }

    const root = scope(null, "", {file: "", line: 0});
    let current = root;

    function author(node) {
        authors.set(node, current);
        return node;
    }

    function copy(node, attributes, children) {
        const result = make(node.tag, attributes, children, node.file, node.line);
        if (authors.has(node)) authors.set(result, authors.get(node));
        if (boundaries.has(node)) boundaries.set(result, boundaries.get(node));
        return result;
    }

    function inScope(node, owner) {
        if (authors.has(node)) return node;
        const result = copy(node, node.attributes, node.children);
        authors.set(result, owner);
        return result;
    }

    function inline(render) {
        if (typeof render !== "function") throw new TypeError("inline expects a render function");
        const component = self => render(self);
        inlineRenderers.add(component);
        return component;
    }

    function reference(owner, path = []) {
        const value = new Proxy(Object.create(null), {
            get(_, name) {
                if (typeof name === "string") return reference(owner, [...path, name]);
            },
        });
        references.set(value, {owner, path});
        return value;
    }

    function self(owner, props, source) {
        return Object.freeze({
            props: Object.freeze(props),
            children: reference(owner),
            alias(name, target) {
                const ref = references.get(target);
                if (!ref || !ref.path.length) fail(source, "alias expects a named reference");
                checkName(name, source);
                owner.aliases.push({name, node: source, ref});
            },
        });
    }

    function render(component, props, source, flatten) {
        const caller = current;
        if (Array.isArray(props.children)) {
            props.children = Object.freeze(flatten(props.children).map(node => inScope(node, caller)));
        }
        if (inlineRenderers.has(component)) return component(self(caller, props, source));
        const {name, ...passed} = props;
        if (name !== undefined) checkName(name, source);
        const instance = scope(caller, name, source);
        current = instance;
        try {
            const output = component(self(instance, passed, source));
            const rendered = flatten([output]).map(node => {
                const result = copy(node, node.attributes, node.children);
                if (!authors.has(result)) authors.set(result, instance);
                boundaries.set(result, [...(boundaries.get(result) || []), instance]);
                return result;
            });
            return Array.isArray(output) ? rendered : rendered[0];
        } finally {
            current = caller;
        }
    }

    function renderWorld(component, props, source) {
        root.node = source;
        return component(self(root, props, source));
    }

    function show(node) {
        return node.file ? node.file + ":" + node.line : "generated JSX";
    }

    function checkName(name, node, standalone = false) {
        if (typeof name !== "string" || !name || name.trim() !== name ||
            (!standalone && name.includes("/"))) {
            fail(node, "expected a nonempty name without '/' or surrounding whitespace");
        }
    }

    function scopePath(owner) {
        if (!owner.parent) return "";
        return qualified(scopePath(owner.parent), owner.name);
    }

    function qualified(prefix, name) {
        return prefix ? prefix + "/" + name : name;
    }

    function define(owner, name, entry, standalone) {
        checkName(name, entry.node, standalone);
        if (owner.names.has(name)) {
            const previous = owner.names.get(name);
            fail(entry.node, "duplicate name " + JSON.stringify(name) +
                " (" + entry.kind + "), first declared as " + previous.kind + " at " + show(previous.node));
        }
        owner.names.set(name, entry);
    }

    const SECTION_KINDS = new Map([
        ["actuator", "actuator"], ["sensor", "sensor"], ["tendon", "tendon"],
        ["equality", "equality"], ["keyframe", "key"],
    ]);
    const FILE_NAMED = new Set(["mesh", "hfield", "skin", "texture"]);

    function declaration(node, parent, inDefault) {
        const {tag, attributes} = node;
        if (tag === "default") return {field: "class", kind: "default", name: attributes.class};
        if (inDefault) return undefined;
        let name = attributes.name;
        if (name === undefined && parent === "asset" && attributes.file) {
            if (FILE_NAMED.has(tag)) {
                name = attributes.file.split(/[\\/]/).pop().replace(/\.[^.]*$/, "");
            } else if (tag === "model") {
                name = modelName(node.file || root.node.file, attributes.file);
            }
        }
        const kind = SECTION_KINDS.get(parent) ||
            (tag === "freejoint" ? "joint" : tag === "instance" ? "plugin" : tag);
        return {field: "name", kind, name};
    }

    const KINDS_BY_REFERENCE = new Map();
    for (const [kind, fields] of [
        ["default", ["class", "childclass"]],
        ["joint", ["joint", "joint1", "joint2", "jointinparent"]],
        ["body", ["body", "body1", "body2", "target"]],
        ["site", ["site", "site1", "site2", "sidesite", "refsite", "cranksite", "slidersite"]],
        ["geom", ["geom", "geom1", "geom2"]],
        ["tendon", ["tendon", "tendon1", "tendon2"]],
        ["plugin", ["instance"]],
        ["flex", ["flex", "flex1", "flex2"]],
        ...["actuator", "camera", "frame", "material", "mesh", "texture", "hfield", "skin"]
            .map(kind => [kind, [kind]]),
    ]) {
        for (const field of fields) KINDS_BY_REFERENCE.set(field, kind);
    }

    function referenceKind(node, key) {
        const {tag, attributes} = node;
        if (tag === "attach") {
            if (key === "model") return "model";
            if (attributes.model !== undefined && (key === "body" || key === "frame")) {
                return undefined;
            }
        }
        if (key === "class" && tag === "default") return undefined;
        if (key === "objname" || key === "refname") {
            const kind = attributes[key === "objname" ? "objtype" : "reftype"];
            return kind === "xbody" ? "body" : kind;
        }
        if (tag === "flex" && key === "node") return "body";
        return KINDS_BY_REFERENCE.get(key);
    }

    function collect(document, standalone) {
        root.node = document;
        const active = new Set([root]);
        function mark(owner) {
            for (; !active.has(owner); owner = owner.parent) active.add(owner);
        }

        function visit(node, inherited, parent, inDefault) {
            const owner = authors.get(node) || inherited;
            mark(owner);
            for (const instance of boundaries.get(node) || []) mark(instance);
            const definition = declaration(node, parent, inDefault);
            if (definition && definition.name !== undefined && definition.name !== "") {
                define(owner, definition.name, {...definition, node}, standalone);
            }
            if (node.tag === "attach" && typeof node.attributes.prefix === "string") {
                owner.nativePrefixes.add(node.attributes.prefix);
            }
            const children = node.children.map(child =>
                visit(child, owner, node.tag, inDefault || node.tag === "default"));
            return {node, owner, definition, children};
        }
        const tree = visit(document, root, "", false);

        const owners = listed(active);
        const instances = owners.filter(owner => owner !== root).sort((a, b) => a.order - b.order);
        for (const owner of owners) {
            for (const alias of owner.aliases) define(owner, alias.name, {...alias, kind: "alias"});
        }
        for (const instance of instances) {
            if (instance.name !== undefined) {
                define(instance.parent, instance.name, {kind: "component", node: instance.node, instance});
            }
        }
        const next = new Map();
        for (const instance of instances) {
            if (instance.name !== undefined) continue;
            const {parent} = instance;
            let index = next.get(parent) || 1;
            do {
                instance.name = "component-" + index++;
            } while (parent.names.has(instance.name));
            next.set(parent, index);
            define(parent, instance.name, {kind: "component", node: instance.node, instance});
        }

        const exports = Object.create(null);
        const resolving = new Set();
        function member(ref, source) {
            let owner = ref.owner;
            let entry;
            for (let index = 0; index < ref.path.length; index++) {
                entry = owner.names.get(ref.path[index]);
                if (!entry) fail(source, "unknown name " + JSON.stringify(ref.path.join("/")) +
                    " in scope " + JSON.stringify(scopePath(ref.owner) || "/"));
                if (index < ref.path.length - 1) {
                    if (!entry.instance) fail(source, JSON.stringify(ref.path[index]) + " is not a component");
                    owner = entry.instance;
                }
            }
            if (!entry || entry.instance) fail(source, "expected a named MJCF element");
            if (!entry.ref) return {kind: entry.kind, name: qualified(scopePath(owner), entry.name)};
            if (resolving.has(entry)) fail(source, "alias cycle at " + JSON.stringify(entry.name));
            resolving.add(entry);
            const target = member(entry.ref, entry.node);
            resolving.delete(entry);
            return target;
        }

        for (const owner of owners) {
            const prefix = scopePath(owner);
            for (const [name, entry] of pairs(owner.names)) {
                if (entry.instance) continue;
                const path = qualified(prefix, name);
                exports[path] = entry.ref ? member(entry.ref, entry.node).name : path;
            }
        }
        if (standalone) return {exports};

        function resolve(value, owner, kind, node) {
            let target;
            const ref = references.get(value);
            if (ref) {
                target = member(ref, node);
            } else if (kind && value !== "") {
                if (!owner.names.has(value) &&
                    ((kind === "body" && value === "world") || (kind === "default" && value === "main"))) {
                    return value;
                }
                if (!owner.names.has(value) &&
                    listed(owner.nativePrefixes).some(prefix => value.startsWith(prefix))) {
                    // MuJoCo resolves names generated by native attachment.
                    return qualified(scopePath(owner), value);
                }
                target = member({owner, path: [value]}, node);
            } else {
                return value;
            }
            if (kind && kind !== "unknown" && target.kind !== kind) {
                fail(node, "expected a " + kind + " reference, found " + target.kind +
                    " " + JSON.stringify(target.name));
            }
            return target.name;
        }

        function rewrite({node, owner, definition, children}) {
            const attributes = {...node.attributes};
            for (const [key, value] of Object.entries(attributes)) {
                if (definition && definition.field === key) continue;
                if (node.tag === "attach" && key === "prefix") {
                    const prefix = scopePath(owner);
                    if (prefix) attributes[key] = prefix + "/" + value;
                    continue;
                }
                const kind = referenceKind(node, key);
                const names = node.tag === "flex" && (key === "body" || key === "node") &&
                    typeof value === "string" && value.trim() !== ""
                    ? value.trim().split(/\s+/)
                    : value;
                attributes[key] = Array.isArray(names)
                    ? names.map(item => resolve(item, owner, kind, node)).join(" ")
                    : resolve(names, owner, kind, node);
            }
            if (definition && definition.name !== undefined && definition.name !== "") {
                attributes[definition.field] = qualified(scopePath(owner), definition.name);
            }
            return make(node.tag, attributes, children.map(rewrite), node.file, node.line);
        }
        return {document: rewrite(tree), exports};
    }

    return Object.freeze({
        author, copy, inline, render, renderWorld, referenceKind,
        compile: document => collect(document, false),
        xmlExports: document => collect(document, true).exports,
        isReference: value => references.has(value),
    });
})
