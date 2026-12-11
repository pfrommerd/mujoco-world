(function createTask() {
    const expressions = new WeakSet();
    let draws = 0;
    function expression(op, fields) {
        const node = Object.freeze({op, ...fields});
        expressions.add(node);
        return node;
    }
    function literal(value) {
        return typeof value === "boolean" || Number.isFinite(value) ||
            (Array.isArray(value) && value.every(literal));
    }
    function operand(value) {
        if (expressions.has(value)) return value;
        if (literal(value)) return expression("const", {value});
        if (Array.isArray(value)) return expression("cat", {args: value.map(operand)});
        throw new TypeError("Expected a task expression or a numeric or boolean literal, got " +
            (value === undefined ? "undefined" : JSON.stringify(value)));
    }
    const e = {};
    const operators = [
        ["abs cos sin arccos neg norm unit not all any float qinv tanh sqrt exp sum amax amin", 1],
        ["add sub mul div minimum maximum lt le gt ge and or dot cross qmul rotate", 2],
        ["clip select", 3],
    ];
    for (const [names, arity] of operators) {
        for (const op of names.split(" ")) {
            e[op] = (...args) => {
                if (args.length !== arity) throw new TypeError("Incorrect argument count for e." + op);
                return expression(op, {args: args.map(operand)});
            };
        }
    }
    for (const op of ["qpos", "qvel", "state"]) e[op] = name => expression(op, {name});
    for (const op of ["pos", "quat"]) e[op] = (kind, name) => expression(op, {kind, name});
    e.index = (value, at) => expression("index", {args: [operand(value)], at});
    e.uniform = (low, high) => expression("uniform", {low, high, draw: draws++});
    e.normal = (mean, deviation) => expression("normal", {mean, deviation, draw: draws++});
    e.choice = values => expression("choice", {values, draw: draws++});
    e.coverage = (goal, pose, a, b) => expression("coverage", {args: [operand(goal), operand(pose)], a, b});
    e.bottom = (name, quat = [1, 0, 0, 0]) => expression("bottom", {name, quat});
    e.sampled_contact = (a, b, slack = 0.0005) => expression("sampled_contact", {a, b, slack});
    // Whether any active MuJoCo contact touches a geom of `a` and a geom of `b` (`b`
    // empty: any other geom). Geoms are listed by name, or by body with `{body: name}`.
    e.contact = (a, b = []) => expression("contact", {a, b});
    Object.freeze(e);
    const dist = Object.freeze({constant: operand, uniform: e.uniform, normal: e.normal, choice: e.choice});

    const program = {};
    const save = (key, value) => { program[key] = value; };
    const push = (key, value) => { (program[key] ??= []).push(value); };
    const write = (key, velocity, name, value, index = null) =>
        push(key, {name, value: operand(value), index, velocity});
    const task = Object.freeze({
        initial: (name, value, index) => write("initial", false, name, value, index),
        initialVelocity: (name, value, index) => write("initial", true, name, value, index),
        target: (name, value, index) => write("targets", false, name, value, index),
        separate: (moving, fixed, distance, attempts = 32) =>
            push("separations", {moving, fixed, distance, attempts}),
        observe: (name, value) => push("observations", value === undefined
            ? ["", operand(name)] : [name, operand(value)]),
        state(name, initial, update) {
            push("states", [name, operand(initial), operand(update)]);
            return e.state(name);
        },
        reward: value => save("reward", operand(value)),
        success: value => push("success", operand(value)),
        terminate: value => push("terminate", operand(value)),
        controls: (names, initial, osc) => push("controls", {names, initial: initial.map(operand), osc}),
        keyboard(bindings) {
            for (const binding of bindings) push("keyboard", binding);
        },
        settle: value => save("settle", value),
        horizon: value => save("horizon", value),
        controller: value => save("controller", value),
        camera: value => save("camera", value),
        groups: value => save("groups", value),
        image: (width, height) => save("image", [width, height]),
        instruction: (...texts) => { for (const text of texts.flat()) push("instructions", String(text)); },
        subgoal: (name, value) => push("subgoals", [name, operand(value)]),
        meta: value => save("meta", {...(program.meta || {}), ...JSON.parse(JSON.stringify(value))}),
    });
    return {task, e, dist, program: () => Object.keys(program).length ? program : null};
})
