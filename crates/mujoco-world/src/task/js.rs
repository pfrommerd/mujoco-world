//! The `task`, `e`, and `dist` bindings that TSX worlds use to build a [`Spec`].
//!
//! Expressions are frozen objects carrying a Rust [`Expr`]; plain objects cannot
//! stand in for them. Each `task.*` call adds to the compile's [`Spec`], which the
//! compiler takes back with [`take`] after the world renders.
use std::cell::{Cell, RefCell};

use boa_engine::{
    Context, JsError, JsNativeError, JsObject, JsResult, JsString, JsValue, NativeFunction,
    js_string,
    object::{IntegrityLevel, JsData, ObjectInitializer, builtins::JsArray},
    property::Attribute,
};
use boa_gc::{Finalize, Trace};
use serde_json::{Map, Value as Json};

use super::{
    keyboard::Binding,
    spec::{
        Binary, Controls, Expr, GeomRef, Indices, ObservationSpec, Osc, PoseKind, Separation, Spec,
        State, Subgoal, Ternary, Triangle, Unary, Write,
    },
    value::{Scalar, Value},
};

#[derive(Trace, Finalize)]
struct Node {
    #[unsafe_ignore_trace]
    expr: Expr,
}

impl JsData for Node {}

#[derive(Default, Trace, Finalize)]
struct Builder {
    #[unsafe_ignore_trace]
    spec: RefCell<Spec>,
    #[unsafe_ignore_trace]
    draws: Cell<u64>,
    #[unsafe_ignore_trace]
    used: Cell<bool>,
}

impl JsData for Builder {}

fn type_error(message: impl Into<String>) -> JsError {
    JsNativeError::typ().with_message(message.into()).into()
}

fn builder(context: &Context) -> &Builder {
    context
        .get_data::<Builder>()
        .expect("task builder was installed")
}

fn update(context: &Context, f: impl FnOnce(&mut Spec)) {
    let builder = builder(context);
    builder.used.set(true);
    f(&mut builder.spec.borrow_mut());
}

/// Install the bindings as the `__task`, `__e`, and `__dist` globals.
pub(crate) fn install(context: &mut Context) -> JsResult<()> {
    context.insert_data(Builder::default());

    let mut e = ObjectInitializer::new(context);
    for &op in Unary::ALL {
        e.function(
            NativeFunction::from_copy_closure(move |_, args, context| {
                let [a] = arguments::<1>(op.name(), args)?;
                node(Expr::Unary(op, Box::new(operand(a, context)?)), context)
            }),
            JsString::from(op.name()),
            1,
        );
    }
    for &op in Binary::ALL {
        e.function(
            NativeFunction::from_copy_closure(move |_, args, context| {
                let [a, b] = arguments::<2>(op.name(), args)?;
                let xs = [operand(a, context)?, operand(b, context)?];
                node(Expr::Binary(op, Box::new(xs)), context)
            }),
            JsString::from(op.name()),
            2,
        );
    }
    for &op in Ternary::ALL {
        e.function(
            NativeFunction::from_copy_closure(move |_, args, context| {
                let [a, b, c] = arguments::<3>(op.name(), args)?;
                let xs = [
                    operand(a, context)?,
                    operand(b, context)?,
                    operand(c, context)?,
                ];
                node(Expr::Ternary(op, Box::new(xs)), context)
            }),
            JsString::from(op.name()),
            3,
        );
    }
    let leaves: [(&str, NativeFunction, usize); 13] = [
        (
            "qpos",
            NativeFunction::from_copy_closure(|_, args, context| {
                node(Expr::Qpos(name(&arg(args, 0), "e.qpos")?), context)
            }),
            1,
        ),
        (
            "qvel",
            NativeFunction::from_copy_closure(|_, args, context| {
                node(Expr::Qvel(name(&arg(args, 0), "e.qvel")?), context)
            }),
            1,
        ),
        (
            "state",
            NativeFunction::from_copy_closure(|_, args, context| {
                node(Expr::State(name(&arg(args, 0), "e.state")?), context)
            }),
            1,
        ),
        (
            "pos",
            NativeFunction::from_copy_closure(|_, args, context| {
                node(
                    Expr::Pos(pose_kind(&arg(args, 0))?, name(&arg(args, 1), "e.pos")?),
                    context,
                )
            }),
            2,
        ),
        (
            "quat",
            NativeFunction::from_copy_closure(|_, args, context| {
                node(
                    Expr::Quat(pose_kind(&arg(args, 0))?, name(&arg(args, 1), "e.quat")?),
                    context,
                )
            }),
            2,
        ),
        (
            "index",
            NativeFunction::from_copy_closure(|_, args, context| {
                let value = operand(&arg(args, 0), context)?;
                node(
                    Expr::Index(Box::new(value), indices(&arg(args, 1), context)?),
                    context,
                )
            }),
            2,
        ),
        ("uniform", NativeFunction::from_copy_closure(uniform), 2),
        ("normal", NativeFunction::from_copy_closure(normal), 2),
        ("choice", NativeFunction::from_copy_closure(choice), 1),
        (
            "coverage",
            NativeFunction::from_copy_closure(|_, args, context| {
                let goal = operand(&arg(args, 0), context)?;
                let pose = operand(&arg(args, 1), context)?;
                let a: Vec<Triangle> = parse(&arg(args, 2), "e.coverage triangles", context)?;
                let b: Vec<Triangle> = parse(&arg(args, 3), "e.coverage triangles", context)?;
                node(
                    Expr::Coverage {
                        goal: Box::new(goal),
                        pose: Box::new(pose),
                        a,
                        b,
                    },
                    context,
                )
            }),
            4,
        ),
        (
            "bottom",
            NativeFunction::from_copy_closure(|_, args, context| {
                let body = name(&arg(args, 0), "e.bottom")?;
                let quat = match &arg(args, 1) {
                    value if value.is_undefined() => [1., 0., 0., 0.],
                    value => parse(value, "e.bottom quaternion", context)?,
                };
                node(Expr::Bottom { body, quat }, context)
            }),
            1,
        ),
        (
            "sampled_contact",
            NativeFunction::from_copy_closure(|_, args, context| {
                let a = parse(&arg(args, 0), "e.sampled_contact geoms", context)?;
                let b = parse(&arg(args, 1), "e.sampled_contact geoms", context)?;
                let slack = match &arg(args, 2) {
                    value if value.is_undefined() => 0.0005,
                    value => number(value, "e.sampled_contact slack")?,
                };
                node(Expr::SampledContact { a, b, slack }, context)
            }),
            2,
        ),
        (
            "contact",
            NativeFunction::from_copy_closure(|_, args, context| {
                let a: Vec<GeomRef> = parse(&arg(args, 0), "e.contact geoms", context)?;
                let b: Vec<GeomRef> = match &arg(args, 1) {
                    value if value.is_undefined() => Vec::new(),
                    value => parse(value, "e.contact geoms", context)?,
                };
                node(Expr::Contact { a, b }, context)
            }),
            1,
        ),
    ];
    for (name, function, length) in leaves {
        e.function(function, JsString::from(name), length);
    }
    let e = e.build();
    e.set_integrity_level(IntegrityLevel::Frozen, context)?;

    let dist = ObjectInitializer::new(context)
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                node(operand(&arg(args, 0), context)?, context)
            }),
            js_string!("constant"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(uniform),
            js_string!("uniform"),
            2,
        )
        .function(
            NativeFunction::from_copy_closure(normal),
            js_string!("normal"),
            2,
        )
        .function(
            NativeFunction::from_copy_closure(choice),
            js_string!("choice"),
            1,
        )
        .build();
    dist.set_integrity_level(IntegrityLevel::Frozen, context)?;

    let task = task_object(context);
    task.set_integrity_level(IntegrityLevel::Frozen, context)?;

    for (name, object) in [("__task", task), ("__e", e), ("__dist", dist)] {
        context.register_global_property(JsString::from(name), object, Attribute::all())?;
    }
    Ok(())
}

/// The task program registered during this compile, if any.
pub(crate) fn take(context: &Context) -> Option<Spec> {
    let builder = builder(context);
    builder.used.get().then(|| builder.spec.take())
}

fn task_object(context: &mut Context) -> JsObject {
    fn writer(velocity: bool, targets: bool) -> NativeFunction {
        NativeFunction::from_copy_closure(move |_, args, context| {
            let write = Write {
                name: name(&arg(args, 0), "task joint")?,
                value: operand(&arg(args, 1), context)?,
                index: match &arg(args, 2) {
                    value if value.is_undefined() || value.is_null() => None,
                    value => Some(indices(value, context)?),
                },
                velocity,
            };
            update(context, |spec| {
                if targets {
                    &mut spec.targets
                } else {
                    &mut spec.initial
                }
                .push(write)
            });
            Ok(JsValue::undefined())
        })
    }
    fn exprs(f: fn(&mut Spec, Expr)) -> NativeFunction {
        NativeFunction::from_copy_closure(move |_, args, context| {
            let value = operand(&arg(args, 0), context)?;
            update(context, |spec| f(spec, value));
            Ok(JsValue::undefined())
        })
    }
    let mut task = ObjectInitializer::new(context);
    task.function(writer(false, false), js_string!("initial"), 3)
        .function(writer(true, false), js_string!("initialVelocity"), 3)
        .function(writer(false, true), js_string!("target"), 3)
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let separation = Separation {
                    moving: parse(&arg(args, 0), "task.separate joints", context)?,
                    fixed: parse(&arg(args, 1), "task.separate joints", context)?,
                    distance: number(&arg(args, 2), "task.separate distance")?,
                    attempts: match &arg(args, 3) {
                        value if value.is_undefined() => 32,
                        value => count(value, "task.separate attempts")?,
                    },
                };
                update(context, |spec| spec.separations.push(separation));
                Ok(JsValue::undefined())
            }),
            js_string!("separate"),
            3,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let observation = match &arg(args, 1) {
                    value if value.is_undefined() => {
                        ObservationSpec(String::new(), operand(&arg(args, 0), context)?)
                    }
                    value => ObservationSpec(
                        name(&arg(args, 0), "task.observe")?,
                        operand(value, context)?,
                    ),
                };
                update(context, |spec| spec.observations.push(observation));
                Ok(JsValue::undefined())
            }),
            js_string!("observe"),
            2,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let state_name = name(&arg(args, 0), "task.state")?;
                let initial = operand(&arg(args, 1), context)?;
                let next = operand(&arg(args, 2), context)?;
                update(context, |spec| {
                    spec.states.push(State(state_name.clone(), initial, next))
                });
                node(Expr::State(state_name), context)
            }),
            js_string!("state"),
            3,
        )
        .function(
            exprs(|spec, x| spec.reward = Some(x)),
            js_string!("reward"),
            1,
        )
        .function(
            exprs(|spec, x| spec.success.push(x)),
            js_string!("success"),
            1,
        )
        .function(
            exprs(|spec, x| spec.terminate.push(x)),
            js_string!("terminate"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let names = parse(&arg(args, 0), "task.controls names", context)?;
                let initial = array(&arg(args, 1), context)
                    .ok_or_else(|| type_error("task.controls needs an array of initial values"))?
                    .into_iter()
                    .map(|value| operand(&value, context))
                    .collect::<JsResult<_>>()?;
                let osc: Option<Osc> = match &arg(args, 2) {
                    value if value.is_undefined() || value.is_null() => None,
                    value => Some(parse(value, "task.controls osc", context)?),
                };
                update(context, |spec| {
                    spec.controls.push(Controls {
                        names,
                        initial,
                        osc,
                    })
                });
                Ok(JsValue::undefined())
            }),
            js_string!("controls"),
            2,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let bindings: Vec<Binding> =
                    parse(&arg(args, 0), "task.keyboard bindings", context)?;
                for binding in &bindings {
                    binding.check().map_err(type_error)?;
                }
                update(context, |spec| spec.keyboard.extend(bindings));
                Ok(JsValue::undefined())
            }),
            js_string!("keyboard"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let settle = count(&arg(args, 0), "task.settle")?;
                update(context, |spec| spec.settle = Some(settle));
                Ok(JsValue::undefined())
            }),
            js_string!("settle"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let horizon = count(&arg(args, 0), "task.horizon")?;
                update(context, |spec| spec.horizon = Some(horizon));
                Ok(JsValue::undefined())
            }),
            js_string!("horizon"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let controller = name(&arg(args, 0), "task.controller")?;
                update(context, |spec| spec.controller = Some(controller));
                Ok(JsValue::undefined())
            }),
            js_string!("controller"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let camera = name(&arg(args, 0), "task.camera")?;
                update(context, |spec| spec.camera = Some(camera));
                Ok(JsValue::undefined())
            }),
            js_string!("camera"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let groups = parse(&arg(args, 0), "task.groups", context)?;
                update(context, |spec| spec.groups = Some(groups));
                Ok(JsValue::undefined())
            }),
            js_string!("groups"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let image = [0, 1].map(|i| count(&arg(args, i), "task.image size"));
                let [width, height] = image;
                let size = [width?, height?].map(|side| u32::try_from(side).unwrap_or(u32::MAX));
                update(context, |spec| spec.image = Some(size));
                Ok(JsValue::undefined())
            }),
            js_string!("image"),
            2,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let mut texts = Vec::new();
                for value in args {
                    match array(value, context) {
                        Some(items) => {
                            for item in items {
                                texts.push(item.to_string(context)?.to_std_string_escaped());
                            }
                        }
                        None => texts.push(value.to_string(context)?.to_std_string_escaped()),
                    }
                }
                if !texts.is_empty() {
                    update(context, |spec| spec.instructions.extend(texts));
                }
                Ok(JsValue::undefined())
            }),
            js_string!("instruction"),
            1,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let subgoal = Subgoal(
                    name(&arg(args, 0), "task.subgoal")?,
                    operand(&arg(args, 1), context)?,
                );
                update(context, |spec| spec.subgoals.push(subgoal));
                Ok(JsValue::undefined())
            }),
            js_string!("subgoal"),
            2,
        )
        .function(
            NativeFunction::from_copy_closure(|_, args, context| {
                let Some(Json::Object(entries)) = arg(args, 0).to_json(context)? else {
                    return Err(type_error("task.meta expects an object"));
                };
                update(context, move |spec| {
                    spec.meta.get_or_insert_with(Map::new).extend(entries)
                });
                Ok(JsValue::undefined())
            }),
            js_string!("meta"),
            1,
        );
    task.build()
}

fn arg(args: &[JsValue], index: usize) -> JsValue {
    args.get(index).cloned().unwrap_or_default()
}

fn arguments<'a, const N: usize>(op: &str, args: &'a [JsValue]) -> JsResult<&'a [JsValue; N]> {
    <&[JsValue; N]>::try_from(args)
        .map_err(|_| type_error(format!("Incorrect argument count for e.{op}")))
}

fn node(expr: Expr, context: &mut Context) -> JsResult<JsValue> {
    let op = match serde_json::to_value(&expr) {
        Ok(Json::Object(mut node)) => node.remove("op"),
        _ => None,
    };
    let prototype = context.intrinsics().constructors().object().prototype();
    let object = JsObject::from_proto_and_data(prototype, Node { expr });
    if let Some(Json::String(op)) = op {
        object.create_data_property_or_throw(js_string!("op"), JsString::from(op), context)?;
    }
    object.set_integrity_level(IntegrityLevel::Frozen, context)?;
    Ok(object.into())
}

fn array(value: &JsValue, context: &mut Context) -> Option<Vec<JsValue>> {
    let object = value.as_object().filter(JsObject::is_array)?;
    let array = JsArray::from_object(object).ok()?;
    let length = array.length(context).ok()?;
    (0..length).map(|i| array.get(i, context).ok()).collect()
}

fn literal(value: &JsValue) -> Option<Scalar> {
    if let Some(boolean) = value.as_boolean() {
        Some(Scalar::Bool(boolean))
    } else {
        value
            .as_number()
            .filter(|x| x.is_finite())
            .map(Scalar::Number)
    }
}

fn describe(value: &JsValue, context: &mut Context) -> String {
    if value.is_undefined() {
        return "undefined".into();
    }
    match value.to_json(context) {
        Ok(Some(json)) => json.to_string(),
        _ => value.display().to_string(),
    }
}

/// Convert a task argument: an expression, a literal, or an array mixing both.
fn operand(value: &JsValue, context: &mut Context) -> JsResult<Expr> {
    if let Some(object) = value.as_object()
        && let Some(node) = object.downcast_ref::<Node>()
    {
        return Ok(node.expr.clone());
    }
    if let Some(scalar) = literal(value) {
        return Ok(Expr::Const(Value::Scalar(scalar)));
    }
    if let Some(items) = array(value, context) {
        if let Some(scalars) = items.iter().map(literal).collect::<Option<Vec<_>>>() {
            return Ok(Expr::Const(Value::Vector(scalars)));
        }
        let nested_literals = items.iter().all(|item| {
            literal(item).is_some()
                || array(item, context)
                    .is_some_and(|inner| inner.iter().all(|x| literal(x).is_some()))
        });
        if !nested_literals {
            return items
                .iter()
                .map(|item| operand(item, context))
                .collect::<JsResult<_>>()
                .map(Expr::Cat);
        }
        return Err(type_error(format!(
            "Task literals must be scalars or flat arrays, got {}",
            describe(value, context)
        )));
    }
    Err(type_error(format!(
        "Expected a task expression or a numeric or boolean literal, got {}",
        describe(value, context)
    )))
}

fn name(value: &JsValue, what: &str) -> JsResult<String> {
    value
        .as_string()
        .map(|name| name.to_std_string_escaped())
        .ok_or_else(|| type_error(format!("{what} expects a name")))
}

fn number(value: &JsValue, what: &str) -> JsResult<f64> {
    value
        .as_number()
        .ok_or_else(|| type_error(format!("{what} expects a number")))
}

fn count(value: &JsValue, what: &str) -> JsResult<u64> {
    let x = number(value, what)?;
    if x.fract() != 0. || !(0. ..=9007199254740991.).contains(&x) {
        return Err(type_error(format!("{what} must be a non-negative integer")));
    }
    Ok(x as u64)
}

fn integer(value: &JsValue) -> Option<i64> {
    value
        .as_number()
        .filter(|x| x.fract() == 0. && x.abs() <= 9007199254740991.)
        .map(|x| x as i64)
}

fn indices(value: &JsValue, context: &mut Context) -> JsResult<Indices> {
    if let Some(index) = integer(value) {
        return Ok(Indices::One(index));
    }
    array(value, context)
        .and_then(|items| items.iter().map(integer).collect::<Option<Vec<_>>>())
        .map(Indices::Many)
        .ok_or_else(|| type_error("Task indices must be integers or arrays of integers"))
}

fn pose_kind(value: &JsValue) -> JsResult<PoseKind> {
    match name(value, "e.pos and e.quat")?.as_str() {
        "body" => Ok(PoseKind::Body),
        "geom" => Ok(PoseKind::Geom),
        "site" => Ok(PoseKind::Site),
        "camera" => Ok(PoseKind::Camera),
        other => Err(type_error(format!(
            "Unknown pose kind {other:?}; expected body, geom, site, or camera"
        ))),
    }
}

fn parse<T: serde::de::DeserializeOwned>(
    value: &JsValue,
    what: &str,
    context: &mut Context,
) -> JsResult<T> {
    let json = value.to_json(context)?.unwrap_or(Json::Null);
    serde_json::from_value(json).map_err(|error| type_error(format!("Invalid {what}: {error}")))
}

fn draw(context: &Context) -> u64 {
    let draws = &builder(context).draws;
    let draw = draws.get();
    draws.set(draw + 1);
    draw
}

fn uniform(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let low = number(&arg(args, 0), "e.uniform")?;
    let high = number(&arg(args, 1), "e.uniform")?;
    let draw = draw(context);
    node(Expr::Uniform { low, high, draw }, context)
}

fn normal(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let mean = number(&arg(args, 0), "e.normal")?;
    let deviation = number(&arg(args, 1), "e.normal")?;
    let draw = draw(context);
    node(
        Expr::Normal {
            mean,
            deviation,
            draw,
        },
        context,
    )
}

fn choice(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let values: Vec<Value> = parse(&arg(args, 0), "e.choice values", context)?;
    let draw = draw(context);
    node(Expr::Choice { values, draw }, context)
}
