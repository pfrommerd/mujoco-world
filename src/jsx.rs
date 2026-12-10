//! World modules: static parameter headers and the JSX/TypeScript transform.
//!
//! A module may begin after imports and type-only declarations with a pure-literal header
//!
//! ```jsx
//! export const parameters = {target: {type: "string", default: "cube"}};
//! ```
//!
//! which is read from the syntax tree without running any code.
use oxc::{
    allocator::Allocator,
    ast::{
        AstKind,
        ast::{
            Declaration, ExportSpecifier, Expression, ObjectPropertyKind, Program, PropertyKey,
            Statement, UnaryOperator, VariableDeclarationKind,
        },
    },
    ast_visit::Visit,
    codegen::Codegen,
    parser::Parser,
    semantic::SemanticBuilder,
    span::SourceType,
    transformer::{JsxOptions, JsxRuntime, TransformOptions, Transformer},
};
use serde::Serialize;
use serde_json::{Map, Value};
use std::{collections::BTreeMap, path::Path};

/// JSX element factory names, installed as frozen globals by the setup prelude.
pub(crate) const PRAGMA: &str = "__mjcf_element";
pub(crate) const PRAGMA_FRAGMENT: &str = "__mjcf_fragment";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    String,
    Number,
    Bool,
}

impl Kind {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "string" => Some(Self::String),
            "number" => Some(Self::Number),
            "bool" => Some(Self::Bool),
            _ => None,
        }
    }

    pub(crate) fn accepts(self, value: &Value) -> bool {
        match self {
            Self::String => value.is_string(),
            Self::Number => value.as_f64().is_some_and(f64::is_finite),
            Self::Bool => value.is_boolean(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Parameter {
    #[serde(rename = "type")]
    pub kind: Kind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
}

pub(crate) type Header = BTreeMap<String, Parameter>;

/// A transformed module: executable JavaScript plus its declared header.
pub(crate) struct Compiled {
    pub code: String,
    pub header: Header,
}

pub(crate) fn source_type(location: &str) -> Option<SourceType> {
    match location.rsplit_once('.')?.1 {
        "js" | "jsx" => Some(SourceType::jsx()),
        "ts" => Some(SourceType::ts().with_module(true)),
        "tsx" => Some(SourceType::tsx().with_module(true)),
        _ => None,
    }
}

fn diagnostics(location: &str, errors: &[oxc::diagnostics::OxcDiagnostic], source: &str) -> String {
    let rendered: Vec<String> = errors
        .iter()
        .map(|error| {
            let line = error.labels.first().map(|label| {
                source[..(label.offset() as usize).min(source.len())]
                    .matches('\n')
                    .count()
                    + 1
            });
            match line {
                Some(line) => format!("{location}:{line}: {}", error.message),
                None => format!("{location}: {}", error.message),
            }
        })
        .collect();
    rendered.join("\n")
}

fn parse<'a>(
    allocator: &'a Allocator,
    location: &str,
    source: &'a str,
) -> Result<Program<'a>, String> {
    if source.len() > 256 * 1024 {
        return Err(format!("{location}: module exceeds 256 KiB"));
    }
    let source_type =
        source_type(location).ok_or_else(|| format!("{location}: unsupported module extension"))?;
    let parsed = Parser::new(allocator, source, source_type).parse();
    if !parsed.diagnostics.is_empty() {
        return Err(diagnostics(location, &parsed.diagnostics, source));
    }
    Ok(parsed.program)
}

pub(crate) fn compile(location: &str, source: &str) -> Result<Compiled, String> {
    let allocator = Allocator::default();
    let mut program = parse(&allocator, location, source)?;
    let header = header(location, source, &program)?;
    let semantic = SemanticBuilder::new().build(&program);
    if !semantic.diagnostics.is_empty() {
        return Err(diagnostics(location, &semantic.diagnostics, source));
    }
    let mut jsx = JsxOptions {
        runtime: JsxRuntime::Classic,
        pragma: Some(PRAGMA.into()),
        pragma_frag: Some(PRAGMA_FRAGMENT.into()),
        development: true,
        pure: false,
        display_name_plugin: false,
        ..JsxOptions::enable()
    };
    jsx.conform();
    let options = TransformOptions {
        jsx,
        ..TransformOptions::default()
    };
    let transformed = Transformer::new(&allocator, Path::new(location), &options)
        .build_with_scoping(semantic.semantic.into_scoping(), &mut program);
    if !transformed.diagnostics.is_empty() {
        return Err(diagnostics(location, &transformed.diagnostics, source));
    }
    Ok(Compiled {
        code: Codegen::new().build(&program).code,
        header,
    })
}

/// Inspect the original syntax so type-only imports are visible to the mirror.
pub(crate) fn dependencies(location: &str, source: &str) -> Result<Vec<String>, String> {
    let allocator = Allocator::default();
    let program = parse(&allocator, location, source)?;
    let mut dependencies = Dependencies::default();
    dependencies.visit_program(&program);
    if dependencies.invalid {
        return Err(format!("{location}: import path is not valid UTF-8"));
    }
    Ok(dependencies.imports)
}

#[derive(Default)]
struct Dependencies {
    imports: Vec<String>,
    invalid: bool,
}

impl<'a> Visit<'a> for Dependencies {
    fn enter_node(&mut self, kind: AstKind<'a>) {
        let value = match kind {
            AstKind::ImportDeclaration(import) => import.source.value.as_str(),
            AstKind::ExportAllDeclaration(export) => export.source.value.as_str(),
            AstKind::ExportFromDeclaration(export) => export.source.value.as_str(),
            AstKind::TSImportType(import) => import.source.value.as_str(),
            AstKind::ImportExpression(import) => match import.source.get_inner_expression() {
                Expression::StringLiteral(literal) => literal.value.as_str(),
                Expression::TemplateLiteral(template) if template.expressions.is_empty() => {
                    template
                        .quasis
                        .first()
                        .and_then(|quasi| quasi.value.cooked)
                        .and_then(|cooked| cooked.as_str())
                }
                _ => return,
            },
            _ => return,
        };
        if let Some(value) = value {
            self.imports.push(value.to_owned());
        } else {
            self.invalid = true;
        }
    }
}

/// JSON numbers keep integral literals integral, matching JavaScript's printing.
pub(crate) fn number(value: f64) -> Option<Value> {
    if value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0 {
        Some(Value::from(value as i64))
    } else {
        serde_json::Number::from_f64(value).map(Value::Number)
    }
}

fn literal(expression: &Expression) -> Option<Value> {
    match expression.get_inner_expression() {
        Expression::StringLiteral(s) => s.value.as_str().map(|s| Value::String(s.to_owned())),
        Expression::BooleanLiteral(b) => Some(Value::Bool(b.value)),
        Expression::NumericLiteral(n) => number(n.value),
        Expression::UnaryExpression(u) if u.operator == UnaryOperator::UnaryNegation => {
            match u.argument.get_inner_expression() {
                Expression::NumericLiteral(n) => number(-n.value),
                _ => None,
            }
        }
        _ => None,
    }
}

fn key(key: &PropertyKey) -> Option<String> {
    match key {
        PropertyKey::StaticIdentifier(identifier) => Some(identifier.name.to_string()),
        PropertyKey::StringLiteral(s) => s.value.as_str().map(str::to_owned),
        _ => None,
    }
}

fn object<'b, 'a>(
    expression: &'b Expression<'a>,
) -> Option<Vec<(String, &'b Expression<'a>, u32)>> {
    let Expression::ObjectExpression(object) = expression.get_inner_expression() else {
        return None;
    };
    object
        .properties
        .iter()
        .map(|property| match property {
            ObjectPropertyKind::ObjectProperty(p) if !p.computed && !p.method && !p.shorthand => {
                key(&p.key).map(|k| (k, &p.value, p.span.start))
            }
            _ => None,
        })
        .collect()
}

fn type_only(declaration: &Declaration) -> bool {
    declaration.is_type()
        || declaration.declare()
        || matches!(declaration, Declaration::FunctionDeclaration(function) if function.body.is_none())
}

/// The parameters header: `export const parameters = {...}` before executable
/// statements, made only of literals.
fn header(location: &str, source: &str, program: &Program) -> Result<Header, String> {
    let line = |offset: u32| source[..offset as usize].matches('\n').count() + 1;
    let type_only_specifiers = |specifiers: &[ExportSpecifier]| {
        !specifiers.is_empty()
            && specifiers
                .iter()
                .all(|specifier| specifier.export_kind.is_type())
    };
    let mut result = Header::new();
    let mut first = true;
    for statement in &program.body {
        let before_header = match statement {
            Statement::ImportDeclaration(_) => true,
            Statement::ExportDeclaration(export) => type_only(&export.declaration),
            Statement::ExportNamedDeclaration(export) => {
                export.is_typescript_syntax() || type_only_specifiers(&export.specifiers)
            }
            Statement::ExportFromDeclaration(export) => {
                export.is_typescript_syntax() || type_only_specifiers(&export.specifiers)
            }
            Statement::ExportAllDeclaration(export) => export.is_typescript_syntax(),
            _ => statement.as_declaration().is_some_and(type_only),
        };
        if before_header {
            continue;
        }
        let declarator = match statement {
            Statement::ExportDeclaration(export) => match &export.declaration {
                Declaration::VariableDeclaration(declaration) => declaration
                    .declarations
                    .iter()
                    .find(|d| {
                        d.id.get_identifier_name()
                            .is_some_and(|n| n == "parameters")
                    })
                    .map(|d| (declaration.kind, d)),
                _ => None,
            },
            _ => None,
        };
        let Some((kind, declarator)) = declarator else {
            first = false;
            continue;
        };
        let at = format!("{location}:{}", line(declarator.span.start));
        if !first {
            return Err(format!(
                "{at}: the parameters header must be the first statement after imports and type-only declarations"
            ));
        }
        if kind != VariableDeclarationKind::Const {
            return Err(format!("{at}: the parameters header must be a const"));
        }
        let entries = declarator
            .init
            .as_ref()
            .and_then(|init| object(init))
            .ok_or_else(|| format!("{at}: the parameters header must be an object literal"))?;
        for (name, value, offset) in entries {
            let at = format!("{location}:{}", line(offset));
            if name.is_empty() {
                return Err(format!("{at}: parameter names must be nonempty"));
            }
            let fields = object(value).ok_or_else(|| {
                format!("{at}: parameter {name:?} must be a literal {{type, default}}")
            })?;
            let mut kind = None;
            let mut default = None;
            for (field, value, _) in fields {
                let value = literal(value).ok_or_else(|| {
                    format!("{at}: parameter {name:?} field {field:?} must be a literal")
                })?;
                match field.as_str() {
                    "type" => {
                        kind = Some(value.as_str().and_then(Kind::parse).ok_or_else(|| {
                            format!("{at}: parameter {name:?} type must be string, number or bool")
                        })?)
                    }
                    "default" => default = Some(value),
                    _ => {
                        return Err(format!(
                            "{at}: parameter {name:?} has unknown field {field:?}"
                        ));
                    }
                }
            }
            let kind = kind.ok_or_else(|| format!("{at}: parameter {name:?} requires a type"))?;
            if let Some(value) = &default
                && !kind.accepts(value)
            {
                return Err(format!(
                    "{at}: parameter {name:?} default {value} is not a {}",
                    serde_json::to_value(kind).unwrap().as_str().unwrap()
                ));
            }
            if result
                .insert(name.clone(), Parameter { kind, default })
                .is_some()
            {
                return Err(format!("{at}: duplicate parameter {name:?}"));
            }
        }
        first = false;
    }
    Ok(result)
}

/// Combine supplied, sampled and default values, checking every one against the header.
pub(crate) fn resolve(
    location: &str,
    header: &Header,
    supplied: &Map<String, Value>,
    sampled: &Map<String, Value>,
) -> Result<Map<String, Value>, String> {
    for (origin, values) in [("supplied", supplied), ("sampled", sampled)] {
        if let Some(name) = values.keys().find(|name| !header.contains_key(*name)) {
            return Err(format!("{location}: unknown {origin} parameter {name:?}"));
        }
    }
    let mut result = Map::new();
    for (name, parameter) in header {
        let value = supplied
            .get(name)
            .or_else(|| sampled.get(name))
            .or(parameter.default.as_ref())
            .ok_or_else(|| format!("{location}: parameter {name:?} has no value or default"))?;
        if !parameter.kind.accepts(value) {
            return Err(format!(
                "{location}: parameter {name:?} = {value} is not a {}",
                serde_json::to_value(parameter.kind)
                    .unwrap()
                    .as_str()
                    .unwrap()
            ));
        }
        result.insert(name.clone(), value.clone());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_transform() {
        let compiled = compile(
            "a.jsx",
            "import {rng} from \"mjcf\";\n\
             export const parameters = {target: {type: \"string\", default: \"cube\"}, n: {type: \"number\", default: -2}, on: {type: \"bool\"}};\n\
             export default function World(self) { return <mujoco>{self.props.on && <worldbody/>}</mujoco>; }\n",
        )
        .unwrap();
        assert_eq!(compiled.header["target"].default, Some(Value::from("cube")));
        assert_eq!(compiled.header["n"].default, Some(Value::from(-2)));
        assert_eq!(compiled.header["on"].kind, Kind::Bool);
        assert!(compiled.code.contains(PRAGMA), "{}", compiled.code);
        assert!(compiled.code.contains("lineNumber"), "{}", compiled.code);
    }

    #[test]
    fn rejects_bad_headers() {
        for (source, message) in [
            (
                "const x = 1;\nexport const parameters = {};",
                "first statement",
            ),
            (
                "export const parameters = {a: {type: \"json\"}};",
                "string, number or bool",
            ),
            (
                "export const parameters = {a: {type: \"bool\", default: \"x\"}};",
                "is not a bool",
            ),
            (
                "const d = 1; export const parameters = {a: {type: \"number\", default: d}};",
                "first statement",
            ),
            (
                "export const parameters = {a: {type: \"number\", default: 1 + 1}};",
                "must be a literal",
            ),
            ("export let parameters = {};", "must be a const"),
            (
                "export const parameters = {a: {type: \"number\", step: 1}};",
                "unknown field",
            ),
        ] {
            let error = compile("a.jsx", source).err().unwrap();
            assert!(error.contains(message), "{source}: {error}");
        }
    }

    #[test]
    fn resolution_order() {
        let header = compile(
            "a.jsx",
            "export const parameters = {a: {type: \"number\", default: 1}, b: {type: \"number\", default: 2}, c: {type: \"number\", default: 3}};",
        )
        .unwrap()
        .header;
        let supplied = serde_json::from_str(r#"{"a": 10}"#).unwrap();
        let sampled = serde_json::from_str(r#"{"a": 20, "b": 30}"#).unwrap();
        let result = resolve("a.jsx", &header, &supplied, &sampled).unwrap();
        assert_eq!(
            Value::Object(result),
            serde_json::json!({"a": 10, "b": 30, "c": 3})
        );
        let unknown = serde_json::from_str(r#"{"z": 1}"#).unwrap();
        assert!(resolve("a.jsx", &header, &unknown, &Map::new()).is_err());
        let wrong = serde_json::from_str(r#"{"a": "x"}"#).unwrap();
        assert!(resolve("a.jsx", &header, &wrong, &Map::new()).is_err());
    }
}
