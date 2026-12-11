use crate::{
    jsx::{self, Header},
    repository::{Sources, asset_alias},
    xml::{self, Node},
};
use boa_engine::{
    Context, JsError, JsNativeError, JsResult, JsString, JsValue, Module, NativeFunction, Source,
    builtins::promise::PromiseState,
    context::HostHooks,
    job::SimpleJobExecutor,
    js_string,
    module::{ModuleLoader, Referrer},
    object::JsData,
    realm::Realm,
};
use boa_gc::{Finalize, Trace};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::Deserialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    path::Path,
    rc::Rc,
    sync::{Arc, Mutex},
};

/// Executable JavaScript for one module location, and its parameter header.
pub(crate) struct ModuleCode {
    pub code: String,
    pub header: Header,
}

/// Transformed modules shared by every compile of a bundle.
pub(crate) type ModuleCache = Arc<Mutex<BTreeMap<String, Arc<ModuleCode>>>>;

#[derive(Debug, Trace, Finalize)]
struct Random {
    seed: u64,
    #[unsafe_ignore_trace]
    streams: RefCell<BTreeMap<String, ChaCha20Rng>>,
}

impl JsData for Random {}

#[derive(Trace, Finalize)]
struct Files {
    #[unsafe_ignore_trace]
    sources: Rc<Sources>,
}

impl JsData for Files {}

fn asset_argument(arguments: &[JsValue]) -> JsResult<String> {
    let location = arguments
        .first()
        .and_then(JsValue::as_string)
        .ok_or_else(|| js_error("Expected a repository alias such as @mount/key"))?
        .to_std_string_escaped();
    asset_alias(&location).map_err(js_error)?;
    Ok(location)
}

fn exists(_: &JsValue, arguments: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let uri = asset_argument(arguments)?;
    let files = context.get_data::<Files>().expect("files were installed");
    files
        .sources
        .exists(&uri)
        .map(JsValue::from)
        .map_err(js_error)
}

fn load(_: &JsValue, arguments: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let uri = asset_argument(arguments)?;
    let files = context.get_data::<Files>().expect("files were installed");
    let (kind, data) = if uri.ends_with(".xml") {
        let mut node = xml::read(&uri, &files.sources).map_err(js_error)?;
        xml::expand_import(&mut node, &files.sources).map_err(js_error)?;
        (
            "xml",
            serde_json::to_value(node).map_err(|e| js_error(e.to_string()))?,
        )
    } else {
        ("json", read_data(&uri, &files.sources).map_err(js_error)?)
    };
    JsValue::from_json(&serde_json::json!({"kind": kind, "data": data}), context)
}

fn include(_: &JsValue, arguments: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let string = |index: usize| {
        arguments
            .get(index)
            .and_then(JsValue::as_string)
            .map(|value| value.to_std_string_escaped())
            .ok_or_else(|| js_error("include requires a source and a filename"))
    };
    let base = string(0)?;
    let file = string(1)?;
    let files = context.get_data::<Files>().expect("files were installed");
    let location = files.sources.resolve(&base, &file).map_err(js_error)?;
    let mut node = xml::read(&location, &files.sources).map_err(js_error)?;
    xml::expand_import(&mut node, &files.sources).map_err(js_error)?;
    let children = serde_json::to_value(node.children).map_err(|e| js_error(e.to_string()))?;
    JsValue::from_json(&children, context)
}

fn model_name(_: &JsValue, arguments: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let argument = |index: usize| {
        arguments
            .get(index)
            .and_then(JsValue::as_string)
            .map(|value| value.to_std_string_escaped())
            .ok_or_else(|| js_error("model name lookup requires a source and a filename"))
    };
    let base = argument(0)?;
    let file = argument(1)?;
    let files = context.get_data::<Files>().expect("files were installed");
    let location = files.sources.resolve(&base, &file).map_err(js_error)?;
    let document = xml::read(&location, &files.sources).map_err(js_error)?;
    let name = document
        .attributes
        .get("model")
        .map(String::as_str)
        .unwrap_or("MuJoCo Model");
    Ok(JsString::from(name).into())
}

fn read_data(location: &str, sources: &Sources) -> Result<Value, String> {
    let bytes = sources.read(location)?;
    if location.ends_with(".json") {
        serde_json::from_slice(&bytes).map_err(|e| format!("{location}: {e}"))
    } else if location.ends_with(".yaml") || location.ends_with(".yml") {
        serde_norway::from_slice(&bytes).map_err(|e| format!("{location}: {e}"))
    } else {
        Err(format!("{location}: expected XML, JSON, or YAML"))
    }
}

struct SetupHooks;

impl HostHooks for SetupHooks {
    fn ensure_can_compile_strings(
        &self,
        _: Realm,
        _: &[JsString],
        _: &JsString,
        _: bool,
        _: &mut Context,
    ) -> JsResult<()> {
        Err(JsNativeError::eval()
            .with_message("Dynamic code compilation is disabled")
            .into())
    }
}

fn random(_: &JsValue, arguments: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let stream = arguments
        .first()
        .and_then(JsValue::as_string)
        .ok_or_else(|| JsNativeError::typ().with_message("RNG stream must be a string"))?
        .to_std_string_escaped();
    let random = context
        .get_data::<Random>()
        .expect("RNG state was installed");
    let mut streams = random.streams.borrow_mut();
    if !streams.contains_key(&stream) && streams.len() >= 1024 {
        return Err(JsNativeError::range()
            .with_message("Too many RNG streams")
            .into());
    }
    let rng = streams.entry(stream.clone()).or_insert_with(|| {
        let mut sha = Sha256::new();
        sha.update(random.seed.to_le_bytes());
        sha.update(stream.as_bytes());
        ChaCha20Rng::from_seed(sha.finalize().into())
    });
    Ok(JsValue::from(rng.random::<f64>()))
}

const PRELUDE: &str = concat!(
    "(function () { const createScopes = ",
    include_str!("scopes.js"),
    "; return (",
    include_str!("setup.js"),
    "); })()",
);
const XML_EXPORTS: &str = concat!(
    include_str!("scopes.js"),
    "(undefined, undefined, __model_name).xmlExports",
);
const HOST: &str = "const m = globalThis.__mjcf;\n\
    export const rng = m.rng, inline = m.inline, rename = m.rename,\n        remove = m.remove, update = m.update, load = m.load, withChildren = m.withChildren,\n        exists = m.exists, tree = m.tree, task = m.task, e = m.e, dist = m.dist;\n";
const HOST_LOCATION: &str = "mjcf:";
const MAX_MODULES: usize = 512;

pub(crate) fn is_module(location: &str) -> bool {
    jsx::source_type(location).is_some()
}

fn js_error(message: impl Into<String>) -> JsError {
    JsNativeError::typ().with_message(message.into()).into()
}

/// Resolves and compiles imports against the same sources used to bundle assets.
struct Loader {
    sources: Rc<Sources>,
    modules: RefCell<BTreeMap<String, Module>>,
    compiled: ModuleCache,
}

fn resolve_specifier(
    sources: &Sources,
    specifier: &str,
    referrer: Option<&str>,
) -> Result<String, String> {
    if specifier == "mjcf" {
        return Ok(HOST_LOCATION.into());
    }
    if specifier.starts_with('@') {
        return sources.resolve_module(specifier, "");
    }
    if specifier.starts_with("./") || specifier.starts_with("../") {
        let referrer = referrer
            .filter(|path| *path != HOST_LOCATION)
            .ok_or_else(|| format!("Relative import {specifier:?} requires a source"))?;
        return sources.resolve_module(specifier, referrer);
    }
    Err(format!("Unsupported import {specifier:?}"))
}

/// Transform one module location into executable JavaScript.
fn transform(location: &str, sources: &Sources) -> Result<ModuleCode, String> {
    let (code, header) = if location == HOST_LOCATION {
        (HOST.into(), Header::new())
    } else if location.ends_with(".xml") {
        let mut node = xml::read(location, sources)?;
        xml::expand_import(&mut node, sources)?;
        let data = serde_json::to_string(&node).map_err(|e| e.to_string())?;
        (
            format!("export default __mjcf_import({data});\n"),
            Header::new(),
        )
    } else if !is_module(location) {
        let value = read_data(location, sources)?;
        let data = serde_json::to_string(&value.to_string()).map_err(|e| e.to_string())?;
        (
            format!("export default JSON.parse({data});\n"),
            Header::new(),
        )
    } else {
        let bytes = sources.read(location)?;
        let text = std::str::from_utf8(&bytes).map_err(|e| format!("{location}: {e}"))?;
        let compiled = jsx::compile(location, text)?;
        (compiled.code, compiled.header)
    };
    Ok(ModuleCode { code, header })
}

/// Transform the static module graph from `entry` ahead of evaluation. Imports that
/// fail to resolve are left for evaluation, which reports them where they are used.
pub(crate) fn prepare(entry: &str, sources: &Sources, cache: &ModuleCache) {
    let mut queue = VecDeque::from([entry.to_owned()]);
    let mut seen = std::collections::BTreeSet::new();
    while let Some(location) = queue.pop_front() {
        if !seen.insert(location.clone()) || seen.len() > MAX_MODULES {
            continue;
        }
        let cached = cache.lock().expect("module cache").get(&location).cloned();
        let code = match cached {
            Some(code) => code,
            None => match transform(&location, sources) {
                Ok(code) => {
                    let code = Arc::new(code);
                    cache
                        .lock()
                        .expect("module cache")
                        .insert(location.clone(), code.clone());
                    code
                }
                Err(_) => continue,
            },
        };
        if !is_module(&location) {
            continue;
        }
        // Scan the emitted JavaScript, so erased type-only imports are not followed.
        let Ok(imports) = jsx::dependencies(&format!("{location}.js"), &code.code) else {
            continue;
        };
        for specifier in imports {
            if let Ok(dependency) = resolve_specifier(sources, &specifier, Some(&location))
                && dependency != HOST_LOCATION
            {
                queue.push_back(dependency);
            }
        }
    }
}

impl Loader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> Result<String, String> {
        resolve_specifier(&self.sources, specifier, referrer)
    }

    fn code(&self, location: &str) -> Result<Arc<ModuleCode>, String> {
        if location == HOST_LOCATION {
            return Ok(Arc::new(ModuleCode {
                code: HOST.into(),
                header: Header::new(),
            }));
        }
        let cached = self
            .compiled
            .lock()
            .expect("module cache")
            .get(location)
            .cloned();
        if let Some(code) = cached {
            return Ok(code);
        }
        let code = Arc::new(transform(location, &self.sources)?);
        self.compiled
            .lock()
            .expect("module cache")
            .insert(location.to_owned(), code.clone());
        Ok(code)
    }

    fn load(&self, location: &str, context: &mut Context) -> JsResult<(Module, Header)> {
        if self.modules.borrow().len() >= MAX_MODULES {
            return Err(js_error("Too many environment modules"));
        }
        let code = self.code(location).map_err(js_error)?;
        let module = Module::parse(
            Source::from_bytes(code.code.as_bytes()).with_path(Path::new(location)),
            None,
            context,
        )
        .map_err(|e| js_error(format!("{location}: {e}")))?;
        self.modules
            .borrow_mut()
            .insert(location.to_owned(), module.clone());
        Ok((module, code.header.clone()))
    }
}

impl ModuleLoader for Loader {
    async fn load_imported_module(
        self: Rc<Self>,
        referrer: Referrer,
        specifier: JsString,
        context: &RefCell<&mut Context>,
    ) -> JsResult<Module> {
        let specifier = specifier.to_std_string_escaped();
        let referrer = referrer.path().map(|p| p.to_string_lossy().into_owned());
        let location =
            self.resolve(&specifier, referrer.as_deref())
                .map_err(|e| match &referrer {
                    Some(r) => js_error(format!("{r}: {e}")),
                    None => js_error(e),
                })?;
        if let Some(module) = self.modules.borrow().get(&location) {
            return Ok(module.clone());
        }
        Ok(self.load(&location, &mut context.borrow_mut())?.0)
    }
}

fn settle(promise: boa_engine::object::builtins::JsPromise, context: &mut Context) -> JsResult<()> {
    context.run_jobs()?;
    match promise.state() {
        PromiseState::Fulfilled(_) => Ok(()),
        PromiseState::Rejected(reason) => Err(JsError::from_opaque(reason)),
        PromiseState::Pending => Err(js_error("Environment module evaluation did not finish")),
    }
}

fn message(error: JsError, context: &mut Context) -> String {
    match error.try_native(context) {
        Ok(native) => native.message().to_string(),
        Err(_) => error.to_string(),
    }
}

#[derive(Deserialize)]
pub(crate) struct RenderedWorld {
    pub document: Node,
    pub exports: BTreeMap<String, String>,
    #[serde(skip)]
    pub task: Option<crate::task::Spec>,
}

pub(crate) fn evaluate(
    location: &str,
    sources: Rc<Sources>,
    seed: u64,
    supplied: &Map<String, Value>,
    compiled: &ModuleCache,
) -> Result<(RenderedWorld, Map<String, Value>), String> {
    let loader = Rc::new(Loader {
        sources: sources.clone(),
        modules: RefCell::new(BTreeMap::new()),
        compiled: compiled.clone(),
    });
    let mut context = Context::builder()
        .module_loader(loader.clone())
        .job_executor(Rc::new(SimpleJobExecutor::new()))
        .host_hooks(Rc::new(SetupHooks))
        .build()
        .map_err(|e| e.to_string())?;
    let result = (|| -> JsResult<(RenderedWorld, Map<String, Value>)> {
        let context = &mut context;
        let limits = context.runtime_limits_mut();
        limits.set_loop_iteration_limit(1_000_000);
        limits.set_recursion_limit(512);
        limits.set_stack_size_limit(1 << 16);
        context.insert_data(Random {
            seed,
            streams: RefCell::new(BTreeMap::new()),
        });
        context.insert_data(Files { sources });
        context.register_global_builtin_callable(
            js_string!("__load"),
            1,
            NativeFunction::from_copy_closure(load),
        )?;
        context.register_global_builtin_callable(
            js_string!("__exists"),
            1,
            NativeFunction::from_copy_closure(exists),
        )?;
        context.register_global_builtin_callable(
            js_string!("__include"),
            2,
            NativeFunction::from_copy_closure(include),
        )?;
        context.register_global_builtin_callable(
            js_string!("__random"),
            1,
            NativeFunction::from_copy_closure(random),
        )?;
        crate::task::js::install(context)?;
        context.register_global_builtin_callable(
            js_string!("__model_name"),
            2,
            NativeFunction::from_copy_closure(model_name),
        )?;
        let runtime = context.eval(Source::from_bytes(PRELUDE))?;
        let runtime = runtime
            .as_object()
            .ok_or_else(|| js_error("setup prelude did not return a runtime"))?;
        let (module, header) = loader.load(location, context)?;
        let promise = module.load_link_evaluate(context);
        settle(promise, context)?;
        let namespace = JsValue::from(module.namespace(context));
        let sample = runtime.get(js_string!("sample"), context)?;
        let sampled = sample
            .as_callable()
            .expect("runtime.sample")
            .call(&runtime.clone().into(), &[namespace.clone()], context)?
            .to_json(context)?;
        let sampled = match sampled {
            Some(Value::Object(map)) => map,
            _ => return Err(js_error("distribution() must return an object")),
        };
        let parameters = jsx::resolve(location, &header, supplied, &sampled).map_err(js_error)?;
        let params = JsValue::from_json(&Value::Object(parameters.clone()), context)?;
        let build = runtime.get(js_string!("build"), context)?;
        let rendered = build
            .as_callable()
            .expect("runtime.build")
            .call(
                &runtime.into(),
                &[namespace, params, JsString::from(location).into()],
                context,
            )?
            .to_json(context)?
            .ok_or_else(|| js_error("model() produced no document"))?;
        let mut world: RenderedWorld = serde_json::from_value(rendered)
            .map_err(|e| js_error(format!("Invalid MJCF tree: {e}")))?;
        world.task = crate::task::js::take(context);
        Ok((world, parameters))
    })();
    result.map_err(|error| format!("{location}: {}", message(error, &mut context)))
}

pub(crate) fn xml_exports(
    document: &Node,
    sources: Rc<Sources>,
) -> Result<BTreeMap<String, String>, String> {
    let mut context = Context::default();
    let result = (|| -> JsResult<_> {
        context.insert_data(Files { sources });
        context.register_global_builtin_callable(
            js_string!("__model_name"),
            2,
            NativeFunction::from_copy_closure(model_name),
        )?;
        let resolve = context.eval(Source::from_bytes(XML_EXPORTS))?;
        let data = serde_json::to_value(document).map_err(|e| js_error(e.to_string()))?;
        let document = JsValue::from_json(&data, &mut context)?;
        let exports = resolve
            .as_callable()
            .expect("xmlExports")
            .call(&JsValue::undefined(), &[document], &mut context)?
            .to_json(&mut context)?
            .ok_or_else(|| js_error("XML name inspection produced no exports"))?;
        serde_json::from_value(exports).map_err(|e| js_error(e.to_string()))
    })();
    result.map_err(|error| message(error, &mut context))
}

pub(crate) fn header(location: &str, bytes: &[u8]) -> Result<Header, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("{location}: {e}"))?;
    Ok(jsx::compile(location, text)?.header)
}
