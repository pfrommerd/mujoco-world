use super::*;
use js_sys::{Reflect, Uint8Array};
use serde::Deserialize;
use wasm_bindgen::JsValue;
use wasm_bindgen_futures::JsFuture;
use web_sys::{ReadableStreamDefaultReader, Response};

#[derive(Clone, PartialEq)]
pub(super) struct Progress {
    message: String,
    total: Option<u64>,
    received: u64,
}
impl Progress {
    pub fn new(message: &str) -> Self {
        Self {
            message: message.into(),
            total: None,
            received: 0,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Manifest {
    task_seed: String,
    load_path: Option<String>,
    model: Option<String>,
    world_bytes: Option<u64>,
}

fn js_error(e: JsValue) -> String {
    format!("{e:?}")
}
async fn fetch(path: &str) -> Result<Response, String> {
    let res: Response = JsFuture::from(window().fetch_with_str(path))
        .await
        .map_err(js_error)?
        .unchecked_into();
    if !res.ok() {
        let body = text(&res).await.unwrap_or_default();
        let json: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        return Err(json["error"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Could not load {path} (HTTP {})", res.status())));
    }
    Ok(res)
}
async fn text(res: &Response) -> Result<String, String> {
    JsFuture::from(res.text().map_err(js_error)?)
        .await
        .map_err(js_error)?
        .as_string()
        .ok_or("Invalid response".into())
}

pub(super) async fn open(mut state: AppState) {
    let result = initial(state).await;
    state.loading.set(None);
    if let Err(e) = result {
        state.fail(e)
    }
}
async fn initial(mut state: AppState) -> Result<(), String> {
    if !window().is_secure_context()
        || Reflect::get(&window().navigator(), &"gpu".into())
            .map_err(js_error)?
            .is_undefined()
    {
        return Err("WebGPU is unavailable. Open this page in a WebGPU-capable browser on localhost or HTTPS.".into());
    }
    let manifest: Manifest = serde_json::from_str(&text(&fetch("./world.json").await?).await?)
        .map_err(|e| e.to_string())?;
    let seed = manifest
        .task_seed
        .parse()
        .map_err(|_| "Invalid task seed")?;
    if let Some(endpoint) = manifest.load_path {
        state.source.set(Some((endpoint, seed)));
        return Ok(());
    }
    let entry = manifest.model.ok_or("Invalid model entry")?;
    if entry.contains(['/', '\\'])
        || !matches!(entry.to_ascii_lowercase().rsplit_once('.'),Some((stem,"mjz"|"zip"|"mjb")) if !stem.is_empty())
    {
        return Err("Invalid model entry".into());
    }
    let url = format!("./world/{}", js_sys::encode_uri_component(&entry));
    load(state, url, entry, seed, manifest.world_bytes).await
}

async fn load(
    mut state: AppState,
    url: String,
    entry: String,
    seed: u64,
    size: Option<u64>,
) -> Result<(), String> {
    let res = fetch(&url).await?;
    let total = size
        .or_else(|| {
            let headers = res.headers();
            if headers
                .get("content-encoding")
                .ok()
                .flatten()
                .is_some_and(|e| !e.eq_ignore_ascii_case("identity"))
            {
                return None;
            }
            headers.get("content-length").ok()??.parse().ok()
        })
        .filter(|n| *n > 0);
    let mut progress = Progress::new("Downloading world…");
    if let Some(n) = total {
        let size = if n >= 1_000_000 {
            format!("{:.1} MB", n as f64 / 1e6)
        } else if n >= 1000 {
            format!("{:.1} kB", n as f64 / 1e3)
        } else {
            format!("{n} bytes")
        };
        progress.message = format!("Downloading world ({size})…");
        progress.total = Some(n);
    }
    state.loading.set(Some(progress.clone()));
    let reader: ReadableStreamDefaultReader = res
        .body()
        .ok_or("Empty world")?
        .get_reader()
        .unchecked_into();
    let mut bytes = Vec::new();
    loop {
        let part = JsFuture::from(reader.read()).await.map_err(js_error)?;
        if Reflect::get(&part, &"done".into())
            .map_err(js_error)?
            .is_truthy()
        {
            break;
        }
        let chunk: Uint8Array = Reflect::get(&part, &"value".into())
            .map_err(js_error)?
            .unchecked_into();
        let offset = bytes.len();
        bytes.resize(offset + chunk.length() as usize, 0);
        chunk.copy_to(&mut bytes[offset..]);
        if total.is_some() {
            progress.received = bytes.len() as u64;
            state.loading.set(Some(progress.clone()))
        }
    }
    state
        .loading
        .set(Some(Progress::new("Starting simulation…")));
    let canvas: HtmlCanvasElement = document()
        .create_element("canvas")
        .map_err(js_error)?
        .unchecked_into();
    canvas.set_id("view");
    canvas
        .set_attribute("aria-label", "Interactive 3D simulation")
        .map_err(js_error)?;
    let mut viewer = Viewer::load(canvas.clone(), entry, bytes, seed).await?;
    viewer.render(900, 600)?;
    let keys = viewer.world.keyboard.help.clone();
    if !keys.is_empty() {
        canvas.set_tab_index(0);
        canvas
            .set_attribute("aria-describedby", "keyboard")
            .map_err(js_error)?;
    }
    let title = viewer.name();
    document().set_title(&format!("{title} · MuJoCo world viewer"));
    state.panel.set(Panel {
        title,
        keys,
        has_sensors: !viewer.world.model.sensors().is_empty(),
        cameras: viewer.camera_names(),
        controls: viewer
            .control_names()
            .into_iter()
            .map(|name| (name, 0.))
            .collect(),
        ..Default::default()
    });
    element("canvas-host").replace_children_with_node_1(&canvas);
    state.runtime.set(Runtime {
        viewer: Some(viewer),
        canvas: Some(canvas.clone()),
        _listeners: viewport::bind(state, &canvas),
        dirty: true,
        ..Default::default()
    });
    state.play(false);
    state.failed.set(false);
    state.status.set(String::new());
    state.refresh();
    viewport::schedule(state);
    Ok(())
}

#[component]
pub(super) fn Picker(mut state: AppState) -> Element {
    let loading = state.loading.read();
    let progress = loading.as_ref();
    let total = progress.and_then(|p| p.total);
    rsx! {
        form {
            id: "world-picker",
            hidden: state.source.read().is_none(),
            onsubmit: move |e| {
                e.prevent_default();
                let Some((endpoint, seed)) = state.source.peek().clone() else { return };
                let path = element("world-path")
                    .unchecked_into::<web_sys::HtmlInputElement>()
                    .value();
                if path.trim().is_empty() || state.loading.peek().is_some() || *state.busy.peek()
                {
                    return;
                }
                state.loading.set(Some(Progress::new("Compiling world…")));
                state.status.set(String::new());
                state
                    .update(|v| {
                        v.clear_keyboard();
                        Ok(())
                    });
                let url = format!("{endpoint}/{}", js_sys::encode_uri_component(path.trim()));
                spawn(async move {
                    if let Err(e) = load(state, url, "model.mjb".into(), seed, None).await {
                        state.status.set(e)
                    }
                    state.loading.set(None);
                });
            },
            label { r#for: "world-path", "World path" }
            input {
                id: "world-path",
                name: "path",
                r#type: "text",
                placeholder: "examples/world.tsx or @pusht/pusht",
                required: true,
                spellcheck: false,
                autocomplete: "off",
            }
            button {
                id: "load-world",
                r#type: "submit",
                disabled: loading.is_some() || *state.busy.read(),
                "Load"
            }
        }
        div { id: "world-loading", hidden: loading.is_none(),
            p { id: "world-loading-message", role: "status",
                {progress.map(|p| p.message.as_str()).unwrap_or_default()}
            }
            progress {
                id: "world-progress",
                aria_label: "World loading progress",
                max: total.map(|n| n.to_string()),
                value: total.map(|_| progress.unwrap().received.to_string()),
            }
        }
    }
}
