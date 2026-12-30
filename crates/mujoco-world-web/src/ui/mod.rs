//! Dioxus owns the controls. The animation callback owns the mutable simulation.
mod controls;
mod loader;
mod playback;
mod task;
mod viewport;

use crate::viewer::Viewer;
use dioxus::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

pub fn launch() {
    dioxus::launch(App)
}

fn window() -> web_sys::Window {
    web_sys::window().unwrap()
}
fn document() -> web_sys::Document {
    window().document().unwrap()
}
fn element(id: &str) -> web_sys::Element {
    document().get_element_by_id(id).unwrap()
}

#[derive(Default)]
struct Runtime {
    viewer: Option<Viewer>,
    canvas: Option<HtmlCanvasElement>,
    _listeners: Vec<gloo_events::EventListener>,
    frame: Option<gloo_render::AnimationFrame>,
    last: Option<f64>,
    refreshed: f64,
    elapsed: f64,
    dirty: bool,
    pointer: Option<viewport::Pointer>,
}

// Only the view model is reactive. The frame loop never subscribes to or
// invalidates components through the large, mutable renderer and physics state.
#[derive(Default, Clone, PartialEq)]
struct Panel {
    title: String,
    cameras: Vec<String>,
    controls: Vec<(String, f64)>,
    keys: Vec<crate::keyboard::Help>,
    groups: Option<crate::renderer::Groups>,
    camera: i32,
    time: f64,
    output: Option<crate::task::Output>,
    ended: bool,
    observing: bool,
    has_sensors: bool,
    sensors: Option<String>,
}

#[derive(Clone, Copy, PartialEq)]
struct AppState {
    runtime: Signal<Runtime>,
    panel: Signal<Panel>,
    playing: Signal<bool>,
    failed: Signal<bool>,
    status: Signal<String>,
    busy: Signal<bool>,
    loading: Signal<Option<loader::Progress>>,
    source: Signal<Option<(String, u64)>>,
}

impl AppState {
    fn update(mut self, f: impl FnOnce(&mut Viewer) -> Result<(), String>) {
        let mut rt = self.runtime.write();
        let Some(v) = rt.viewer.as_mut() else { return };
        let result = f(v);
        rt.dirty = true;
        drop(rt);
        if let Err(e) = result {
            self.fail(e)
        }
    }
    fn play(mut self, on: bool) {
        self.playing.set(on);
        self.runtime.write().elapsed = 0.;
        if !on {
            self.update(|v| {
                v.clear_keyboard();
                Ok(())
            })
        }
    }
    fn fail(mut self, e: String) {
        self.failed.set(true);
        self.play(false);
        self.status.set(e);
    }
    fn refresh(mut self) {
        let rt = self.runtime.peek();
        let Some(v) = rt.viewer.as_ref() else { return };
        let mut p = self.panel.write();
        p.time = v.time();
        p.output = v.output.clone();
        p.ended = v.ended();
        p.camera = v.camera_index();
        p.groups = Some(v.groups());
        if p.sensors.is_some() {
            let samples: Vec<_> = v
                .world
                .model
                .sensors()
                .iter()
                .enumerate()
                .map(|(i, sensor)| (&sensor.name, v.world.data.sensor(i).unwrap_or_default()))
                .collect();
            p.sensors = serde_json::to_string_pretty(&samples).ok();
        }
        for (id, (_, value)) in p.controls.iter_mut().enumerate() {
            if let Ok(x) = v.control(id) {
                *value = x
            }
        }
    }
}

#[component]
fn App() -> Element {
    let state = AppState {
        runtime: use_signal(Runtime::default),
        panel: use_signal(Panel::default),
        playing: use_signal(|| false),
        failed: use_signal(|| false),
        status: use_signal(String::new),
        busy: use_signal(|| false),
        loading: use_signal(|| Some(loader::Progress::new("Loading world…"))),
        source: use_signal(|| None),
    };
    use_future(move || loader::open(state));
    let panel = state.panel.read();
    let title = if panel.title.is_empty() {
        "MuJoCo world viewer"
    } else {
        &panel.title
    };
    rsx! {
        style { {include_str!("../../assets/viewer.css")} }
        main {
            header {
                h1 { id: "title", "{title}" }
                loader::Picker { state }
                p { id: "status", role: "status", "{state.status}" }
            }
            div { id: "workspace", hidden: panel.groups.is_none(),
                section { class: "viewport", aria_label: "Simulation view",
                    div { id: "canvas-host" }
                    playback::Toolbar { state }
                    p { class: "help",
                        "Drag to orbit. Scroll to zoom. Shift-drag a body to apply force while the simulation runs."
                    }
                }
                aside { id: "sidebar", aria_label: "Simulation controls",
                    controls::Controls { state }
                    task::Task { state }
                }
            }
        }
    }
}
