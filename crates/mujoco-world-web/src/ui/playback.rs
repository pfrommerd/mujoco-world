use super::*;

#[component]
pub(super) fn Toolbar(mut state: AppState) -> Element {
    let p = state.panel.read();
    let busy = *state.busy.read();
    let disabled = busy || *state.failed.read() || p.ended;
    let playing = *state.playing.read();
    rsx! {
        div { class: "toolbar",
            div { class: "playback",
                button {
                    id: "play",
                    disabled,
                    onclick: move |_| {
                        state.play(!playing);
                        if !playing && !state.panel.peek().keys.is_empty() {
                            let _ = element("view").unchecked_into::<HtmlCanvasElement>().focus();
                        }
                        state.refresh();
                    },
                    if playing {
                        "Pause"
                    } else {
                        "Play"
                    }
                }
                button {
                    id: "step",
                    disabled,
                    onclick: move |_| {
                        state.play(false);
                        state.update(|v| v.advance(1).map(|_| ()));
                        state.refresh();
                    },
                    "Single step"
                }
                button {
                    id: "reset",
                    disabled: busy,
                    onclick: move |_| {
                        state.play(false);
                        state.failed.set(false);
                        state.status.set(String::new());
                        state.update(Viewer::reset);
                        state.refresh();
                    },
                    "Reset"
                }
            }
            label {
                "Camera "
                select {
                    id: "camera",
                    disabled: busy,
                    onchange: move |e| {
                        if let Ok(id) = e.value().parse() {
                            state.update(|v| v.select_camera(id));
                            state.refresh()
                        }
                    },
                    option { value: "-1", selected: p.camera == -1, "Orbit" }
                    for (i, name) in p.cameras.iter().enumerate() {
                        option { value: "{i}", selected: p.camera == i as i32,
                            if name.is_empty() {
                                "Camera {i+1}"
                            } else {
                                "{name}"
                            }
                        }
                    }
                }
            }
            output { id: "time", aria_label: "Simulation time", "{p.time:.3} s" }
        }
    }
}
