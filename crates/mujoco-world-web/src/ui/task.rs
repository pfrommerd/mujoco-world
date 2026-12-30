use super::*;

async fn toggle(mut state: AppState) {
    if *state.busy.peek() || state.loading.peek().is_some() {
        return;
    }
    let Some(mut v) = state.runtime.write().viewer.take() else {
        return;
    };
    state.busy.set(true);
    state.runtime.write().pointer = None;
    v.end_drag();
    v.clear_keyboard();
    let observing = state.panel.peek().observing;
    let result = if observing {
        v.disable_observation();
        Ok(())
    } else {
        v.enable_observation(element("observation-image").unchecked_into())
            .await
    };
    match result {
        Ok(()) => state.panel.write().observing = !observing,
        Err(e) => state.status.set(e),
    }
    state.runtime.write().viewer = Some(v);
    state.runtime.write().dirty = true;
    state.busy.set(false);
}

#[component]
pub(super) fn Task(state: AppState) -> Element {
    let p = state.panel.read();
    rsx! {
        details { id: "task", open: true, hidden: p.output.is_none(),
            summary { "Task" }
            if let Some(out) = &p.output {
                dl { id: "outcome",
                    dt { "Reward" }
                    dd { "{out.reward:.6}" }
                    dt { "Success" }
                    dd {
                        if out.success {
                            "Yes"
                        } else {
                            "No"
                        }
                    }
                    dt { "Status" }
                    dd {
                        if out.terminated {
                            "Terminated"
                        } else if out.truncated {
                            "Horizon reached"
                        } else {
                            "Active"
                        }
                    }
                    if !out.reset_valid {
                        dt { "Reset" }
                        dd { "Separation not reached" }
                    }
                    for (name, holds) in &out.subgoals {
                        dt { "{name}" }
                        dd {
                            if *holds {
                                "Done"
                            } else {
                                "Pending"
                            }
                        }
                    }
                }
                label { r#for: "observation", "State observation" }
                pre { id: "observation",
                    {serde_json::to_string_pretty(&out.observation).unwrap_or_default()}
                }
                button {
                    id: "image",
                    disabled: *state.busy.read() || state.loading.read().is_some(),
                    aria_expanded: "{p.observing}",
                    onclick: move |_| toggle(state),
                    if p.observing {
                        "Hide image observation"
                    } else {
                        "Show image observation"
                    }
                }
                canvas {
                    id: "observation-image",
                    aria_label: "Image observation",
                    hidden: !p.observing,
                }
            }
        }
    }
}
