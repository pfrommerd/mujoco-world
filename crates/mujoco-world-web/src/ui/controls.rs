use super::*;

// Group conventions from content/robots/groups.ts.
const NAMES: [&str; 6] = [
    "0 · visual + collision",
    "1 · visual",
    "2",
    "3 · collision",
    "4 · markers",
    "5 · sites",
];

#[component]
pub(super) fn Controls(mut state: AppState) -> Element {
    let p = state.panel.read();
    rsx! {
        details { id: "groups",
            summary { "Geometry groups" }
            div { id: "group-toggles",
                for (i, shown) in p.groups.iter().flatten().enumerate() {
                    label {
                        input {
                            r#type: "checkbox",
                            checked: *shown,
                            disabled: *state.busy.read(),
                            onchange: move |e| {
                                state.update(|v| v.set_group(i, e.checked()));
                                state.refresh();
                            },
                        }
                        "{NAMES[i]}"
                    }
                }
            }
        }
        details { id: "keyboard", open: true, hidden: p.keys.is_empty(),
            summary { "Keyboard controls" }
            dl { id: "bindings",
                for key in &p.keys {
                    dt {
                        kbd { {key.code.trim_start_matches("Key").trim_start_matches("Digit")} }
                    }
                    dd { "{key.label}" }
                }
            }
        }
        if p.has_sensors {
            details {
                id: "sensors",
                ontoggle: move |_| {
                    let open = element("sensors").has_attribute("open");
                    state.panel.write().sensors = open.then(String::new);
                    state.refresh();
                },
                summary { "Sensors" }
                pre { id: "samples", {p.sensors.as_deref().unwrap_or_default()} }
            }
        }
        details { id: "actuators", open: true, hidden: p.controls.is_empty(),
            summary { "Actuator controls" }
            div { id: "inputs",
                for (i, (name, value)) in p.controls.iter().enumerate() {
                    label {
                        span { "{name}" }
                        input {
                            id: "actuator-{i}",
                            r#type: "number",
                            step: "any",
                            value: "{value}",
                            disabled: *state.busy.read(),
                            onchange: move |e| {
                                if let Ok(value) = e.value().parse::<f64>() && value.is_finite() {
                                    state.update(|v| v.set_control(i, value));
                                    state.refresh();
                                } else {
                                    element(&format!("actuator-{i}"))
                                        .unchecked_into::<web_sys::HtmlInputElement>()
                                        .set_value_as_number(state.panel.peek().controls[i].1);
                                }
                            },
                        }
                    }
                }
            }
        }
    }
}
