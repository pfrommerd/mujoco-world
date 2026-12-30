use super::*;
use gloo_events::{EventListener, EventListenerOptions};
use web_sys::{KeyboardEvent, PointerEvent, WheelEvent};

enum Mode {
    Orbit,
    Drag,
    None,
}
pub(super) struct Pointer {
    id: i32,
    x: i32,
    y: i32,
    mode: Mode,
}

pub(super) fn schedule(mut state: AppState) {
    state.runtime.write().frame = Some(gloo_render::request_animation_frame(move |now| {
        if !*state.failed.peek() {
            if let Err(e) = frame(state, now) {
                state.fail(e)
            }
        }
        schedule(state);
    }));
}

fn frame(state: AppState, now: f64) -> Result<(), String> {
    let mut runtime = state.runtime;
    let mut rt = runtime.write();
    let Runtime {
        viewer,
        canvas,
        elapsed,
        dirty,
        last,
        refreshed,
        ..
    } = &mut *rt;
    let dt = (now - last.replace(now).unwrap_or(now)) / 1000.;
    let (Some(v), Some(canvas)) = (viewer, canvas) else {
        return Ok(());
    };
    if *state.playing.peek() {
        let step = v.timestep();
        *elapsed = (*elapsed + dt.min(0.1)).min(step * 128.);
        let ticks = (*elapsed / step).floor() as u32;
        if ticks > 0 {
            *elapsed -= ticks as f64 * step;
            v.advance(ticks)?;
            *dirty = true;
        }
    }
    let ratio = window().device_pixel_ratio().min(2.);
    let size = |n: i32| (n as f64 * ratio).round().max(1.) as u32;
    let (w, h) = (size(canvas.client_width()), size(canvas.client_height()));
    if *dirty || w != canvas.width() || h != canvas.height() {
        v.render(w, h)?;
        *dirty = false;
    }
    let ended = v.ended() && *state.playing.peek();
    let refresh = ended || (*state.playing.peek() && now - *refreshed >= 80.);
    if refresh {
        *refreshed = now
    }
    drop(rt);
    if ended {
        state.play(false)
    }
    if refresh {
        state.refresh()
    }
    Ok(())
}

fn coords(canvas: &HtmlCanvasElement, e: &PointerEvent) -> (f64, f64) {
    let rect = canvas.get_bounding_client_rect();
    (
        2. * (e.client_x() as f64 - rect.left()) / rect.width() - 1.,
        1. - 2. * (e.client_y() as f64 - rect.top()) / rect.height(),
    )
}

pub(super) fn bind(mut state: AppState, canvas: &HtmlCanvasElement) -> Vec<EventListener> {
    let mut listeners = Vec::new();
    let active = EventListenerOptions::enable_prevent_default();
    for down in [true, false] {
        listeners.push(EventListener::new_with_options(
            canvas,
            if down { "keydown" } else { "keyup" },
            active,
            move |event| {
                let e = event.unchecked_ref::<KeyboardEvent>();
                if down
                    && (!*state.playing.peek()
                        || state.loading.peek().is_some()
                        || e.alt_key()
                        || e.ctrl_key()
                        || e.meta_key()
                        || e.shift_key()
                        || e.is_composing())
                {
                    return;
                }
                let index = state
                    .panel
                    .peek()
                    .keys
                    .iter()
                    .position(|k| k.code == e.code());
                if let Some(i) = index {
                    e.prevent_default();
                    if !e.repeat() {
                        state.update(|v| {
                            v.keyboard_key(i, down);
                            Ok(())
                        });
                        if !down {
                            state.refresh()
                        }
                    }
                }
            },
        ));
    }
    for (target, event) in [
        (window().unchecked_into(), "blur"),
        (document().unchecked_into(), "visibilitychange"),
        (
            canvas.clone().unchecked_into::<web_sys::EventTarget>(),
            "blur",
        ),
    ] {
        listeners.push(EventListener::new(&target, event, move |_| {
            state.update(|v| {
                v.clear_keyboard();
                v.end_drag();
                Ok(())
            });
            state.refresh();
            let mut rt = state.runtime.write();
            rt.pointer = None;
            rt.last = None;
            rt.elapsed = 0.;
        }));
    }
    listeners.push(EventListener::new(canvas, "pointerdown", move |event| {
        let e = event.unchecked_ref::<PointerEvent>();
        if e.button() != 0 || state.runtime.peek().pointer.is_some() || *state.busy.peek() {
            return;
        }
        let c = e
            .current_target()
            .unwrap()
            .unchecked_into::<HtmlCanvasElement>();
        if !state.panel.peek().keys.is_empty() {
            let _ = c.focus();
        }
        let _ = c.set_pointer_capture(e.pointer_id());
        let mut mode = Mode::Orbit;
        if e.shift_key() {
            let (x, y) = coords(&c, e);
            state.update(|v| {
                mode = if v.begin_drag(x, y) {
                    Mode::Drag
                } else {
                    Mode::None
                };
                Ok(())
            });
        }
        state.runtime.write().pointer = Some(Pointer {
            id: e.pointer_id(),
            x: e.client_x(),
            y: e.client_y(),
            mode,
        });
    }));
    listeners.push(EventListener::new(canvas, "pointermove", move |event| {
        let e = event.unchecked_ref::<PointerEvent>();
        let Some(mut p) = state.runtime.write().pointer.take() else {
            return;
        };
        if p.id == e.pointer_id() {
            match p.mode {
                Mode::Drag => {
                    let (x, y) = coords(&e.current_target().unwrap().unchecked_into(), e);
                    let mut moved = false;
                    state.update(|v| v.move_drag(x, y).map(|value| moved = value));
                    if moved {
                        state.refresh()
                    }
                }
                Mode::Orbit => {
                    state.update(|v| {
                        v.orbit((e.client_x() - p.x) as f64, (e.client_y() - p.y) as f64);
                        Ok(())
                    });
                    state.panel.write().camera = -1;
                }
                Mode::None => {}
            }
            p.x = e.client_x();
            p.y = e.client_y();
        }
        state.runtime.write().pointer = Some(p);
    }));
    for event in ["pointerup", "pointercancel", "lostpointercapture"] {
        listeners.push(EventListener::new(canvas, event, move |e| {
            if state
                .runtime
                .peek()
                .pointer
                .as_ref()
                .is_some_and(|p| p.id == e.unchecked_ref::<PointerEvent>().pointer_id())
            {
                state.runtime.write().pointer = None;
                state.update(|v| {
                    v.end_drag();
                    Ok(())
                });
            }
        }));
    }
    listeners.push(EventListener::new_with_options(
        canvas,
        "wheel",
        active,
        move |event| {
            event.prevent_default();
            if state.runtime.peek().pointer.is_some() {
                return;
            }
            let e = event.unchecked_ref::<WheelEvent>();
            let delta = e.delta_y()
                * match e.delta_mode() {
                    1 => 16.,
                    2 => 300.,
                    _ => 1.,
                };
            state.update(|v| {
                v.zoom(delta);
                Ok(())
            });
            state.panel.write().camera = -1;
        },
    ));
    listeners
}
