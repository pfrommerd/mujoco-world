use mujoco_core::{Assets, Drag};
use nalgebra::Vector3;
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

use crate::{
    World,
    renderer::{self, DEFAULT_GROUPS, Groups, Orbit, Renderer, View},
    task::Output,
};

type V3 = Vector3<f64>;

#[wasm_bindgen]
pub struct Viewer {
    world: World,
    renderer: Renderer,
    observation: Option<Renderer>,
    orbit: Orbit,
    camera: Option<usize>,
    /// Geometry groups drawn in the main view (image observations use the defaults).
    groups: Groups,
    controls: Vec<(String, usize)>,
    output: Option<Output>,
    drag_plane: Option<(V3, V3)>,
}

fn js_error(error: impl ToString) -> JsValue {
    js_sys::Error::new(&error.to_string()).into()
}

#[wasm_bindgen]
impl Viewer {
    pub async fn load(
        canvas: HtmlCanvasElement,
        entry: String,
        model: Vec<u8>,
        seed: u64,
    ) -> Result<Viewer, JsValue> {
        let world =
            World::load_bytes(&entry, &model, &Assets::new(), "", seed).map_err(js_error)?;
        let renderer = Renderer::new(canvas, &world.model)
            .await
            .map_err(js_error)?;
        let orbit = Orbit::frame(&world.model, &world.data);
        let camera = world
            .task
            .as_ref()
            .and_then(|(task, _)| task.camera())
            .map(|(_, id)| id);
        let controls = if let Some((task, _)) = &world.task {
            task.actions().to_vec()
        } else {
            world
                .model
                .control_names()
                .enumerate()
                .map(|(i, name)| (name, i))
                .collect()
        };
        let output = world
            .task
            .as_ref()
            .map(|(task, run)| task.evaluate(&world.data, run))
            .transpose()
            .map_err(js_error)?;
        Ok(Self {
            world,
            renderer,
            observation: None,
            orbit,
            camera,
            groups: DEFAULT_GROUPS,
            controls,
            output,
            drag_plane: None,
        })
    }

    pub fn name(&self) -> String {
        self.world.model.name().to_owned()
    }
    pub fn timestep(&self) -> f64 {
        self.world.model.timestep()
    }
    pub fn time(&self) -> f64 {
        self.world.data.time()
    }
    pub fn has_task(&self) -> bool {
        self.world.task.is_some()
    }
    pub fn control_names(&self) -> Vec<String> {
        self.controls.iter().map(|(name, _)| name.clone()).collect()
    }
    pub fn sensor_names(&self) -> Vec<String> {
        self.world
            .model
            .sensors()
            .iter()
            .map(|sensor| sensor.name.clone())
            .collect()
    }
    pub fn sensor(&self, index: usize) -> Result<Vec<f64>, JsValue> {
        self.world
            .data
            .sensor(index)
            .map(<[f64]>::to_vec)
            .ok_or_else(|| js_error("Unknown sensor"))
    }
    pub fn camera_names(&self) -> Vec<String> {
        self.world
            .model
            .cameras()
            .iter()
            .map(|camera| camera.name.clone())
            .collect()
    }
    pub fn camera_index(&self) -> i32 {
        self.camera.map_or(-1, |i| i as i32)
    }
    pub fn control(&self, index: usize) -> Result<f64, JsValue> {
        let &(_, id) = self
            .controls
            .get(index)
            .ok_or_else(|| js_error("Unknown control"))?;
        Ok(self.world.data.ctrl()[id])
    }

    pub fn set_control(&mut self, index: usize, value: f64) -> Result<(), JsValue> {
        let &(_, id) = self
            .controls
            .get(index)
            .ok_or_else(|| js_error("Unknown control"))?;
        if !value.is_finite() {
            return Err(js_error("Control value must be finite"));
        }
        self.world.data.ctrl_mut()[id] = value;
        Ok(())
    }

    pub fn keyboard_bindings(&self) -> Result<String, JsValue> {
        self.world.keyboard.help().map_err(js_error)
    }

    pub fn keyboard_key(&mut self, index: usize, down: bool) {
        self.world.keyboard.key(index, down);
    }

    pub fn clear_keyboard(&mut self) {
        self.world.keyboard.clear();
    }

    pub fn task_output(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.output).map_err(js_error)
    }

    pub fn ended(&self) -> bool {
        self.output
            .as_ref()
            .is_some_and(|out| out.terminated || out.truncated)
    }

    /// Advance normal model timesteps. Task evaluation observes the result of each step.
    pub fn advance(&mut self, ticks: u32) -> Result<u32, JsValue> {
        let ticks = ticks.min(128);
        let mut completed = 0;
        for _ in 0..ticks {
            if self.ended() {
                break;
            }
            let world = &mut self.world;
            world
                .keyboard
                .tick(world.data.ctrl_mut(), world.model.timestep());
            world.data.step().map_err(js_error)?;
            if let Some((task, run)) = &mut world.task {
                // Contacts come from the collision pass at the start of a step; refresh
                // them for the new positions when the task reads them.
                if task.uses_contacts() {
                    world.data.forward().map_err(js_error)?;
                }
                self.output = Some(task.record_tick(&world.data, run).map_err(js_error)?);
            }
            completed += 1;
        }
        Ok(completed)
    }

    pub fn reset(&mut self) -> Result<(), JsValue> {
        self.end_drag();
        self.world.reset().map_err(js_error)?;
        self.output = self
            .world
            .task
            .as_ref()
            .map(|(task, run)| task.evaluate(&self.world.data, run))
            .transpose()
            .map_err(js_error)?;
        Ok(())
    }

    /// Whether each of the six geometry groups is drawn in the main view.
    pub fn groups(&self) -> Vec<u8> {
        self.groups.map(u8::from).to_vec()
    }

    pub fn set_group(&mut self, group: usize, visible: bool) -> Result<(), JsValue> {
        let slot = self
            .groups
            .get_mut(group)
            .ok_or_else(|| js_error(format!("geometry group {group} is not in 0-5")))?;
        *slot = visible;
        Ok(())
    }

    pub fn select_camera(&mut self, camera: i32) -> Result<(), JsValue> {
        self.end_drag();
        self.camera = if camera == -1 {
            None
        } else if camera >= 0 && (camera as usize) < self.world.model.cameras().len() {
            Some(camera as usize)
        } else {
            return Err(js_error("Invalid camera"));
        };
        Ok(())
    }

    pub fn orbit(&mut self, dx: f64, dy: f64) {
        self.orbit.yaw -= dx * 0.007;
        self.orbit.pitch = (self.orbit.pitch + dy * 0.007).clamp(-1.54, 1.54);
        self.camera = None;
    }

    pub fn zoom(&mut self, delta: f64) {
        let ratio = (delta * 0.001).clamp(-2., 2.).exp();
        self.orbit.distance =
            (self.orbit.distance * ratio).clamp(self.orbit.scale * 0.04, self.orbit.scale * 120.);
        self.camera = None;
    }

    pub fn begin_drag(&mut self, x: f64, y: f64) -> bool {
        let view = self.view();
        let Some((origin, direction)) = view.ray(x, y) else {
            return false;
        };
        let Some((body, point)) = renderer::pick(
            &self.world.model,
            &self.world.data,
            origin,
            direction,
            self.orbit.scale,
        ) else {
            return false;
        };
        let local_point = self.world.data.body_poses()[body]
            .inverse_transform_point(&point.into())
            .coords;
        self.world.data.drag = Some(Drag {
            body,
            local_point,
            target: point,
        });
        self.drag_plane = Some((point, view.pose.rotation * V3::z()));
        true
    }

    pub fn move_drag(&mut self, x: f64, y: f64) -> Result<bool, JsValue> {
        let Some((point, normal)) = self.drag_plane else {
            return Ok(false);
        };
        let Some((origin, direction)) = self.view().ray(x, y) else {
            return Ok(false);
        };
        let denominator = normal.dot(&direction);
        if denominator.abs() < 1e-9 {
            return Ok(false);
        }
        let distance = normal.dot(&(point - origin)) / denominator;
        if distance > 0.
            && let Some(drag) = &mut self.world.data.drag
        {
            drag.target = origin + direction * distance;
            if self.world.model.body_mocap_id(drag.body).is_some() {
                self.world.data.forward().map_err(js_error)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn end_drag(&mut self) {
        self.drag_plane = None;
        self.world.data.drag = None;
    }

    pub async fn enable_observation(&mut self, canvas: HtmlCanvasElement) -> Result<(), JsValue> {
        let task = self
            .world
            .task
            .as_ref()
            .ok_or_else(|| js_error("This world has no task"))?;
        let [width, height] = task.0.image();
        canvas.set_width(width);
        canvas.set_height(height);
        self.observation = Some(
            Renderer::new(canvas, &self.world.model)
                .await
                .map_err(js_error)?,
        );
        Ok(())
    }

    pub fn disable_observation(&mut self) {
        self.observation = None;
    }

    pub fn render(&mut self, width: u32, height: u32) -> Result<(), JsValue> {
        self.renderer.resize(width, height).map_err(js_error)?;
        let view = self.view();
        let world = &self.world;
        self.renderer
            .render(&world.model, &world.data, view, &self.groups, self.orbit.scale)
            .map_err(js_error)?;
        if let (Some(renderer), Some((task, _))) = (&mut self.observation, &world.task) {
            let camera = task.camera().map(|(_, id)| id);
            let view = View::make(
                &world.model,
                &world.data,
                camera,
                &self.orbit,
                renderer.aspect(),
            );
            renderer
                .render(
                    &world.model,
                    &world.data,
                    view,
                    &DEFAULT_GROUPS,
                    self.orbit.scale,
                )
                .map_err(js_error)?;
        }
        Ok(())
    }
}

impl Viewer {
    fn view(&self) -> View {
        View::make(
            &self.world.model,
            &self.world.data,
            self.camera,
            &self.orbit,
            self.renderer.aspect(),
        )
    }
}
