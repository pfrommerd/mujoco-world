use mujoco_core::{Assets, Drag};
use nalgebra::Vector3;
use web_sys::HtmlCanvasElement;

use crate::{
    World,
    renderer::{self, DEFAULT_GROUPS, Groups, Orbit, Renderer, View},
    task::Output,
};

type V3 = Vector3<f64>;

pub struct Viewer {
    pub(crate) world: World,
    renderer: Renderer,
    observation: Option<Renderer>,
    orbit: Orbit,
    camera: Option<usize>,
    /// Geometry groups drawn in the main view (image observations use the defaults).
    groups: Groups,
    controls: Vec<(String, usize)>,
    pub(crate) output: Option<Output>,
    drag_plane: Option<(V3, V3)>,
}

impl Viewer {
    pub async fn load(
        canvas: HtmlCanvasElement,
        entry: String,
        model: Vec<u8>,
        seed: u64,
    ) -> Result<Viewer, String> {
        let world = World::load_bytes(&entry, &model, &Assets::new(), "", seed)?;
        let renderer = Renderer::new(canvas, &world.model).await?;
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
            .transpose()?;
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
    pub fn control_names(&self) -> Vec<String> {
        self.controls.iter().map(|(name, _)| name.clone()).collect()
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
    pub fn control(&self, index: usize) -> Result<f64, String> {
        let &(_, id) = self
            .controls
            .get(index)
            .ok_or_else(|| String::from("Unknown control"))?;
        Ok(self.world.data.ctrl()[id])
    }

    pub fn set_control(&mut self, index: usize, value: f64) -> Result<(), String> {
        let &(_, id) = self
            .controls
            .get(index)
            .ok_or_else(|| String::from("Unknown control"))?;
        if !value.is_finite() {
            return Err(String::from("Control value must be finite"));
        }
        self.world.data.ctrl_mut()[id] = value;
        Ok(())
    }

    pub fn keyboard_key(&mut self, index: usize, down: bool) {
        self.world.keyboard.key(index, down);
    }

    pub fn clear_keyboard(&mut self) {
        self.world.keyboard.clear();
    }

    pub fn ended(&self) -> bool {
        self.output
            .as_ref()
            .is_some_and(|out| out.terminated || out.truncated)
    }

    /// Advance normal model timesteps. Task evaluation observes the result of each step.
    pub fn advance(&mut self, ticks: u32) -> Result<u32, String> {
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
            world.data.step()?;
            if let Some((task, run)) = &mut world.task {
                // Contacts come from the collision pass at the start of a step; refresh
                // them for the new positions when the task reads them.
                if task.uses_contacts() {
                    world.data.forward()?;
                }
                self.output = Some(task.record_tick(&world.data, run)?);
            }
            completed += 1;
        }
        Ok(completed)
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.end_drag();
        self.world.reset()?;
        self.output = self
            .world
            .task
            .as_ref()
            .map(|(task, run)| task.evaluate(&self.world.data, run))
            .transpose()?;
        Ok(())
    }

    /// Whether each of the six geometry groups is drawn in the main view.
    pub fn groups(&self) -> Groups {
        self.groups
    }

    pub fn set_group(&mut self, group: usize, visible: bool) -> Result<(), String> {
        let slot = self
            .groups
            .get_mut(group)
            .ok_or_else(|| format!("geometry group {group} is not in 0-5"))?;
        *slot = visible;
        Ok(())
    }

    pub fn select_camera(&mut self, camera: i32) -> Result<(), String> {
        self.end_drag();
        self.camera = if camera == -1 {
            None
        } else if camera >= 0 && (camera as usize) < self.world.model.cameras().len() {
            Some(camera as usize)
        } else {
            return Err(String::from("Invalid camera"));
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

    pub fn move_drag(&mut self, x: f64, y: f64) -> Result<bool, String> {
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
                self.world.data.forward()?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn end_drag(&mut self) {
        self.drag_plane = None;
        self.world.data.drag = None;
    }

    pub async fn enable_observation(&mut self, canvas: HtmlCanvasElement) -> Result<(), String> {
        let task = self
            .world
            .task
            .as_ref()
            .ok_or_else(|| String::from("This world has no task"))?;
        let [width, height] = task.0.image();
        canvas.set_width(width);
        canvas.set_height(height);
        self.observation = Some(Renderer::new(canvas, &self.world.model).await?);
        Ok(())
    }

    pub fn disable_observation(&mut self) {
        self.observation = None;
    }

    pub fn render(&mut self, width: u32, height: u32) -> Result<(), String> {
        self.renderer.resize(width, height)?;
        let view = self.view();
        let world = &self.world;
        self.renderer.render(
            &world.model,
            &world.data,
            view,
            &self.groups,
            self.orbit.scale,
        )?;
        if let (Some(renderer), Some((task, _))) = (&mut self.observation, &world.task) {
            let camera = task.camera().map(|(_, id)| id);
            let view = View::make(
                &world.model,
                &world.data,
                camera,
                &self.orbit,
                renderer.aspect(),
            );
            renderer.render(
                &world.model,
                &world.data,
                view,
                &DEFAULT_GROUPS,
                self.orbit.scale,
            )?;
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
