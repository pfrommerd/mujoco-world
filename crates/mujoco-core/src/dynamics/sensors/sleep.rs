use super::{Data, Model, Object, ObjectType, Sensor, SensorKind};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Awake,
    Asleep,
    Static,
}

impl Data {
    pub(super) fn sensor_asleep(&self, model: &Model, sensor: &Sensor) -> bool {
        let Some(sleep) = self.sleep.as_ref().filter(|sleep| sleep.has_sleepers()) else {
            return false;
        };
        if sensor.sampling.samples > 0
            || matches!(
                sensor.kind,
                SensorKind::User | SensorKind::TouchGrid | SensorKind::Rangefinder
            )
        {
            return false;
        }
        let reference = sensor.reference.unwrap_or(Object::UNATTACHED);
        if sensor.kind == SensorKind::Contact
            && (sensor.object.kind == ObjectType::Site || reference.kind == ObjectType::Site)
        {
            return false;
        }
        if sensor.kind == SensorKind::Tactile {
            return sleep.body_asleep(model, model.geoms[reference.id].body);
        }

        let body_status = |body: usize| self.sensor_body_status(model, body);
        let object_status = |object: Object, primary: bool| {
            let id = object.id;
            match object.kind {
                ObjectType::Body | ObjectType::XBody => {
                    let uses_subtree = object.kind == ObjectType::XBody
                        && sensor.kind == SensorKind::Contact
                        || primary
                            && sensor.kind == SensorKind::InsideSite
                            && (object.kind == ObjectType::XBody
                                || (id > 0
                                    && model.bodies[id].inertia.mass < 1e-15
                                    && model.subtree_masses()[id] >= 1e-15));
                    if uses_subtree {
                        self.sensor_subtree_status(model, id)
                    } else {
                        body_status(id)
                    }
                }
                ObjectType::Geom => body_status(model.geoms[id].body),
                ObjectType::Site => body_status(model.sites[id].body),
                ObjectType::Camera => body_status(model.cameras[id].body),
                ObjectType::Joint => {
                    if sleep.dof_asleep(model.joints[id].dof) {
                        Status::Asleep
                    } else {
                        Status::Awake
                    }
                }
                ObjectType::Actuator => {
                    if self.actuator_asleep(id) {
                        Status::Asleep
                    } else {
                        Status::Awake
                    }
                }
                ObjectType::Tendon => match sleep.tendon_asleep(id) {
                    Some(true) => Status::Asleep,
                    Some(false) => Status::Awake,
                    None => Status::Static,
                },
                _ => Status::Static,
            }
        };
        match (sensor.object.kind, reference.kind) {
            (ObjectType::Unknown, ObjectType::Unknown) => false,
            (ObjectType::Unknown, _) => object_status(reference, false) == Status::Asleep,
            (_, ObjectType::Unknown) => object_status(sensor.object, true) == Status::Asleep,
            (_, _) => {
                object_status(sensor.object, true) != Status::Awake
                    && object_status(reference, false) != Status::Awake
            }
        }
    }

    fn sensor_body_status(&self, model: &Model, id: usize) -> Status {
        let body = &model.bodies[id];
        if !body.ancestors.is_empty() {
            if self
                .sleep
                .as_ref()
                .is_some_and(|sleep| sleep.body_asleep(model, id))
            {
                Status::Asleep
            } else {
                Status::Awake
            }
        } else if model.bodies[body.weld].mocap_id.is_some() {
            Status::Awake
        } else {
            Status::Static
        }
    }

    fn sensor_subtree_status(&self, model: &Model, root: usize) -> Status {
        let mut status = self.sensor_body_status(model, root);
        if status != Status::Static {
            return status;
        }
        for id in root + 1..model.bodies.len() {
            let mut parent = model.bodies[id].parent;
            while parent > root {
                parent = model.bodies[parent].parent;
            }
            if parent != root {
                break;
            }
            match self.sensor_body_status(model, id) {
                Status::Awake => return Status::Awake,
                Status::Asleep => status = Status::Asleep,
                Status::Static => {}
            }
        }
        status
    }
}

#[test]
fn sleeping_site_still_refreshes_plugin_output() {
    let xml = r#"<mujoco>
      <option><flag sleep="enable"/></option>
      <extension><plugin plugin="mujoco.sensor.touch_grid"/></extension>
      <worldbody><body sleep="init"><freejoint/><geom size=".1"/><site name="pad"/></body></worldbody>
      <sensor><plugin plugin="mujoco.sensor.touch_grid" objtype="site" objname="pad">
        <config key="size" value="5 3"/><config key="fov" value="60 45"/>
        <config key="gamma" value=".5"/><config key="nchannel" value="1"/>
      </plugin></sensor>
    </mujoco>"#;
    let model = Model::from_xml(xml, &crate::Assets::new()).unwrap();
    let mut data = Data::new(&model);
    data.forward(&model).unwrap();
    assert!(data.sleep.as_ref().unwrap().body_asleep(&model, 1));
    data.sensordata.fill(5.);
    data.evaluate_sensor_stage(&model, crate::SensorStage::Acceleration, None)
        .unwrap();
    assert_eq!(data.sensordata, [0.; 15]);
}
