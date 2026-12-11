use super::Element;
use crate::user_data::{ObjectUserData, UserKind, UserRows};

#[derive(Default)]
pub(super) struct AuthoredUserData {
    widths: [Option<usize>; UserKind::ALL.len()],
    pub rows: [Vec<Vec<f64>>; UserKind::ALL.len()],
}

impl AuthoredUserData {
    pub fn new() -> Self {
        let mut data = Self::default();
        data.rows[UserKind::Body as usize].push(Vec::new());
        data
    }

    pub fn read_widths(&mut self, size: &Element) -> Result<(), String> {
        for kind in UserKind::ALL {
            let (_, field, _) = kind.fields();
            if let Some(text) = size.attr(field) {
                let width = text
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid {field}"))?;
                self.widths[kind as usize] = match width {
                    -1 => None,
                    0.. => Some(width as usize),
                    _ => return Err(format!("Invalid {field}")),
                };
            }
        }
        Ok(())
    }

    pub fn push(&mut self, kind: UserKind, node: &Element) -> Result<(), String> {
        let row = node
            .attr("user")
            .unwrap_or("")
            .split_ascii_whitespace()
            .map(|word| {
                word.parse()
                    .map_err(|_| format!("Invalid user value {word:?}"))
            })
            .collect::<Result<_, _>>()?;
        self.rows[kind as usize].push(row);
        Ok(())
    }

    pub fn compile(self) -> Result<ObjectUserData, String> {
        let mut data = ObjectUserData::default();
        for ((kind, rows), specified) in UserKind::ALL.into_iter().zip(self.rows).zip(self.widths) {
            let (_, field, _) = kind.fields();
            let longest = rows.iter().map(Vec::len).max().unwrap_or(0);
            let width = specified.unwrap_or(longest);
            if longest > width {
                return Err(format!("user has more values than {field}"));
            }
            let count = rows.len();
            let size = count
                .checked_mul(width)
                .ok_or_else(|| format!("{field} is too large"))?;
            let mut values = Vec::new();
            values
                .try_reserve_exact(size)
                .map_err(|error| format!("{field}: {error}"))?;
            for row in rows {
                let end = values.len() + width;
                values.extend(row);
                values.resize(end, 0.);
            }
            data.0[kind as usize] = UserRows {
                count,
                width,
                values,
            };
        }
        Ok(data)
    }
}

pub(super) fn body_order<T>(items: &[T], body: impl Fn(&T) -> usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..items.len()).collect();
    order.sort_by_key(|&index| body(&items[index]));
    order
}

pub(super) fn reorder<T>(items: &mut Vec<T>, order: &[usize]) {
    let mut old: Vec<_> = std::mem::take(items).into_iter().map(Some).collect();
    *items = order
        .iter()
        .map(|&index| old[index].take().unwrap())
        .collect();
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, ObjectType, user_data::UserKind};

    const MODEL: &str = r#"<mujoco model="user values">
      <compiler fusestatic="true"/>
      <size nuser_body="-1" nuser_jnt="2" nuser_geom="3" nuser_site="2"
            nuser_cam="-1" nuser_tendon="3" nuser_actuator="4" nuser_sensor="3"/>
      <default>
        <joint user="3 .5"/>
        <geom size=".06" user=".1 .2"/>
        <site size=".02" user="20 21"/>
        <tendon user="30 31"/>
        <general user="40 41 42"/>
      </default>
      <worldbody>
        <geom name="world_geom" user="-1"/>
        <body name="arm" user="11">
          <joint name="pivot"/>
          <geom name="arm_geom" pos=".12 0 0"/>
          <site name="arm_site" pos=".15 0 0"/>
          <camera name="arm_camera" user="60"/>
        </body>
        <body name="fused" user="91 92 93 94" pos=".3 .4 0">
          <geom name="fused_geom" user="-2 -.5"/>
          <site name="fused_site" user="22"/>
          <camera name="fused_camera" projection="orthographic" user="63 64"/>
        </body>
      </worldbody>
      <tendon><fixed name="spring"><joint joint="pivot" coef="1"/></fixed></tendon>
      <actuator>
        <motor name="motor" joint="pivot"/>
        <motor name="other" joint="pivot" user="43"/>
        <pid name="servo" joint="pivot" input="pos vel ff" kp="4" kv=".15" user="45 46"/>
      </actuator>
      <sensor>
        <jointpos name="angle" joint="pivot" user="50"/>
        <clock name="time"/>
      </sensor>
    </mujoco>"#;

    const URDF: &str = r#"<robot name="user widths">
      <mujoco>
        <size nuser_body="2" nuser_geom="3" nuser_jnt="-1" nuser_cam="2" nuser_actuator="5"/>
      </mujoco>
      <link name="world"/>
      <link name="arm"><collision name="shape"><geometry><box size=".1 .2 .3"/></geometry></collision></link>
      <joint name="pivot" type="continuous"><parent link="world"/><child link="arm"/></joint>
    </robot>"#;

    #[test]
    fn object_user_rows_match_native_through_mjb() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        for (entry, xml, assets) in [
            ("robot.xml", MODEL, Assets::new()),
            ("robot.urdf", URDF, Assets::new()),
            (
                "top.xml",
                r#"<mujoco>
                  <compiler conflict="merge"/>
                  <size nuser_body="1" nuser_geom="5" nuser_actuator="2"/>
                  <asset><model file="robot.urdf"/></asset>
                  <worldbody><attach model="user widths" prefix="robot/"/></worldbody>
                </mujoco>"#,
                Assets::from([("robot.urdf".to_owned(), URDF.as_bytes().to_vec())]),
            ),
        ] {
            let native = library
                .load_bundle(entry, xml.as_bytes(), &assets)
                .unwrap_or_else(|error| panic!("{entry}: {error}"));
            let rust = Model::from_bytes(entry, xml.as_bytes(), &assets)
                .unwrap_or_else(|error| panic!("{entry}: {error}"));
            let from_native = Model::from_bytes(
                "native.mjb",
                &native.to_hermetic_mjb().unwrap(),
                &Assets::new(),
            )
            .unwrap();
            let rust_image = rust.to_hermetic_mjb().unwrap();
            let from_rust = Model::from_bytes("rust.mjb", &rust_image, &Assets::new()).unwrap();
            let exported = library.load_mjb(&rust_image).unwrap().scene();
            let expected = native.scene();
            for (index, kind) in [
                ObjectType::Body,
                ObjectType::Joint,
                ObjectType::Geom,
                ObjectType::Site,
                ObjectType::Camera,
                ObjectType::Tendon,
                ObjectType::Actuator,
                ObjectType::Sensor,
            ]
            .into_iter()
            .enumerate()
            {
                let rows = &expected.user_data.0[UserKind::ALL[index] as usize];
                let exported_rows = &exported.user_data.0[index];
                assert_eq!(exported_rows.count, rows.count, "{entry} {kind:?}");
                assert_eq!(exported_rows.width, rows.width, "{entry} {kind:?}");
                assert_eq!(exported_rows.values, rows.values, "{entry} {kind:?}");
                for actual in [&rust, &from_native, &from_rust] {
                    assert_eq!(
                        actual.object_user_width(kind),
                        Some(rows.width),
                        "{entry} {kind:?}"
                    );
                    for id in 0..rows.count {
                        let row = &rows.values[id * rows.width..(id + 1) * rows.width];
                        assert_eq!(
                            actual.object_user(kind, id),
                            Some(row),
                            "{entry} {kind:?} {id}"
                        );
                    }
                    assert_eq!(actual.object_user(kind, rows.count), None);
                    assert_eq!(actual.object_user_width(ObjectType::Light), None);
                }
            }
        }
    }

    #[test]
    fn oversized_user_rows_match_native_rejection() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let library = crate::native::Library::open_installed().unwrap();
        let assets = Assets::new();
        let xml = r#"<mujoco><size nuser_geom="1"/>
            <default><geom size=".05" user="1 2"/></default>
            <worldbody><geom/></worldbody></mujoco>"#;
        for error in [
            library
                .load_bundle("model.xml", xml.as_bytes(), &assets)
                .err(),
            Model::from_xml(xml, &assets).err(),
        ] {
            assert!(error.unwrap().contains("nuser_geom"));
        }
    }
}
