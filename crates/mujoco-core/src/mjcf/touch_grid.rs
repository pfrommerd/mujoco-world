//! Site-centered spherical contact bins for mujoco.sensor.touch_grid.
use super::PluginDefinition;

pub(crate) const KEYS: &[&str] = &["nchannel", "size", "fov", "gamma"];
pub(crate) const KIND: &str = "mujoco.sensor.touch_grid";

#[derive(Clone, Debug)]
pub(crate) struct TouchGrid {
    pub instance: String,
    pub channels: usize,
    pub size: [usize; 2],
    edges: [Vec<f64>; 2],
}

impl TouchGrid {
    pub fn parse(name: &str, plugin: &PluginDefinition) -> Result<Self, String> {
        if plugin.kind != KIND
            || plugin
                .config
                .keys()
                .any(|key| !KEYS.contains(&key.as_str()))
        {
            return Err("Invalid touch_grid plugin configuration".into());
        }
        let scalar = |key: &str| {
            plugin
                .config
                .get(key)
                .map(|value| value.trim_ascii())
                .filter(|value| !value.is_empty())
                .map_or(Ok(0.), |value| {
                    value
                        .parse::<f64>()
                        .map_err(|_| format!("Invalid touch_grid {key}"))
                })
        };
        let pair = |key: &str| -> Result<[f64; 2], String> {
            plugin
                .config
                .get(key)
                .and_then(|value| {
                    value
                        .split_ascii_whitespace()
                        .map(str::parse)
                        .collect::<Result<Vec<f64>, _>>()
                        .ok()?
                        .try_into()
                        .ok()
                })
                .ok_or_else(|| format!("Invalid touch_grid {key}"))
        };
        let count = scalar("nchannel")?;
        let gamma = scalar("gamma")?;
        let fov = pair("fov")?;
        let resolution = pair("size")?;
        if !(count == 0. || (1. ..=6.).contains(&count))
            || !(0. ..=1.).contains(&gamma)
            || !(fov[0] > 0. && fov[0] <= 180. && fov[1] > 0. && fov[1] <= 90.)
            || !resolution.iter().all(|&v| v >= 1. && v <= i32::MAX as f64)
        {
            return Err("Invalid touch_grid channels, gamma, fov or size".into());
        }
        let channels = (count as usize).max(1);
        let size = resolution.map(|v| v as usize);
        if size[0] > i32::MAX as usize / channels / size[1] {
            return Err("Touch grid exceeds MuJoCo sensor dimension limit".into());
        }
        let edges = std::array::from_fn(|axis| {
            let mut x: f64 = -1.;
            let delta = 2. / size[axis] as f64;
            let scale = fov[axis] * std::f64::consts::PI / 180.;
            (0..=size[axis])
                .map(|_| {
                    let value = (gamma * x.powi(5) + (1. - gamma) * x) * scale;
                    x += delta;
                    value
                })
                .collect()
        });
        Ok(Self {
            instance: name.to_owned(),
            channels,
            size,
            edges,
        })
    }

    pub fn dimension(&self) -> usize {
        self.channels * self.size[0] * self.size[1]
    }

    pub fn pixel(&self, [x, y, z]: [f64; 3]) -> Option<usize> {
        let bin = |edges: &[f64], angle: f64| {
            let i = edges.partition_point(|&edge| edge < angle);
            if i == 0 || i == edges.len() {
                None
            } else {
                Some(i - 1)
            }
        };
        let col = bin(&self.edges[0], x.atan2(-z))?;
        let row = bin(&self.edges[1], y.atan2((x * x + z * z).sqrt()))?;
        Some(row * self.size[0] + col)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Assets, Model, State};

    const GRID: &str = r#"<mujoco>
  <extension><plugin plugin="mujoco.sensor.touch_grid"/></extension>
  <worldbody>
    <geom type="plane" size="1 1 .1" condim="6"/>
    <body pos="0 0 .095">
      <freejoint/><geom size=".1" mass="1" condim="6"/>
      <body><site name="pad" pos="-.035 .01 0" euler="0 0 30"/></body>
    </body>
  </worldbody>
  <sensor>
    <plugin name="grid" plugin="mujoco.sensor.touch_grid" objtype="site" objname="pad">
      <config key="size" value="5 3"/><config key="fov" value="60 45"/>
      <config key="gamma" value=".5"/><config key="nchannel" value="6"/>
    </plugin>
  </sensor>
</mujoco>
"#;

    #[test]
    #[cfg(feature = "native-bindings")]
    fn shared_touch_grid_instance_writes_only_its_first_sensor() {
        use crate::backends::native::Model as Native;
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let assets = Assets::new();
        let xml = GRID.replace(
            r#"<plugin plugin="mujoco.sensor.touch_grid"/>"#,
            r#"<plugin plugin="mujoco.sensor.touch_grid"><instance name="shared">
                <config key="size" value="5 3"/><config key="fov" value="60 45"/>
                <config key="gamma" value=" "/><config key="nchannel" value=" "/>
            </instance></plugin>"#,
        );
        let start = xml.find("<sensor>").unwrap();
        let xml = format!(
            r#"{}<sensor>
            <plugin name="first" instance="shared" objtype="site" objname="pad"/>
            <plugin name="second" instance="shared" objtype="site" objname="pad"/>
        </sensor></mujoco>"#,
            &xml[..start]
        );
        let native = Native::from_xml(&xml, &assets).unwrap();
        let source = Model::from_xml(&xml, &assets).unwrap();
        let imported =
            Model::from_bytes("grid.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let mut reference = native.make_data().unwrap();
        reference.forward().unwrap();
        let expected = reference.sensordata();
        assert_eq!(expected.len(), 30);
        assert!(expected[..15].iter().any(|&value| value > 0.));
        assert_eq!(expected[15..], [0.; 15]);
        for model in [&source, &imported] {
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            assert_eq!(data.sensordata().len(), expected.len());
            for (actual, expected) in data.sensordata().iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
            }
        }
    }

    #[test]
    fn six_channel_grid_on_welded_site_matches_mujoco_401() {
        let xml = GRID;
        let assets = Assets::new();
        let source = Model::from_xml(xml, &assets).unwrap();
        let bytes = source.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("grid.mjb", &bytes, &assets).unwrap();
        for model in [&source, &imported] {
            let mut data = model.make_data().unwrap();
            data.set_state(State::Velocity, &[0.02, -0.01, 0., 0.1, -0.2, 0.5])
                .unwrap();
            data.forward().unwrap();
            // Official touch_grid output is channel-major in ZXY order.
            let expected = [
                22.494329896907278,
                -1.0304043565912218,
                0.6036397345031895,
                -0.011799410029498572,
                -1.2637986487760582e-6,
                -1.5397562374173893e-7,
            ];
            assert_eq!(data.sensordata().len(), 90);
            for (i, &actual) in data.sensordata().iter().enumerate() {
                let value = if i % 15 == 3 { expected[i / 15] } else { 0. };
                assert!(
                    (actual - value).abs() < 1e-10,
                    "slot {i}: {actual} vs {value}"
                );
            }
        }
    }

    #[test]
    fn plugin_reference_frames_survive_binary_transfer() {
        use crate::{ObjectType, mjcf::Model as Compiled, sensor::Object};
        let assets = Assets::new();
        let with = |attrs: &str| GRID.replace("name=\"grid\"", attrs);
        for attrs in [
            r#"reftype="site""#,
            r#"refname="pad""#,
            r#"noise=".1""#,
            r#"nsample="3""#,
            r#"interval=".01""#,
            r#"delay=".01""#,
            r#"interp="linear""#,
        ] {
            assert!(Model::from_xml(&with(attrs), &assets).is_err(), "{attrs}");
        }
        for (kind, name, ty) in [
            ("site", "pad", ObjectType::Site),
            ("body", "world", ObjectType::Body),
        ] {
            let xml = with(&format!(r#"reftype="{kind}" refname="{name}""#));
            let source = Model::from_xml(&xml, &assets).unwrap();
            let bytes = source.to_hermetic_mjb().unwrap();
            let check = |bytes: &[u8]| {
                let model = Compiled::from_bytes("grid.mjb", bytes, &assets).unwrap();
                assert_eq!(model.sensors[0].reference, Some(Object { kind: ty, id: 0 }));
            };
            check(&bytes);
            #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
            if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
                let library = crate::native::Library::open_installed().unwrap();
                let native = library
                    .load_bundle("grid.xml", xml.as_bytes(), &assets)
                    .unwrap();
                check(&native.to_hermetic_mjb().unwrap());
                check(&library.load_mjb(&bytes).unwrap().to_hermetic_mjb().unwrap());
            }
        }
    }
}
