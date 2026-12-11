use nalgebra::Translation3;

use super::{Body, Model, Pose};

/// Compiled selectors for the position and rotation of an attached frame.
#[derive(Clone, Copy, Debug, Default)]
#[repr(u8)]
pub(crate) enum SameFrame {
    #[default]
    None,
    Body,
    Inertia,
    BodyRotation,
    InertiaRotation,
}

impl SameFrame {
    pub(crate) fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::None,
            1 => Self::Body,
            2 => Self::Inertia,
            3 => Self::BodyRotation,
            4 => Self::InertiaRotation,
            _ => return None,
        })
    }

    fn classify(local: Pose, inertia: Pose) -> Self {
        const TOLERANCE: f64 = 1e-6;
        let same_position = |other: Pose| {
            (local.translation.vector - other.translation.vector)
                .abs()
                .max()
                < TOLERANCE
        };
        let same_rotation = |other: Pose| {
            let a = local.rotation.coords;
            let b = other.rotation.coords;
            (a - b).abs().max() < TOLERANCE || (a + b).abs().max() < TOLERANCE
        };
        if same_rotation(Pose::identity()) {
            if same_position(Pose::identity()) {
                Self::Body
            } else {
                Self::BodyRotation
            }
        } else if same_rotation(inertia) {
            if same_position(inertia) {
                Self::Inertia
            } else {
                Self::InertiaRotation
            }
        } else {
            Self::None
        }
    }

    pub(crate) fn local_pose(self, local: Pose, inertia: Pose) -> Pose {
        match self {
            Self::None => local,
            Self::Body => Pose::identity(),
            Self::Inertia => inertia,
            Self::BodyRotation => Pose::from_parts(local.translation, Pose::identity().rotation),
            Self::InertiaRotation => Pose::from_parts(local.translation, inertia.rotation),
        }
    }
}

impl Body {
    fn authored_inertial_pose(&self) -> Pose {
        Pose::from_parts(
            Translation3::from(self.inertia.center),
            self.inertia.rotation,
        )
    }

    pub(crate) fn inertial_pose(&self) -> Pose {
        self.inertia_frame
            .local_pose(self.authored_inertial_pose(), Pose::identity())
    }
}

impl Model {
    pub(super) fn compile_same_frames(&mut self) {
        for body in &mut self.bodies {
            body.inertia_frame =
                SameFrame::classify(body.authored_inertial_pose(), Pose::identity());
        }
        for geom in &mut self.geoms {
            geom.same_frame =
                SameFrame::classify(geom.pose, self.bodies[geom.body].authored_inertial_pose());
        }
        self.site_frames = self
            .sites
            .iter()
            .map(|site| {
                SameFrame::classify(site.pose, self.bodies[site.body].authored_inertial_pose())
            })
            .collect();
    }
}

#[cfg(all(test, feature = "native-bindings"))]
mod tests {
    use crate::{Assets, Model, native::Library};

    #[test]
    fn geom_and_site_resolve_compiled_body_and_inertial_frames() {
        let Ok(library) = Library::open_installed() else {
            return;
        };
        let xml = r#"<mujoco>
          <worldbody>
            <body pos=".5 .2 .8" quat=".91 .08 .29 .13">
              <freejoint/>
              <inertial pos=".1 .2 .3" quat=".92387953 .38268343 0 0"
                        mass="1" diaginertia=".1 .1 .1"/>
              <geom name="inertial_geom" type="box" size=".02 .03 .04"
                    pos=".1 .2 .3000005" quat=".92387953 .38268343 .0000005 0"/>
              <geom name="body_geom" type="box" size=".02 .03 .04"
                    pos="0 .0000005 0" quat="1 0 .0000005 0"/>
              <site name="inertial_site" pos="0 .1 .2"
                    quat="-.92387953 -.38268343 -.0000005 0"/>
              <site name="body_site" pos="0 .1 .2" quat="1 0 .0000005 0"/>
            </body>
          </worldbody>
          <sensor>
            <framepos objtype="geom" objname="inertial_geom"/>
            <framequat objtype="geom" objname="inertial_geom"/>
            <framepos objtype="geom" objname="body_geom"/>
            <framequat objtype="geom" objname="body_geom"/>
            <framepos objtype="site" objname="inertial_site"/>
            <framequat objtype="site" objname="inertial_site"/>
            <framepos objtype="site" objname="body_site"/>
            <framequat objtype="site" objname="body_site"/>
          </sensor>
        </mujoco>"#;
        let assets = Assets::new();
        let native = library
            .load_bundle("frames.xml", xml.as_bytes(), &assets)
            .unwrap();
        let mut expected = native.make_data().unwrap();
        expected.forward();
        let source = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("frames.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported = library
            .load_mjb(&source.to_hermetic_mjb().unwrap())
            .unwrap();
        let mut exported = exported.make_data().unwrap();
        exported.forward();
        let compare = |actual: &[f64]| {
            assert_eq!(actual.len(), expected.sensordata().len());
            for (index, (&actual, &reference)) in
                actual.iter().zip(expected.sensordata()).enumerate()
            {
                assert!(
                    (actual - reference).abs() < 1e-12,
                    "channel {index}: {actual} vs {reference}"
                );
            }
        };
        compare(exported.sensordata());
        for model in [&source, &imported] {
            let mut data = model.make_data().unwrap();
            data.forward().unwrap();
            compare(data.sensordata());
        }
    }
}
