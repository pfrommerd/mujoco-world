//! Geometry-based position sensors, independent of contact solver filtering.

use super::{Data, Model, Sensor, Vec3};
use crate::{
    Shape,
    collision::geometry_query::{QueryShape, enclosure, geom_witness},
    sensor::{Object, ObjectType, SensorKind},
};

fn geoms(model: &Model, object: Object) -> impl Iterator<Item = usize> + '_ {
    // Preserve compiled geom order so ties keep the first pair.
    let range = if object.kind == ObjectType::Geom {
        object.id..object.id + 1
    } else {
        0..model.geoms.len()
    };
    range.filter(move |&id| {
        object.kind == ObjectType::Geom || object.matches_body(model, model.geoms[id].body)
    })
}

impl Data {
    pub(super) fn sample_geometry_pair(&self, model: &Model, sensor: &Sensor, output: &mut [f64]) {
        let mut distance = sensor.cutoff;
        let mut points = [Vec3::zeros(); 2];
        let reference = sensor.reference.unwrap();
        for first in geoms(model, sensor.object) {
            for second in geoms(model, reference) {
                if let Some(witness) =
                    geom_witness(model, &self.geom_poses, first, second, sensor.cutoff)
                    && witness.distance < distance
                {
                    distance = witness.distance;
                    points = witness.points;
                }
            }
        }
        match sensor.kind {
            SensorKind::GeometryDistance => output[0] = distance,
            SensorKind::GeometryNormal => {
                let difference = points[1] - points[0];
                let normal = if difference == Vec3::zeros() {
                    difference
                } else {
                    difference.try_normalize(1e-15).unwrap_or_else(Vec3::x)
                };
                output.copy_from_slice(normal.as_slice());
            }
            SensorKind::GeometrySegment => {
                output[..3].copy_from_slice(points[0].as_slice());
                output[3..].copy_from_slice(points[1].as_slice());
            }
            _ => unreachable!(),
        }
    }

    pub(super) fn sample_inside_site(&self, model: &Model, sensor: &Sensor) -> f64 {
        let object = sensor.object;
        let site = sensor.reference.unwrap().id;
        if sensor.int_parameters[0] == 0 {
            let position = if object.kind == ObjectType::Body
                && object.id > 0
                && model.bodies[object.id].inertia.mass < 1e-15
                && self.view_masses[object.id] >= 1e-15
            {
                self.view_centers[object.id]
            } else {
                self.object_pose(model, object).1.translation.vector
            };
            return f64::from(self.inside_site(model, site, position));
        }

        let site_shape = |id: usize| {
            let site = &model.sites[id];
            // Enclosure uses the canonical mesh frame, just as the mesh point test does.
            let mut pose = self.site_poses[id];
            if let Shape::Mesh(mesh) = site.shape {
                pose *= model.mesh_frames[mesh].pose;
            }
            QueryShape::new(model, site.shape, site.size, pose)
        };
        let target = site_shape(site);
        let clearance = |shape: &QueryShape<'_>| {
            enclosure(shape, &target, model.ccd_iterations, model.ccd_tolerance)
        };
        if object.kind == ObjectType::Site {
            return clearance(&site_shape(object.id));
        }
        geoms(model, object)
            .map(|id| {
                let geom = &model.geoms[id];
                clearance(&QueryShape::new(
                    model,
                    geom.shape,
                    geom.size,
                    self.geom_poses[id],
                ))
            })
            .fold(-1e10, f64::max)
    }
}

#[cfg(all(test, feature = "native-bindings", not(target_arch = "wasm32")))]
mod tests {
    use crate::{Assets, Model, native::Library};

    fn compare_geometry(xml: &str, states: &[&[f64]], tolerance: f64) -> Vec<Vec<f64>> {
        let assets = Assets::new();
        let library = Library::open_installed().unwrap();
        let native = library
            .load_bundle("geometry.xml", xml.as_bytes(), &assets)
            .unwrap();
        let rust = Model::from_xml(xml, &assets).unwrap();
        let imported =
            Model::from_bytes("geometry.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
        let exported = library.load_mjb(&rust.to_hermetic_mjb().unwrap()).unwrap();
        let mut source = rust.make_data().unwrap();
        let mut reloaded = imported.make_data().unwrap();
        let mut compiled = exported.make_data().unwrap();
        let mut baseline = native.make_data().unwrap();
        let mut recorded = vec![];
        for (state, position) in states.iter().enumerate() {
            for values in [
                source.qpos_mut(),
                reloaded.qpos_mut(),
                compiled.qpos_mut(),
                baseline.qpos_mut(),
            ] {
                values.copy_from_slice(position);
            }
            baseline.forward();
            compiled.forward();
            source.forward().unwrap();
            reloaded.forward().unwrap();
            let expected = baseline.sensordata();
            recorded.push(expected.to_vec());
            for (backend, actual) in [
                ("Rust XML", source.sensordata()),
                ("Rust MJB", reloaded.sensordata()),
                ("native MJB", compiled.sensordata()),
            ] {
                assert_eq!(actual.len(), expected.len());
                for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    let sensor = rust
                        .sensors()
                        .iter()
                        .find(|sensor| i >= sensor.address && i < sensor.address + sensor.dimension)
                        .unwrap();
                    assert!(
                        (actual - expected).abs() <= tolerance * (1. + expected.abs()),
                        "{backend}, state {state}, {}[{}]: {actual} vs {expected}",
                        sensor.name,
                        i - sensor.address,
                    );
                }
            }
        }
        recorded
    }

    #[test]
    fn geometry_distance_normal_and_segment_match_native_cutoffs_and_object_order() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <compiler fusestatic="true"/>
            <option><flag contact="disable"/></option>
            <worldbody>
                <body name="target">
                    <geom name="a" type="sphere" size=".31" contype="0" conaffinity="0"/>
                    <geom name="far" type="sphere" size=".08" pos="0 2 0" contype="0" conaffinity="0"/>
                    <body pos="0 0 2"><geom size=".1" contype="0" conaffinity="0"/></body>
                </body>
                <body name="probe">
                    <joint type="slide" axis="1 0 0"/>
                    <geom name="b" size=".12" mass=".3" contype="0" conaffinity="0"/>
                </body>
            </worldbody>
            <sensor>
                <distance name="distance" body1="target" geom2="b" cutoff=".25"/>
                <normal name="normal" geom1="a" body2="probe" cutoff=".25"/>
                <fromto name="endpoints" geom1="a" geom2="b" cutoff=".25"/>
                <fromto name="reverse" geom1="b" geom2="a" cutoff=".25"/>
                <distance name="overlap_only" geom1="a" geom2="b"/>
            </sensor>
        </mujoco>"#;
        let data = compare_geometry(xml, &[&[0.55], &[0.32], &[0.15], &[2.]], 1e-12);
        assert!((data[0][0] - 0.12).abs() < 1e-12);
        assert_eq!(data[0][1..4], [1., 0., 0.]);
        assert_eq!(data[1][1..4], [-1., 0., 0.]);
        assert_eq!(data[2][0], -0.25);
        assert_eq!(data[3][0], 0.25);
        assert!(data[3][1..].iter().all(|value| *value == 0.));
    }

    #[test]
    fn geometry_distance_and_witnesses_match_native_primitives_and_convex_meshes() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let template = r#"<mujoco>
            <asset>
                <mesh name="tetra" vertex="-.2 -.3 -.1  .18 -.3 -.1  0 .43 -.1  .03 -.05 .37"/>
            </asset>
            <worldbody>
                <geom name="a" LEFT contype="0" conaffinity="0"/>
                <geom name="b" RIGHT contype="0" conaffinity="0"/>
            </worldbody>
            <sensor>
                <distance name="d" geom1="a" geom2="b" cutoff="1.3"/>
                <normal name="n" geom1="a" geom2="b" cutoff="1.3"/>
                <fromto name="p" geom1="a" geom2="b" cutoff="1.3"/>
            </sensor>
        </mujoco>"#;
        for (left, right) in [
            (
                r#"type="plane" size="0 0 .1""#,
                r#"type="box" size=".2 .2 .1" pos="0 0 .3""#,
            ),
            (
                r#"type="plane" size="0 0 .1""#,
                r#"type="cylinder" size=".2 .1" pos=".15 0 .3""#,
            ),
            (
                r#"type="plane" size="0 0 .1""#,
                r#"type="capsule" size=".1 .2" pos="0 0 .21" euler="0 90 0""#,
            ),
            (
                r#"size=".16" pos=".12 0 .56""#,
                r#"type="cylinder" size=".22 .2""#,
            ),
            (
                r#"size=".16" pos=".25 .08 .29""#,
                r#"type="cylinder" size=".22 .2""#,
            ),
            (
                r#"size=".16" pos=".24 .04 .02""#,
                r#"type="capsule" size=".18 .15""#,
            ),
            (
                r#"type="capsule" size=".15 .21" pos="0 .1 .2" euler="0 60 0""#,
                r#"type="capsule" size=".12 .1" pos=".5 .1 0""#,
            ),
            (
                r#"size=".1" pos=".64 0 0""#,
                r#"type="ellipsoid" size=".3 .2 .4""#,
            ),
            (
                r#"size=".1" pos=".35 0 0""#,
                r#"type="ellipsoid" size=".3 .2 .4""#,
            ),
            (
                r#"type="box" size=".2 .16 .25""#,
                r#"type="box" size=".18 .23 .12" pos=".73 .66 .59" euler="3 8 19""#,
            ),
            (
                r#"type="capsule" size=".14 .25" pos=".29 .15 .04" euler="10 17 23""#,
                r#"type="box" size=".18 .22 .15""#,
            ),
            (
                r#"size=".1" pos=".63 -.36 -.14""#,
                r#"type="mesh" mesh="tetra""#,
            ),
        ] {
            let xml = template.replace("LEFT", left).replace("RIGHT", right);
            let values = compare_geometry(&xml, &[&[]], 6e-6);
            assert!(values[0][0] < 1.3);
        }
    }

    #[test]
    fn geometry_insidesite_matches_native_points_subtrees_and_enclosure() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <option ccd_iterations="57" ccd_tolerance=".00000002"/>
            <asset><mesh name="hull" vertex="-.2 -.2 -.2  .8 -.2 -.2  -.2 .8 -.2  -.2 -.2 .8"/></asset>
            <worldbody>
                <site name="ball" size=".45"/>
                <site name="convex" type="mesh" mesh="hull" euler="3 4 5"/>
                <site name="box" type="box" size=".4 .38 .45" euler="10 12 3"/>
                <site name="tube" type="cylinder" size=".41 .44" euler="0 -12 3"/>
                <site name="pill" type="capsule" size=".26 .3" pos="0 0 -.04"/>
                <site name="oval" type="ellipsoid" size=".47 .5 .5" euler="8 -10 18"/>
                <site name="test_sphere" size=".14" pos=".13 .1 .07"/>
                <site name="clipped" size=".1" pos="0 0 0"/>
                <camera name="camera" pos=".6 0 0"/>
                <body name="massless" pos="-.25 0 0">
                    <body name="moving">
                        <joint type="slide" axis="1 0 0"/>
                        <inertial mass="1" pos=".11 .05 0" diaginertia=".1 .12 .13"/>
                        <geom name="part" type="ellipsoid" size=".05 .08 .07" pos=".11 .05 0"/>
                        <body name="child" pos=".18 .14 0">
                            <geom name="child_part" size=".075"/>
                        </body>
                    </body>
                </body>
            </worldbody>
            <sensor>
                <insidesite name="site_point" objtype="site" objname="test_sphere" site="convex"/>
                <insidesite name="camera_point" objtype="camera" objname="camera" site="box"/>
                <insidesite name="massless_body_point" objtype="body" objname="massless" site="ball"/>
                <insidesite name="body_origin" objtype="xbody" objname="massless" site="ball"/>
                <insidesite name="contained" objtype="site" objname="test_sphere" site="ball" enclosed="true"/>
                <insidesite name="tube" objtype="site" objname="test_sphere" site="tube" enclosed="true"/>
                <insidesite name="pill" objtype="geom" objname="part" site="pill" enclosed="true"/>
                <insidesite name="mesh" objtype="site" objname="test_sphere" site="convex" enclosed="true"/>
                <insidesite name="body" objtype="body" objname="moving" site="oval" enclosed="true"/>
                <insidesite name="subtree" objtype="xbody" objname="massless" site="box" enclosed="true"/>
                <insidesite name="clipped_signed" objtype="site" objname="clipped" site="ball" enclosed="true" cutoff=".11"/>
                <insidesite name="clipped_point" objtype="site" objname="clipped" site="ball" cutoff=".25"/>
            </sensor>
        </mujoco>"#;
        let data = compare_geometry(xml, &[&[0.], &[0.57], &[0.85]], 6e-6);
        assert_eq!(data[0][0..4], [1., 0., 1., 1.]);
        assert_eq!(data[2][2..4], [0., 1.]);
        assert!(data[0][4] < 0.);
        assert!(data[2][9] > 0.);
        assert_eq!(data[0][10..12], [-0.11, 0.25]);
    }

    #[test]
    fn geometry_distance_from_body_heightfield_matches_native() {
        if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
            return;
        }
        let xml = r#"<mujoco>
            <asset><hfield name="terrain" nrow="3" ncol="3" size="1 1 .25 .15"
                elevation="0 0 0 0 0 0 0 0 0"/></asset>
            <worldbody>
                <body name="ground"><geom type="hfield" hfield="terrain"/></body>
                <geom name="probe" type="sphere" size=".15" pos=".27 .59 .1" contype="0" conaffinity="0"/>
            </worldbody>
            <sensor>
                <distance name="d" body1="ground" geom2="probe" cutoff=".11"/>
                <normal name="n" geom1="probe" body2="ground" cutoff=".11"/>
                <fromto name="p" body1="ground" geom2="probe" cutoff=".11"/>
            </sensor>
        </mujoco>"#;
        let values = compare_geometry(xml, &[&[]], 8e-6);
        assert!((values[0][0] + 0.05).abs() < 1e-5);
    }
}
