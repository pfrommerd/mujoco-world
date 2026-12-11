//! Lower MJCF coordinate frames without adding bodies to the compiled model.

use super::{
    Compiler, Element, Inertia, Matrix3, Pose, Quaternion, Shape, Translation3, UnitQuaternion,
    Vec3, values,
};

// Use the compiler's quaternion-to-matrix arithmetic for authored transforms.
// Roundoff in the reset pose can change contacts exactly on a boundary.
pub(super) fn rotate_authored(rotation: UnitQuaternion<f64>, vector: Vec3) -> Vec3 {
    let q = rotation.quaternion();
    let (w, x, y, z) = (q.w, q.i, q.j, q.k);
    let (q00, q01, q02, q03) = (w * w, w * x, w * y, w * z);
    let (q11, q12, q13) = (x * x, x * y, x * z);
    let (q22, q23, q33) = (y * y, y * z, z * z);
    let [a, b, c] = vector.into();
    // Keep the compiler's mjuu_quat2mat + mjuu_mulvecmat operation order.
    Vec3::new(
        (q00 + q11 - q22 - q33) * a + 2. * (q12 - q03) * b + 2. * (q13 + q02) * c,
        2. * (q12 + q03) * a + (q00 - q11 + q22 - q33) * b + 2. * (q23 - q01) * c,
        2. * (q13 - q02) * a + 2. * (q23 + q01) * b + (q00 - q11 - q22 + q33) * c,
    )
}

pub(super) fn normalize_authored(mut rotation: Quaternion<f64>) -> UnitQuaternion<f64> {
    let (w, x, y, z) = (rotation.w, rotation.i, rotation.j, rotation.k);
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    if (norm - 1.).abs() > 1e-14 {
        rotation /= norm;
    }
    UnitQuaternion::new_unchecked(rotation)
}

pub(super) fn compose_authored(
    parent: UnitQuaternion<f64>,
    child: UnitQuaternion<f64>,
) -> UnitQuaternion<f64> {
    let (w, x, y, z) = (parent.w, parent.i, parent.j, parent.k);
    let (a, b, c, d) = (child.w, child.i, child.j, child.k);
    normalize_authored(Quaternion::new(
        w * a - x * b - y * c - z * d,
        w * b + x * a + y * d - z * c,
        w * c - x * d + y * a + z * b,
        w * d + x * c - y * b + z * a,
    ))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Scale {
    map: Matrix3<f64>,
    uniform: bool,
    pub length: f64,
    pub mass: f64,
    force_length: f64,
    force_mass: f64,
}

impl Default for Scale {
    fn default() -> Self {
        Self {
            map: Matrix3::identity(),
            uniform: true,
            length: 1.,
            mass: 1.,
            force_length: 1.,
            force_mass: 1.,
        }
    }
}

impl Scale {
    fn read(node: &Element) -> Result<Self, String> {
        let axes = match node.attr("scale").map(values).transpose()?.as_deref() {
            None => Vec3::repeat(1.),
            Some(&[scale]) => Vec3::repeat(scale),
            Some(&[x, y, z]) => Vec3::new(x, y, z),
            _ => return Err("Frame scale requires one or three values".into()),
        };
        if axes.min() <= 0. {
            return Err("Frame scale must be positive".into());
        }
        let geometry = match node.attr("scaling") {
            None | Some("similar") => false,
            Some("geometry") => true,
            _ => return Err("Invalid MJCF frame scaling policy".into()),
        };
        let uniform = axes.x == axes.y && axes.y == axes.z;
        if !uniform && !geometry {
            return Err("An anisotropic frame requires scaling=\"geometry\"".into());
        }
        let volume = axes.x * axes.y * axes.z;
        let length = if uniform { axes.x } else { volume.cbrt() };
        let mass = match node.number("massscale", 0.)? {
            mass if mass < 0. => return Err("Frame massscale must be nonnegative".into()),
            0. => volume,
            mass => mass,
        };
        Self {
            map: Matrix3::from_diagonal(&axes),
            uniform,
            length,
            mass,
            force_length: if geometry { 1. } else { length },
            force_mass: if geometry { 1. } else { mass },
        }
        .validated()
    }

    fn validated(self) -> Result<Self, String> {
        if [self.length, self.mass, self.force_length, self.force_mass]
            .iter()
            .any(|factor| !factor.is_finite() || *factor <= 0.)
            || self.map.iter().any(|factor| !factor.is_finite())
        {
            return Err("Invalid accumulated frame scale".into());
        }
        Ok(self)
    }

    pub fn rotated(self, rotation: UnitQuaternion<f64>) -> Self {
        if self.uniform {
            return self;
        }
        let rotation = rotation.to_rotation_matrix();
        let basis = rotation.matrix();
        Self {
            map: basis.transpose() * self.map * basis,
            ..self
        }
    }

    fn compose(self, inner: Self) -> Result<Self, String> {
        Self {
            map: self.map * inner.map,
            uniform: self.uniform && inner.uniform,
            length: self.length * inner.length,
            mass: self.mass * inner.mass,
            force_length: self.force_length * inner.force_length,
            force_mass: self.force_mass * inner.force_mass,
        }
        .validated()
    }

    pub fn point(self, point: Vec3) -> Vec3 {
        if self.uniform {
            self.length * point
        } else {
            self.map * point
        }
    }

    pub fn has_stretch(self) -> bool {
        !self.uniform || self.length != 1.
    }

    pub fn map(self) -> Matrix3<f64> {
        self.map
    }

    pub fn is_uniform(self) -> bool {
        self.uniform
    }

    pub fn axis_stretch(self, axis: Vec3) -> Result<f64, String> {
        if self.uniform {
            return Ok(self.length);
        }
        let mapped = self.map * axis;
        let stretch = mapped.norm();
        if mapped.cross(&axis).norm() > Self::ALIGN_TOLERANCE * stretch {
            return Err("Joint axis is not aligned with the frame scale".into());
        }
        Ok(stretch)
    }

    pub fn force(self, length_power: i32) -> f64 {
        self.force_length.powi(length_power) * self.force_mass
    }

    pub fn is_identity(self) -> bool {
        !self.has_stretch() && self.mass == 1. && self.force_is_identity()
    }

    pub fn force_is_identity(self) -> bool {
        self.force_length == 1. && self.force_mass == 1.
    }

    pub fn mean(self, other: Self) -> Self {
        let length = (self.length * other.length).sqrt();
        Self {
            map: Matrix3::from_diagonal_element(length),
            uniform: true,
            length,
            mass: (self.mass * other.mass).sqrt(),
            force_length: (self.force_length * other.force_length).sqrt(),
            force_mass: (self.force_mass * other.force_mass).sqrt(),
        }
    }

    pub fn inertia(self, inertia: &mut Inertia) {
        inertia.center = self.point(inertia.center);
        inertia.mass *= self.mass;
        if self.uniform {
            inertia.scale_tensor(self.mass * self.length.powi(2));
        } else if inertia.tensor != Matrix3::zeros() {
            // Stretch the second moments of the mass and convert back to inertia.
            let moments =
                Matrix3::from_diagonal_element(inertia.tensor.trace() * 0.5) - inertia.tensor;
            let moments = self.mass * self.map * moments * self.map.transpose();
            inertia.tensor = Matrix3::from_diagonal_element(moments.trace()) - moments;
            inertia.local_diagonal = None;
        }
    }

    const ALIGN_TOLERANCE: f64 = 0.0349;

    pub fn size(
        self,
        size: &mut [f64; 3],
        shape: Shape,
        rotation: UnitQuaternion<f64>,
        site: bool,
    ) -> Result<(), String> {
        let count = match shape {
            Shape::Sphere => 1,
            Shape::Capsule | Shape::Cylinder => 2,
            Shape::Mesh(_) => return Ok(()),
            _ => 3,
        };
        if self.uniform || (site && shape == Shape::Sphere) {
            for value in &mut size[..count] {
                *value *= self.length;
            }
            return Ok(());
        }
        let map = self.rotated(rotation).map;
        let stretch = Vec3::from_fn(|axis, _| map.column(axis).norm());
        let aligned = [0, 1, 2].map(|axis| {
            let mut off_axis = map.column(axis).into_owned();
            off_axis[axis] = 0.;
            off_axis.norm() <= Self::ALIGN_TOLERANCE * stretch[axis]
        });
        let equal = |a: f64, b: f64| (a - b).abs() <= Self::ALIGN_TOLERANCE * a.max(b);
        let all_aligned = aligned.into_iter().all(|value| value);
        let [x, y, z] = stretch.into();
        let factors = match shape {
            Shape::Sphere if all_aligned && equal(x, y) && equal(y, z) => {
                [(x * y * z).cbrt(), 1., 1.]
            }
            Shape::Sphere => return Err("A sphere geom requires uniform scaling".into()),
            Shape::Capsule | Shape::Cylinder if site || all_aligned && equal(x, y) => {
                [(x * y).sqrt(), z, 1.]
            }
            Shape::Capsule | Shape::Cylinder => {
                return Err("A frame must scale this geom equally across its axis".into());
            }
            Shape::Plane if aligned[0] && aligned[1] => [x, y, self.length],
            Shape::Box | Shape::Ellipsoid | Shape::HeightField(_) if site || all_aligned => {
                [x, y, z]
            }
            _ => return Err("Geom axes are not aligned with the frame scale".into()),
        };
        for (value, factor) in size.iter_mut().zip(factors) {
            *value *= factor;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Frame {
    pub pose: Pose,
    pub scale: Scale,
    authored_pose: Pose,
}

impl Frame {
    pub fn place(self, mut local: Pose) -> Pose {
        local.translation.vector = self.scale.point(local.translation.vector);
        Pose::from_parts(
            Translation3::from(
                self.pose.translation.vector
                    + rotate_authored(self.pose.rotation, local.translation.vector),
            ),
            compose_authored(self.pose.rotation, local.rotation),
        )
    }

    pub fn point(self, local: Vec3) -> Vec3 {
        self.pose
            .transform_point(&self.scale.point(local).into())
            .coords
    }

    pub fn world_point(self, point: Vec3) -> Vec3 {
        self.point(
            self.authored_pose
                .inverse_transform_point(&point.into())
                .coords,
        )
    }

    pub fn world_vector(self, direction: Vec3) -> Vec3 {
        self.pose.rotation
            * self
                .scale
                .point(self.authored_pose.rotation.inverse() * direction)
    }

    pub fn authored_point(self, point: Vec3) -> Result<Vec3, String> {
        let local = self.pose.inverse_transform_point(&point.into()).coords;
        let inverse = self.scale.map.try_inverse().ok_or("Singular frame scale")?;
        Ok(self
            .authored_pose
            .transform_point(&(inverse * local).into())
            .coords)
    }
}

pub(super) struct FramedChild<'a> {
    pub node: &'a Element,
    pub class: &'a str,
    pub frame: Frame,
    pub container: usize,
}

// Bodies and frames both own a coordinate system for the elements they contain.
// Keep this tree in source order, even when static bodies are fused for simulation.
#[derive(Clone, Copy)]
pub(super) struct Container {
    parent: usize,
    scale: Scale,
}

pub(super) struct Containers {
    items: Vec<Container>,
}

impl Default for Containers {
    fn default() -> Self {
        Self {
            items: vec![Container {
                parent: 0,
                scale: Scale::default(),
            }],
        }
    }
}

impl Containers {
    pub fn add(&mut self, parent: usize, scale: Scale) -> usize {
        let id = self.items.len();
        self.items.push(Container { parent, scale });
        id
    }

    pub fn scale(&self, id: usize) -> Scale {
        self.items[id].scale
    }

    pub fn append_frames(
        &mut self,
        body: usize,
        local: Vec<Container>,
    ) -> impl Fn(usize) -> usize + use<> {
        let start = self.items.len();
        let global = move |id| if id == 0 { body } else { start + id - 1 };
        self.items
            .extend(local.into_iter().skip(1).map(|frame| Container {
                parent: global(frame.parent),
                scale: frame.scale,
            }));
        global
    }

    pub fn common_scale(&self, ids: impl IntoIterator<Item = usize>) -> Scale {
        let mut ids = ids.into_iter();
        let mut shared = ids.next().unwrap_or(0);
        for mut other in ids {
            // Parents always precede descendants in the source container tree.
            while shared != other {
                if shared > other {
                    shared = self.items[shared].parent;
                } else {
                    other = self.items[other].parent;
                }
            }
        }
        self.scale(shared)
    }
}

pub(super) struct FramedChildren<'a> {
    pub children: Vec<FramedChild<'a>>,
    pub containers: Vec<Container>,
}

impl Compiler<'_> {
    pub(super) fn framed_children<'a>(
        &self,
        node: &'a Element,
        class: &'a str,
        scale: Scale,
    ) -> Result<FramedChildren<'a>, String> {
        let mut output = FramedChildren {
            children: Vec::new(),
            containers: vec![Container { parent: 0, scale }],
        };
        self.collect_framed_children(
            node,
            class,
            &mut vec![(
                Frame {
                    scale,
                    ..Frame::default()
                },
                0,
            )],
            &mut output,
        )?;
        Ok(output)
    }

    fn collect_framed_children<'a>(
        &self,
        parent: &'a Element,
        class: &'a str,
        ancestors: &mut Vec<(Frame, usize)>,
        output: &mut FramedChildren<'a>,
    ) -> Result<(), String> {
        let depth = ancestors.len() - 1;
        let (frame, container) = ancestors[depth];
        for node in &parent.children {
            if node.tag != "frame" {
                let (frame, container) = ancestors[depth.saturating_sub(node.flex_frame_depth)];
                output.children.push(FramedChild {
                    node,
                    class,
                    frame,
                    container,
                });
                continue;
            }
            node.check(
                "name childclass pos quat euler axisangle xyaxes zaxis scale scaling massscale",
            )?;
            let child_class = node.attr("childclass").unwrap_or(class);
            if child_class != "main" && !self.defaults.contains_key(child_class) {
                return Err(format!("Unknown MJCF frame childclass {child_class:?}"));
            }
            let pose = self.pose(node)?;
            let nested = Frame {
                pose: frame.place(pose),
                scale: frame
                    .scale
                    .rotated(pose.rotation)
                    .compose(Scale::read(node)?)?,
                authored_pose: frame.authored_pose * pose,
            };
            let nested_id = output.containers.len();
            output.containers.push(Container {
                parent: container,
                scale: nested.scale,
            });
            ancestors.push((nested, nested_id));
            self.collect_framed_children(node, child_class, ancestors, output)?;
            ancestors.pop();
        }
        Ok(())
    }
}
