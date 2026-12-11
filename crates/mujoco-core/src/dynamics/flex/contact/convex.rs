use parry3d_f64::{
    query::{
        ClosestPoints,
        details::{closest_points_support_map_support_map, contact_support_map_support_map},
    },
    shape::SupportMap,
};

use super::{Contact, Pose, Vec3};

pub(super) fn rounded_element_contact(
    [first, second]: [&[Vec3]; 2],
    radii: [f64; 2],
    margin: f64,
) -> Option<Contact> {
    let poses = [first, second].map(element_pose);
    let a = LocalElement {
        vertices: first,
        origin: poses[0].translation.vector,
    };
    let b = LocalElement {
        vertices: second,
        origin: poses[1].translation.vector,
    };
    rounded_support_contact([&a, &b], poses, radii, margin)
}

pub(super) fn geom_element_contact(
    geom: &dyn SupportMap,
    pose: Pose,
    vertices: &[Vec3],
    radius: f64,
    margin: f64,
) -> Option<Contact> {
    let element_pose = element_pose(vertices);
    let element = LocalElement {
        vertices,
        origin: element_pose.translation.vector,
    };
    rounded_support_contact([geom, &element], [pose, element_pose], [0., radius], margin)
}

fn rounded_support_contact(
    [a, b]: [&dyn SupportMap; 2],
    poses: [Pose; 2],
    radii: [f64; 2],
    margin: f64,
) -> Option<Contact> {
    let bounds = radii[0] + radii[1] + margin;
    let relative = poses[0].inv_mul(&poses[1]);

    // For separated cores the distance between the rounded elements follows
    // from the core witnesses without running EPA on curved support surfaces.
    match closest_points_support_map_support_map(&relative, a, b, bounds.max(0.)) {
        ClosestPoints::Disjoint => return None,
        ClosestPoints::WithinMargin(first, second) => {
            let first = poses[0].transform_point(&first).coords;
            let second = poses[1].transform_point(&second).coords;
            let delta = second - first;
            let length = delta.norm();
            if length > 1e-10 {
                let distance = length - radii[0] - radii[1];
                let normal = delta / length;
                return (distance < margin).then_some(Contact {
                    point: 0.5 * (first + second + (radii[0] - radii[1]) * normal),
                    normal,
                    distance,
                });
            }
        }
        ClosestPoints::Intersecting => {}
    }

    let [a, b] = [(a, radii[0]), (b, radii[1])].map(|(core, radius)| RoundedSupport {
        core,
        radius: radius + 0.5 * margin,
    });
    let mut hit = contact_support_map_support_map(&relative, &a, &b, 0.)?;
    if hit.dist >= 0. {
        return None;
    }
    hit.transform_by_mut(&poses[0], &poses[1]);
    Some(Contact {
        point: 0.5 * (hit.point1.coords + hit.point2.coords),
        normal: *hit.normal1,
        distance: hit.dist + margin,
    })
}

fn element_pose(vertices: &[Vec3]) -> Pose {
    let center = super::element_center(vertices);
    Pose::translation(center.x, center.y, center.z)
}

struct LocalElement<'a> {
    vertices: &'a [Vec3],
    origin: Vec3,
}

impl SupportMap for LocalElement<'_> {
    fn local_support_point(&self, direction: &Vec3) -> nalgebra::Point3<f64> {
        let mut best = self.vertices[0] - self.origin;
        let mut projection = best.dot(direction);
        for vertex in &self.vertices[1..] {
            let vertex = vertex - self.origin;
            let candidate = vertex.dot(direction);
            if candidate > projection {
                projection = candidate;
                best = vertex;
            }
        }
        best.into()
    }
}

struct RoundedSupport<'a> {
    core: &'a dyn SupportMap,
    radius: f64,
}

impl SupportMap for RoundedSupport<'_> {
    fn local_support_point(&self, direction: &Vec3) -> nalgebra::Point3<f64> {
        self.core.local_support_point(direction)
            + self.radius * direction.try_normalize(1e-15).unwrap_or_else(Vec3::x)
    }
}

// MuJoCo refines smooth geom normals at the contact midpoint for triangle elements.
pub(super) fn refine_surface_normal(
    contact: &mut Contact,
    pose: &Pose,
    shape: crate::Shape,
    size: Vec3,
) {
    use crate::Shape;

    let point = pose.inverse_transform_point(&contact.point.into()).coords;
    let local = match shape {
        Shape::Cylinder if point.z.abs() <= 0.95 * size.y => {
            let radial = Vec3::new(point.x, point.y, 0.);
            let to_cap = size.y - point.z.abs();
            let to_side = size.x - radial.norm();
            if to_cap < 0.25 * to_side.abs() {
                return;
            }
            radial
        }
        Shape::Ellipsoid => ellipsoid_normal(
            point,
            pose.rotation.inverse_transform_vector(&contact.normal),
            size,
        ),
        _ => return,
    };
    contact.normal = pose.rotation * local.try_normalize(1e-15).unwrap_or_else(Vec3::x);
}

fn ellipsoid_normal(point: Vec3, mut normal: Vec3, size: Vec3) -> Vec3 {
    let squares = size.component_mul(&size);
    let inverse = squares.map(f64::recip);
    let surface_value = point.dot(&point.component_mul(&inverse)) - 1.;
    if surface_value <= 0. {
        // Starting from the GJK/EPA normal, intersect a ray with the quadric
        // and iterate its gradient to find a consistent outward direction.
        for _ in 0..30 {
            let scaled_normal = normal.component_mul(&inverse);
            let quadratic = normal.dot(&scaled_normal);
            let linear = point.dot(&scaled_normal);
            let discriminant = linear * linear - quadratic * surface_value;
            if discriminant < 1e-15 || quadratic < 1e-15 {
                break;
            }
            let length = (discriminant.sqrt() - linear) / quadratic;
            if length < 0. {
                break;
            }
            let next = (point + length * normal)
                .component_mul(&inverse)
                .normalize();
            let converged = (normal - next).norm_squared() < 1e-12;
            normal = next;
            if converged {
                break;
            }
        }
        normal
    } else {
        // Solve the scalar multiplier for the nearest point on the ellipsoid.
        let weighted = point.component_mul(&size);
        let mut multiplier = 0.;
        for _ in 0..30 {
            let reciprocal = squares.map(|squared| (squared + multiplier).recip());
            let value = weighted.component_mul(&reciprocal);
            let error = value.norm_squared() - 1.;
            let derivative = -2. * value.dot(&value.component_mul(&reciprocal));
            if error < 1e-6 || derivative > -1e-15 {
                break;
            }
            let change = -error / derivative;
            if change < 1e-6 {
                break;
            }
            multiplier += change;
        }
        point.component_div(&squares.add_scalar(multiplier))
    }
}
