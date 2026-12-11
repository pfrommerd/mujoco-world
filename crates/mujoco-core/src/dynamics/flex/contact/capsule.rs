use super::{Contact, Vec3, sphere_simplex};
use crate::collision::capsule::round_contact;
pub(super) use crate::collision::capsule::{capsule_capsule, segment_parameters};

pub(super) fn capsule_triangle(
    endpoints: [Vec3; 2],
    vertices: [Vec3; 3],
    radii: [f64; 2],
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    // First test the two caps, then the triangle vertices against the
    // interior of the axis. This keeps MuJoCo's contact multiplicity.
    for endpoint in endpoints {
        if let Some(contact) =
            sphere_simplex(endpoint, radii[0], &vertices, radii[1], margin, Vec3::x())
        {
            add(contact);
        }
    }
    let direction = endpoints[1] - endpoints[0];
    let length_squared = direction.norm_squared();
    if length_squared == 0. {
        return;
    }
    for vertex in vertices {
        let t = direction.dot(&(vertex - endpoints[0])) / length_squared;
        if t <= 1e-15 || t >= 1. - 1e-15 {
            continue;
        }
        let axis = endpoints[0] + t * direction;
        if let Some(contact) = round_contact(axis, vertex, radii, margin, Vec3::x()) {
            add(contact);
        }
    }
}
