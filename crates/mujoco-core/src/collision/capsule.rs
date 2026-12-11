use super::{Contact, Vec3};

pub(crate) fn capsule_capsule(
    first: [Vec3; 2],
    second: [Vec3; 2],
    radii: [f64; 2],
    margin: f64,
    mut add: impl FnMut(Contact),
) {
    let u = first[1] - first[0];
    let v = second[1] - second[0];
    let alternative = u
        .try_normalize(1e-15)
        .unwrap_or_else(Vec3::z)
        .cross(&v.try_normalize(1e-15).unwrap_or_else(Vec3::z));
    for [s, t] in segment_parameters(first[0] - second[0], u, v)
        .into_iter()
        .flatten()
    {
        let a = first[0] + s * u;
        let b = second[0] + t * v;
        if let Some(contact) = round_contact(a, b, radii, margin, alternative) {
            add(contact);
        }
    }
}

pub(crate) fn round_contact(
    a: Vec3,
    b: Vec3,
    radii: [f64; 2],
    margin: f64,
    fallback: Vec3,
) -> Option<Contact> {
    let delta = b - a;
    let distance = delta.norm() - radii[0] - radii[1];
    if distance > margin {
        return None;
    }
    let normal = delta
        .try_normalize(1e-15)
        .unwrap_or_else(|| fallback.try_normalize(1e-15).unwrap_or_else(Vec3::x));
    Some(Contact {
        point: a + (radii[0] + 0.5 * distance) * normal,
        normal,
        distance,
    })
}

pub(crate) fn segment_parameters(offset: Vec3, u: Vec3, v: Vec3) -> [Option<[f64; 2]>; 2] {
    let u2 = u.norm_squared();
    let v2 = v.norm_squared();
    let u_offset = u.dot(&offset);
    let v_offset = v.dot(&offset);
    let uv = u.dot(&v);
    if u2 <= 1e-15 && v2 <= 1e-15 {
        return [Some([0., 0.]), None];
    }
    if u2 <= 1e-15 {
        return [Some([0., (v_offset / v2).clamp(0., 1.)]), None];
    }
    if v2 <= 1e-15 {
        return [Some([(-u_offset / u2).clamp(0., 1.), 0.]), None];
    }

    let at_start = (-u_offset / u2).clamp(0., 1.);
    let at_end = ((uv - u_offset) / u2).clamp(0., 1.);
    let clip_to_second = |s: f64| {
        let t = (uv * s + v_offset) / v2;
        if t < 0. {
            [at_start, 0.]
        } else if t > 1. {
            [at_end, 1.]
        } else {
            [s, t]
        }
    };

    let cross = u.cross(&v);
    let determinant = cross.norm_squared();
    if determinant > 1e-8 * u2 * v2 {
        let s = (cross.dot(&v.cross(&offset)) / determinant).clamp(0., 1.);
        [Some(clip_to_second(s)), None]
    } else {
        // Near-parallel capsules can have a contact at both ends of their overlap.
        [Some(clip_to_second(0.)), Some(clip_to_second(1.))]
    }
}
