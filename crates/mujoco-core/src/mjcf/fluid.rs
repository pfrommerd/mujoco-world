//! Compile the geom-level ellipsoid parameters used by MuJoCo's fluid model.

use super::{Element, Shape, Vec3};

#[derive(Clone, Copy, Debug)]
pub(crate) struct GeomFluid {
    pub interaction: f64,
    pub coefficients: [f64; 5],
    pub added_mass: Vec3,
    pub added_inertia: Vec3,
}

impl GeomFluid {
    pub(super) fn read(node: &Element, shape: Shape, size: Vec3) -> Result<Option<Self>, String> {
        let coefficients = node.partial_array("fluidcoef", [0.5, 0.25, 1.5, 1., 1.])?;
        match node.attr("fluidshape").unwrap_or("none") {
            "none" => return Ok(None),
            "ellipsoid" => {}
            other => return Err(format!("Invalid geom fluidshape {other:?}")),
        }
        let axes = fluid_semiaxes(shape, size);
        let volume = 4. / 3. * std::f64::consts::PI * axes.x * axes.y * axes.z;
        let squared = axes.component_mul(&axes);
        let kappa = if axes.min() > 0. {
            Vec3::from_fn(|i, _| added_mass_integral(axes[i], axes[(i + 1) % 3], axes[(i + 2) % 3]))
        } else {
            Vec3::zeros()
        };
        let added_mass = kappa.map(|k| volume * k / (2. - k).max(1e-14));
        let added_inertia = Vec3::from_fn(|i, _| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            let size_difference = squared[j] - squared[k];
            let kappa_difference = kappa[j] - kappa[k];
            let denominator = (2. * size_difference + (squared[j] + squared[k]) * kappa_difference)
                .abs()
                .max(1e-14);
            volume * size_difference.powi(2) * kappa_difference.abs() / denominator / 5.
        });
        Ok(Some(Self {
            interaction: 1.,
            coefficients,
            added_mass,
            added_inertia,
        }))
    }

    pub(crate) fn from_mjb(raw: [f64; 12]) -> Option<Self> {
        (raw[0] != 0.).then(|| Self {
            interaction: raw[0],
            coefficients: std::array::from_fn(|i| raw[1 + i]),
            added_mass: Vec3::from_column_slice(&raw[6..9]),
            added_inertia: Vec3::from_column_slice(&raw[9..12]),
        })
    }

    pub(crate) fn to_mjb(self) -> [f64; 12] {
        let mut raw = [0.; 12];
        raw[0] = self.interaction;
        raw[1..6].copy_from_slice(&self.coefficients);
        raw[6..9].copy_from_slice(self.added_mass.as_slice());
        raw[9..12].copy_from_slice(self.added_inertia.as_slice());
        raw
    }
}

pub(crate) fn fluid_semiaxes(shape: Shape, size: Vec3) -> Vec3 {
    match shape {
        Shape::Sphere => Vec3::repeat(size.x),
        Shape::Capsule => Vec3::new(size.x, size.x, size.y + size.x),
        Shape::Cylinder => Vec3::new(size.x, size.x, size.y),
        _ => size,
    }
}

// Use the same 15-point Gauss–Kronrod rule on the transformed integral as
// MuJoCo 4.0.1, so the added-mass constants survive transfer in either direction.
fn added_mass_integral(a: f64, b: f64, c: f64) -> f64 {
    const WEIGHTS: [f64; 15] = [
        0.01146766, 0.03154605, 0.05239501, 0.07032663, 0.08450236, 0.09517529, 0.10221647,
        0.10474107, 0.10221647, 0.09517529, 0.08450236, 0.07032663, 0.05239501, 0.03154605,
        0.01146766,
    ];
    const NODES: [f64; 15] = [
        7.865151709349917e-08,
        1.7347976913907274e-05,
        0.0003548008144506193,
        0.002846636252924549,
        0.014094260903596077,
        0.053063261727396636,
        0.17041978741317773,
        0.5,
        1.4036301548686991,
        3.9353484827022642,
        11.644841677041734,
        39.53187807410903,
        177.5711362220801,
        1429.4772912937397,
        54087.416549217705,
    ];
    const JACOBIANS: [f64; 15] = [
        5.538677720489877e-05,
        0.002080868285293228,
        0.016514126520723166,
        0.07261900344370877,
        0.23985243401862602,
        0.6868318249020725,
        1.8551129519182894,
        5.,
        14.060031152313941,
        43.28941239611009,
        156.58546376397112,
        747.9826085305024,
        5827.4042950027115,
        116754.0197944512,
        25482945.327264845,
    ];
    let inverse = [a, b, c].map(|s| (s * s).recip());
    let scale = (a * a * a * b * c).powf(0.4);
    let integral = NODES
        .into_iter()
        .zip(JACOBIANS)
        .zip(WEIGHTS)
        .map(|((node, jacobian), weight)| {
            let [x, y, z] = inverse.map(|s| 1. + scale * node * s);
            scale * jacobian * weight / (x * (x * y * z).sqrt())
        })
        .sum::<f64>();
    integral * inverse[0]
}
