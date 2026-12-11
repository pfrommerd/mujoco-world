use super::{FICTITIOUS_DENSITY, Vec3, composite_gauss};

pub(super) type Moments = [[[f64; 5]; 5]; 5];

pub(super) struct Projector {
    count: usize,
    transform: Vec<[f64; 5]>,
    triangle_rule: Vec<(f64, f64)>,
}

impl Projector {
    pub(super) fn new(order: usize) -> Self {
        let count = 2 * order + 1;
        let samples = composite_gauss(order);
        let basis: Vec<_> = samples
            .iter()
            .map(|&(point, _)| legendre(point).0)
            .collect();
        let mut gram = [[0.; 10]; 5];
        for r in 0..count {
            for c in 0..count {
                gram[r][c] = samples
                    .iter()
                    .zip(&basis)
                    .map(|(&(_, w), values)| w * values[r] * values[c])
                    .sum();
            }
            gram[r][count + r] = 1.;
        }
        for column in 0..count {
            let mut pivot = column;
            for row in column + 1..count {
                if gram[row][column].abs() > gram[pivot][column].abs() {
                    pivot = row;
                }
            }
            gram.swap(column, pivot);
            let inverse = gram[column][column].recip();
            for value in &mut gram[column][..2 * count] {
                *value *= inverse;
            }
            let diagonal = gram[column];
            for (index, row) in gram[..count].iter_mut().enumerate() {
                if index != column {
                    let factor = row[column];
                    for (value, &entry) in row[..2 * count].iter_mut().zip(&diagonal) {
                        *value -= factor * entry;
                    }
                }
            }
        }
        let transform = basis
            .iter()
            .map(|values| {
                let mut out = [0.; 5];
                for r in 0..count {
                    out[r] = (0..count).map(|c| values[c] * gram[c][count + r]).sum();
                }
                out
            })
            .collect();
        Self {
            count,
            transform,
            triangle_rule: triangle_rule(order),
        }
    }

    pub(super) fn integrate(&self, faces: &[Vec<Vec3>], moments: &mut Moments) {
        self.integrate_oriented(faces, moments, 1.);
    }

    pub(super) fn integrate_oriented(
        &self,
        faces: &[Vec<Vec3>],
        moments: &mut Moments,
        orientation: f64,
    ) {
        for face in faces {
            let origin = face[0];
            for edge in face[1..].windows(2) {
                let along = edge[0] - origin;
                let across = edge[1] - origin;
                let projected = along.y * across.z - along.z * across.y;
                if projected.abs() < 1e-16 {
                    continue;
                }
                for &(r, wr) in &self.triangle_rule {
                    for &(s, ws) in &self.triangle_rule {
                        let point = origin + r * along + ((1. - r) * s) * across;
                        let (_, px) = legendre(point.x);
                        let (py, _) = legendre(point.y);
                        let (pz, _) = legendre(point.z);
                        let weight = orientation * projected * wr * ws * (1. - r);
                        for i in 0..self.count {
                            let x = px[i] * weight;
                            for j in 0..self.count {
                                let xy = x * py[j];
                                for k in 0..self.count {
                                    moments[i][j][k] += xy * pz[k];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn fit(&self, moments: Moments) -> Box<[f64]> {
        let points = self.transform.len();
        let mut z = [[[0.; 6]; 5]; 5];
        let mut yz = [[[0.; 6]; 6]; 5];
        for i in 0..self.count {
            for j in 0..self.count {
                for (k, h) in self.transform.iter().enumerate() {
                    z[i][j][k] = (0..self.count).map(|m| moments[i][j][m] * h[m]).sum();
                }
            }
            for (j, h) in self.transform.iter().enumerate() {
                for k in 0..points {
                    yz[i][j][k] = (0..self.count).map(|m| z[i][m][k] * h[m]).sum();
                }
            }
        }
        let mut alpha = Vec::with_capacity(points.pow(3));
        for h in &self.transform {
            for j in 0..points {
                for k in 0..points {
                    let density: f64 = (0..self.count).map(|m| yz[m][j][k] * h[m]).sum();
                    alpha.push(FICTITIOUS_DENSITY + (1. - FICTITIOUS_DENSITY) * density);
                }
            }
        }
        alpha.into_boxed_slice()
    }
}

fn legendre(s: f64) -> ([f64; 5], [f64; 5]) {
    let x = 2. * s - 1.;
    let sq = x * x;
    let p = [
        1.,
        x,
        0.5 * (3. * sq - 1.),
        0.5 * x * (5. * sq - 3.),
        0.125 * (35. * sq * sq - 30. * sq + 3.),
    ];
    let fifth = 0.125 * x * (63. * sq * sq - 70. * sq + 15.);
    (
        p,
        [
            s,
            (p[2] - p[0]) / 6.,
            (p[3] - p[1]) / 10.,
            (p[4] - p[2]) / 14.,
            (fifth - p[3]) / 18.,
        ],
    )
}

fn triangle_rule(order: usize) -> Vec<(f64, f64)> {
    if order == 1 {
        let shift = (10_f64 / 7.).sqrt();
        let root = 70_f64.sqrt();
        let x1 = (5. - 2. * shift).sqrt() / 3.;
        let x2 = (5. + 2. * shift).sqrt() / 3.;
        let w1 = (322. + 13. * root) / 1800.;
        let w2 = (322. - 13. * root) / 1800.;
        vec![
            (0.5, 64. / 225.),
            (0.5 - 0.5 * x1, w1),
            (0.5 + 0.5 * x1, w1),
            (0.5 - 0.5 * x2, w2),
            (0.5 + 0.5 * x2, w2),
        ]
    } else {
        [
            (0.183_434_642_495_649_8, 0.362_683_783_378_362),
            (0.525_532_409_916_329, 0.313_706_645_877_887_27),
            (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
            (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
        ]
        .into_iter()
        .flat_map(|(x, w)| [(0.5 - 0.5 * x, 0.5 * w), (0.5 + 0.5 * x, 0.5 * w)])
        .collect()
    }
}
