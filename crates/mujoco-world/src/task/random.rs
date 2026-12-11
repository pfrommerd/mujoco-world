//! NumPy-compatible SeedSequence, PCG64, and the `Generator` methods tasks use.
//! See the NumPy and PCG notices in the distribution NOTICE file.

pub fn seed_words<const N: usize>(values: &[u64]) -> [u64; N] {
    let entropy = values
        .iter()
        .flat_map(|&n| {
            [
                Some(n as u32),
                (n > u32::MAX as u64).then_some((n >> 32) as u32),
            ]
            .into_iter()
            .flatten()
        })
        .collect::<Vec<_>>();
    let mut multiplier = 0x43b0d7e5_u32;
    let mut hash = |word: u32| {
        let mixed = word ^ multiplier;
        multiplier = multiplier.wrapping_mul(0x931e8875);
        let mixed = mixed.wrapping_mul(multiplier);
        mixed ^ (mixed >> 16)
    };
    let mix = |left: u32, right: u32| {
        let mixed = left
            .wrapping_mul(0xca01f9dd)
            .wrapping_sub(right.wrapping_mul(0x4973f715));
        mixed ^ (mixed >> 16)
    };
    let mut pool: [u32; 4] = std::array::from_fn(|i| hash(entropy.get(i).copied().unwrap_or(0)));
    for i in 0..pool.len() {
        for j in 0..pool.len() {
            if i != j {
                pool[j] = mix(pool[j], hash(pool[i]));
            }
        }
    }
    for word in entropy.into_iter().skip(pool.len()) {
        for cell in &mut pool {
            *cell = mix(*cell, hash(word));
        }
    }
    let mut multiplier = 0x8b51f9dd_u32;
    let mut word = |index: usize| {
        let next = pool[index % pool.len()] ^ multiplier;
        multiplier = multiplier.wrapping_mul(0x58f38ded);
        let next = next.wrapping_mul(multiplier);
        next ^ (next >> 16)
    };
    std::array::from_fn(|i| u64::from(word(i * 2)) | (u64::from(word(i * 2 + 1)) << 32))
}

pub struct Pcg {
    state: u128,
    increment: u128,
    spare: Option<u32>,
}

impl Pcg {
    pub fn new(seed: u64, draw: u64) -> Self {
        let [a, b, c, d] = seed_words(&[seed, draw]);
        let initial = (u128::from(a) << 64) | u128::from(b);
        let increment = (((u128::from(c) << 64) | u128::from(d)) << 1) | 1;
        let mut rng = Self {
            state: increment.wrapping_add(initial),
            increment,
            spare: None,
        };
        rng.next();
        rng
    }

    fn next(&mut self) -> u64 {
        let multiplier = 0x2360ed051fc65da44385df649fccf645;
        self.state = self
            .state
            .wrapping_mul(multiplier)
            .wrapping_add(self.increment);
        (((self.state >> 64) as u64) ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 9007199254740992.
    }

    /// `Generator.uniform(low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    /// `Generator.normal(mean, deviation)`: NumPy's ziggurat standard normal.
    pub fn normal(&mut self, mean: f64, deviation: f64) -> f64 {
        mean + deviation * self.standard_normal()
    }

    fn standard_normal(&mut self) -> f64 {
        use super::ziggurat::{FI, INV_R, KI, R, WI};
        loop {
            let mut r = self.next();
            let index = (r & 0xff) as usize;
            r >>= 8;
            let negative = r & 1 != 0;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * WI[index];
            if negative {
                x = -x;
            }
            if rabs < KI[index] {
                return x;
            }
            if index == 0 {
                loop {
                    let xx = -INV_R * (-self.unit()).ln_1p();
                    let yy = -(-self.unit()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 != 0 {
                            -(R + xx)
                        } else {
                            R + xx
                        };
                    }
                }
            } else if (FI[index - 1] - FI[index]) * self.unit() + FI[index] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    pub fn choice(&mut self, count: u32) -> u32 {
        if count <= 1 {
            return 0;
        }
        loop {
            let value = if let Some(value) = self.spare.take() {
                value
            } else {
                let raw = self.next();
                self.spare = Some((raw >> 32) as u32);
                raw as u32
            };
            let product = u64::from(value) * u64::from(count);
            if product as u32 >= count.wrapping_neg() % count {
                return (product >> 32) as u32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference values from NumPy 2.5.5 `default_rng([seed, draw])`.
    const CASES: [(u64, u64, f64, u32, f64, [f64; 3]); 5] = [
        (
            0,
            0,
            0.9108850619643629,
            4,
            0.7514604421867865,
            [0.1257302210933933, -0.1321048632913019, 0.6404226504432821],
        ),
        (
            1,
            2,
            0.34524542999681573,
            3,
            -1.9016125106584014,
            [-1.2008062553292007, 0.8252910543661071, 0.6368033489970814],
        ),
        (
            7,
            3,
            1.9251006611585044,
            3,
            -2.834558003340356,
            [-1.667279001670178, 0.06387511169027424, 1.4946322078314938],
        ),
        (
            1234,
            0,
            1.9300993000944264,
            4,
            -2.707673610792603,
            [-1.6038368053963015, 0.06409991400376411, 0.7408912958767259],
        ),
        (
            u64::MAX - 1,
            5,
            0.6812887849479505,
            0,
            -0.7045189406472598,
            [-0.6022594703236299, -0.3412212697181664, 0.6089533677450504],
        ),
    ];

    #[test]
    fn matches_numpy_generator() {
        for (seed, draw, uniform, choice, normal, standard) in CASES {
            assert_eq!(Pcg::new(seed, draw).uniform(-1., 2.), uniform);
            assert_eq!(Pcg::new(seed, draw).choice(5), choice);
            assert_eq!(Pcg::new(seed, draw).normal(0.5, 2.), normal);
            let mut rng = Pcg::new(seed, draw);
            assert_eq!(standard.map(|_| rng.standard_normal()), standard);
        }
    }

    #[test]
    fn normal_tail_and_long_streams_match_numpy() {
        assert_eq!(Pcg::new(3, 5606).standard_normal(), 3.6700373866111917);
        let mut rng = Pcg::new(11, 0);
        let sum = (0..20000).fold(0., |sum, _| sum + rng.standard_normal());
        assert_eq!(sum, 45.872982768906944);
        let mut rng = Pcg::new(11, 1);
        assert_eq!([0; 6].map(|_| rng.choice(7)), [2, 1, 1, 6, 6, 6]);
        assert_eq!(seed_words::<1>(&[7, 1, 2]), [6837620415509415036]);
    }
}
