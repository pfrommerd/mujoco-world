//! NumPy-compatible SeedSequence and PCG64 for the existing task seed contract.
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
