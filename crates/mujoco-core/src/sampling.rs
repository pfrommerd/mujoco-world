#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Sampling {
    pub samples: i32,
    pub interpolation: i32,
    pub delay: f64,
    pub interval: [f64; 2],
}

impl Sampling {
    pub(crate) fn size(self, dimension: usize) -> usize {
        if self.samples > 0 {
            2 + (1 + dimension) * self.samples as usize
        } else {
            0
        }
    }

    pub(crate) fn validate(self) -> Result<(), String> {
        let [period, phase] = self.interval;
        if self.samples > 1 << 24
            || !(0..=2).contains(&self.interpolation)
            || !self.delay.is_finite()
            || (self.delay > 0. && self.samples <= 0)
            || !period.is_finite()
            || !phase.is_finite()
            || period < 0.
            || phase > 0.
            || (period > 0. && phase <= -period)
        {
            return Err("Invalid history, delay, interpolation or interval".into());
        }
        Ok(())
    }
}
