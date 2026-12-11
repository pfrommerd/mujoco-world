use super::{Data, Model};
use crate::sampling::Sampling;

const TIME_EPSILON: f64 = 1e-15;

pub(super) struct History {
    pub(super) last_tick: f64,
    oldest: usize,
    times: Vec<f64>,
    values: Vec<f64>,
}

impl History {
    pub(super) fn new(
        sampling: Sampling,
        timestep: f64,
        initial: &[f64],
        initial_tick: f64,
    ) -> Option<Self> {
        if sampling.samples <= 0 {
            return None;
        }
        let n = sampling.samples as usize;
        let [period, phase] = sampling.interval;
        let mut times = vec![0.; n];
        let last_tick = if period == 0. {
            initial_tick
        } else if phase == 0. {
            -period
        } else {
            phase
        };
        if period <= timestep {
            let offset = if period > 0. && phase != 0. { n - 1 } else { n };
            for (i, time) in times.iter_mut().enumerate() {
                *time = -((offset - i) as f64) * timestep;
            }
        } else {
            // Round past interval ticks up to the simulation's time grid.
            let mut next = f64::INFINITY;
            for (i, time) in times.iter_mut().rev().enumerate() {
                let mut grid = (last_tick - i as f64 * period) / timestep;
                let rounded = (grid + 0.5).floor();
                if (grid - rounded).abs() <= 1e-12 * grid.abs().max(1.) {
                    grid = rounded;
                }
                next = grid.ceil().min(next - 1.);
                *time = next * timestep;
            }
        }
        Some(Self {
            last_tick,
            oldest: 0,
            times,
            values: initial.repeat(n),
        })
    }

    pub(super) fn due(&self, config: Sampling, time: f64) -> bool {
        config.interval[0] == 0. || self.last_tick + config.interval[0] <= time
    }

    fn samples(&self) -> usize {
        self.times.len()
    }

    fn state_size(&self) -> usize {
        2 + self.times.len() + self.values.len()
    }

    fn append_state(&self, state: &mut Vec<f64>) {
        let newest = self.physical(self.samples() - 1);
        state.extend_from_slice(&[self.last_tick, newest as f64]);
        state.extend_from_slice(&self.times);
        state.extend_from_slice(&self.values);
    }

    fn set_state(&mut self, state: &[f64]) {
        let n = self.samples();
        self.last_tick = state[0];
        self.oldest = (state[1] as usize + 1) % n;
        self.times.copy_from_slice(&state[2..2 + n]);
        self.values.copy_from_slice(&state[2 + n..]);
    }

    pub(super) fn record(&mut self, time: f64, sample: &[f64]) {
        let dimension = sample.len();
        let n = self.times.len();
        let index = self.lower_bound(time);
        let physical = self.physical(index.min(n - 1));
        let exact = index < n && (self.times[physical] - time).abs() < TIME_EPSILON;
        let slot = if exact {
            physical
        } else {
            match index {
                0 => self.oldest,
                _ if index == n => {
                    let slot = self.oldest;
                    self.oldest = (self.oldest + 1) % n;
                    slot
                }
                _ => {
                    for dst in 0..index - 1 {
                        let from = self.physical(dst + 1);
                        let to = self.physical(dst);
                        self.times[to] = self.times[from];
                        self.values
                            .copy_within(from * dimension..(from + 1) * dimension, to * dimension);
                    }
                    self.physical(index - 1)
                }
            }
        };
        if !exact {
            self.times[slot] = time;
        }
        self.values[slot * dimension..(slot + 1) * dimension].copy_from_slice(sample);
    }

    pub(super) fn read(&self, config: Sampling, time: f64, result: &mut [f64]) {
        let query = time - config.delay;
        let n = self.times.len();
        let dimension = result.len();
        let time = |i| self.times[self.physical(i)];
        let values = |i| {
            let start = self.physical(i) * dimension;
            &self.values[start..start + dimension]
        };
        if query <= time(0) + TIME_EPSILON {
            result.copy_from_slice(values(0));
        } else if query >= time(n - 1) - TIME_EPSILON {
            result.copy_from_slice(values(n - 1));
        } else {
            let hi = self.lower_bound(query).clamp(1, n - 1);
            let lo = hi - 1;
            if (time(hi) - query).abs() < TIME_EPSILON {
                result.copy_from_slice(values(hi));
            } else if config.interpolation == 0 {
                result.copy_from_slice(values(lo));
            } else {
                let span = time(hi) - time(lo);
                let alpha = (query - time(lo)) / span;
                let a = alpha * alpha;
                let b = a * alpha;
                let [h00, h10, h01, h11] = [
                    2. * b - 3. * a + 1.,
                    b - 2. * a + alpha,
                    -2. * b + 3. * a,
                    b - a,
                ];
                for i in 0..result.len() {
                    let p = values(lo)[i];
                    let q = values(hi)[i];
                    result[i] = if config.interpolation == 1 {
                        p + alpha * (q - p)
                    } else {
                        let p_slope = if lo > 0 {
                            (q - values(lo - 1)[i]) / (time(hi) - time(lo - 1))
                        } else {
                            0.
                        };
                        let q_slope = if hi + 1 < n {
                            (values(hi + 1)[i] - p) / (time(hi + 1) - time(lo))
                        } else {
                            0.
                        };
                        h00 * p + h10 * span * p_slope + h01 * q + h11 * span * q_slope
                    };
                }
            }
        }
    }

    fn physical(&self, index: usize) -> usize {
        (self.oldest + index) % self.times.len()
    }

    fn lower_bound(&self, time: f64) -> usize {
        let (mut lo, mut hi) = (0, self.times.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.times[self.physical(mid)] < time {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

impl Data {
    fn history_buffers(&self) -> impl Iterator<Item = &History> {
        self.control_history.iter().flatten().chain(
            self.sensor_history
                .iter()
                .flatten()
                .map(|sensor| &sensor.buffer),
        )
    }

    pub(crate) fn history_state_size(&self) -> usize {
        self.history_buffers().map(History::state_size).sum()
    }

    pub(crate) fn append_history_state(&self, values: &mut Vec<f64>) {
        for history in self.history_buffers() {
            history.append_state(values);
        }
    }

    pub(crate) fn validate_history_state(&self, values: &[f64]) -> Result<(), String> {
        let mut offset = 0;
        for history in self.history_buffers() {
            crate::simulation::validate_history_cursor(values[offset + 1], history.samples())?;
            offset += history.state_size();
        }
        Ok(())
    }

    pub(crate) fn restore_history_state(&mut self, values: &[f64]) {
        let mut remaining = values;
        let control = self.control_history.iter_mut().flatten();
        let sensors = self
            .sensor_history
            .iter_mut()
            .flatten()
            .map(|sensor| &mut sensor.buffer);
        for history in control.chain(sensors) {
            let (state, rest) = remaining.split_at(history.state_size());
            history.set_state(state);
            remaining = rest;
        }
    }

    pub(super) fn record_controls(&mut self, model: &Model, time: f64) {
        for (history, actuator) in self.control_history.iter_mut().zip(&model.actuators) {
            if let Some(history) = history {
                let start = actuator.control_start;
                let inputs = &self.ctrl[start..start + actuator.control_count()];
                history.record(time, inputs);
            }
        }
    }
}
