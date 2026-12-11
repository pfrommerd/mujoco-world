use super::{Data, EvaluationCallbacks, Model};
use crate::{WarningKind, WarningStat};

pub(super) fn bad(x: f64) -> bool {
    !(-1e10..=1e10).contains(&x)
}

impl Data {
    pub(crate) fn warning(&self, kind: WarningKind) -> WarningStat {
        self.warnings[kind as usize]
    }
    pub(crate) fn record_warning(&mut self, kind: WarningKind, info: i32) {
        let w = &mut self.warnings[kind as usize];
        w.count = w.count.saturating_add(1);
        w.last_info = info;
    }

    fn bad_dof(&self, values: &[f64]) -> Option<usize> {
        values.iter().enumerate().position(|(i, &value)| {
            bad(value) && !self.sleep.as_ref().is_some_and(|s| s.dof_asleep(i))
        })
    }

    fn warn_state(&mut self, model: &Model, userdata: &mut [f64], kind: WarningKind, index: usize) {
        // Reset clears previous warnings, then the triggering warning remains.
        if model.autoreset_enabled {
            self.reset_for_step(model, userdata);
        }
        self.record_warning(kind, index as i32);
    }
    pub(crate) fn check_pos(&mut self, model: &Model, userdata: &mut [f64]) {
        if let Some(i) = self.qpos.iter().position(|&x| bad(x)) {
            self.warn_state(model, userdata, WarningKind::BadPosition, i);
        }
    }
    pub(crate) fn check_vel(&mut self, model: &Model, userdata: &mut [f64]) {
        if let Some(i) = self.bad_dof(&self.qvel) {
            self.warn_state(model, userdata, WarningKind::BadVelocity, i);
        }
    }
    pub(crate) fn check_acc(
        &mut self,
        model: &Model,
        userdata: &mut [f64],
        callbacks: &mut EvaluationCallbacks<'_>,
    ) -> Result<(), String> {
        if let Some(i) = self.bad_dof(&self.qacc) {
            self.warn_state(model, userdata, WarningKind::BadAcceleration, i);
            if model.autoreset_enabled {
                self.forward_with_callbacks(model, callbacks)?;
            }
        }
        Ok(())
    }
}
