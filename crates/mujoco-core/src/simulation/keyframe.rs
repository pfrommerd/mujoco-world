/// Snapshot of one compiled keyframe in model coordinate order.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    pub name: String,
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub act: Vec<f64>,
    pub ctrl: Vec<f64>,
    pub mocap_pos: Vec<f64>,
    pub mocap_quat: Vec<f64>,
    pub plastic: Vec<f64>,
}

#[cfg(feature = "rust-engine")]
impl Keyframe {
    pub(crate) fn fields(&self) -> [(&'static str, &[f64]); 8] {
        [
            ("key_time", std::slice::from_ref(&self.time)),
            ("key_qpos", &self.qpos),
            ("key_qvel", &self.qvel),
            ("key_act", &self.act),
            ("key_ctrl", &self.ctrl),
            ("key_mpos", &self.mocap_pos),
            ("key_mquat", &self.mocap_quat),
            ("key_plastic", &self.plastic),
        ]
    }
}
