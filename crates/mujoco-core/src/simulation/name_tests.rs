use crate::{Assets, Model, ObjectType::*};
const XML: &str = r#"<mujoco>
<asset><texture name="tex" type="2d" builtin="flat" width="4" height="4"/>
<material name="paint" texture="tex"/>
<mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/></asset>
<custom><text name="note" data="sample"/><numeric name="n" data="1 2"/>
<tuple name="parts"><element objtype="body" objname="link"/></tuple></custom>
<worldbody>
<light name="off" active="false"/><light name="on"/>
<camera name="lens"/><geom type="plane" size="2 2 .1" name="floor"/>
<body name="link"><joint name="hinge"/><geom size=".1" mass="2" name="ball" material="paint"/><site name="tip"/></body>
<body name="rotor"><joint name="b" type="ball"/><geom size=".1" mass="3"/></body>
</worldbody>
<contact><pair name="touch" geom1="floor" geom2="ball"/><exclude name="skip" body1="link" body2="rotor"/></contact>
<equality><joint name="fix" joint1="hinge"/></equality>
<tendon><fixed name="drive"><joint joint="hinge" coef="1"/></fixed></tendon>
<actuator><motor joint="hinge"/><position name="move" joint="hinge"/>
<pid joint="hinge" input="pos vel ff" kp="1" kv=".1"/>
<orientation joint="b" input="quat" kp="1" kv=".1"/></actuator>
<sensor><jointpos name="angle" joint="hinge"/></sensor>
<keyframe><key name="initial"/></keyframe>
</mujoco>"#;

#[test]
fn compiled_tables_and_signatures() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let m = Model::from_xml(XML, &assets).unwrap();
    let bytes = m.to_hermetic_mjb().unwrap();
    let loaded = Model::from_bytes("model.mjb", &bytes, &assets).unwrap();
    for m in [&m, &loaded] {
        for (kind, id, name) in [
            (Body, 0, "world"),
            (XBody, 1, "link"),
            (Joint, 1, "b"),
            (Geom, 1, "ball"),
            (Site, 0, "tip"),
            (Camera, 0, "lens"),
            (Light, 0, "off"),
            (Light, 1, "on"),
            (Mesh, 0, "tetra"),
            (Texture, 0, "tex"),
            (Material, 0, "paint"),
            (Pair, 0, "touch"),
            (Exclude, 0, "skip"),
            (Equality, 0, "fix"),
            (Tendon, 0, "drive"),
            (Actuator, 1, "move"),
            (Sensor, 0, "angle"),
            (Numeric, 0, "n"),
            (Text, 0, "note"),
            (Tuple, 0, "parts"),
            (Keyframe, 0, "initial"),
        ] {
            assert_eq!(m.name2id(kind, name), Some(id), "{kind:?} {name}");
            assert_eq!(m.id2name(kind, id), Some(name));
            assert_eq!(m.id2name(kind, usize::MAX), None);
        }
        assert_eq!(m.geom_id(""), None);
        assert_eq!(m.id2name(Geom, 2), None);
        assert_eq!(m.name2id(Body, "link\0x"), None);
        assert_eq!(m.id2name(Dof, 0), None);
        assert_eq!(m.total_mass(), 5.);
        assert_eq!(m.actuator_input_name(0, 0), None);
        assert_eq!(m.actuator_input_name(1, 0), Some("pos"));
        assert_eq!(m.actuator_input_name(2, 2), Some("ff"));
        assert_eq!(m.actuator_input_name(3, 0), Some("qw"));
        assert_eq!(m.actuator_input_name(3, 3), Some("qz"));
        assert_eq!(m.actuator_input_name(3, 4), None);
    }
}

#[test]
fn plugin_ids_follow_declaration_order() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco><extension><plugin plugin="mujoco.sdf.torus">
 <instance name="z_ring"/><instance name="a_ring"/></plugin></extension>
 <worldbody><geom size=".1"/></worldbody></mujoco>"#;
    let assets = Assets::new();
    let m = Model::from_xml(xml, &assets).unwrap();
    let bytes = m.to_hermetic_mjb().unwrap();
    let loaded = Model::from_bytes("model.mjb", &bytes, &assets).unwrap();
    for m in [&m, &loaded] {
        assert_eq!(m.id2name(Plugin, 0), Some("z_ring"));
        assert_eq!(m.name2id(Plugin, "a_ring"), Some(1));
    }
}

#[cfg(all(
    feature = "native-bindings",
    feature = "rust-engine",
    not(target_arch = "wasm32")
))]
#[test]
fn native_reads_compiled_name_tables() {
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let rust = Model::from_xml(XML, &assets).unwrap();
    let bytes = rust.to_hermetic_mjb().unwrap();
    let native = crate::backends::native::Model::from_bytes("model.mjb", &bytes, &assets).unwrap();
    let reference = crate::backends::native::Model::from_xml(XML, &assets).unwrap();
    for kind in [
        Body, XBody, Joint, Geom, Site, Camera, Light, Mesh, Texture, Material, Pair, Exclude,
        Equality, Tendon, Actuator, Sensor, Numeric, Text, Tuple, Keyframe,
    ] {
        for id in 0..6 {
            let expected = reference.id2name(kind, id);
            assert_eq!(rust.id2name(kind, id), expected, "{kind:?} {id}");
            assert_eq!(native.id2name(kind, id), expected, "{kind:?} {id}");
            if let Some(name) = expected {
                assert_eq!(native.name2id(kind, name), Some(id), "{kind:?} {name}");
            }
        }
    }
    for id in 0..4 {
        for input in 0..5 {
            let expected = reference.actuator_input_name(id, input);
            assert_eq!(rust.actuator_input_name(id, input), expected);
            assert_eq!(native.actuator_input_name(id, input), expected);
        }
    }
}

#[test]
fn plugin_config_and_state_follow_compiled_ids() {
    if !cfg!(feature = "rust-engine") && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let controls = (0..7)
        .map(|i| format!(r#"<plugin name="c{i}" instance="arm" joint="x" gear="0"/>"#))
        .collect::<String>();
    let xml = format!(
        r#"<mujoco><extension>
        <plugin plugin="mujoco.sdf.torus"><instance name="ring"><config key="radius1" value=".125"/></instance></plugin>
        <plugin plugin="mujoco_world.osc"><instance name="arm">
          <config key="joints" value="x"/><config key="outputs" value="drive"/>
          <config key="controls" value="c0 c1 c2 c3 c4 c5 c6"/>
          <config key="site" value="tip"/><config key="limits" value="20"/>
        </instance></plugin>
        <plugin plugin="mujoco.pid"/>
        </extension>
        <worldbody><body><joint type="slide" name="x"/><geom size=".1"/><site name="tip"/></body></worldbody>
        <actuator><plugin name="drive" instance="arm" joint="x"/>{controls}
          <plugin joint="x" plugin="mujoco.pid"><config key="kp" value="2"/></plugin>
        </actuator></mujoco>"#
    );
    let assets = Assets::new();
    let model = Model::from_xml(&xml, &assets).unwrap();
    let bytes = model.to_hermetic_mjb().unwrap();
    let loaded = Model::from_bytes("mixed.mjb", &bytes, &assets).unwrap();
    #[cfg(all(feature = "rust-engine", feature = "native-bindings"))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        use crate::{State, StateMask};

        let library = crate::native::Library::open_installed().unwrap();
        let native_model = library.load_mjb(&bytes).unwrap();
        let mut native = native_model.make_data().unwrap();
        let mut rust = loaded.make_data().unwrap();
        // Distinct values expose packing order across the physical state and plugin state.
        let state = State::Position | State::Velocity | State::Plugin;
        native.set_state(state, &[0.4, -0.3, 0.7]).unwrap();
        let checkpoint = native.state(StateMask::INTEGRATION);
        rust.set_state(StateMask::INTEGRATION, &checkpoint).unwrap();
        for bits in 0..=StateMask::INTEGRATION.bits() {
            let subset = StateMask::from_bits(bits).unwrap();
            if subset.bits() & State::Plugin as u32 == 0 {
                continue;
            }
            let expected = native.state(subset);
            assert_eq!(rust.state(subset), expected, "{subset:?}");
            assert_eq!(
                rust.extract_state(&checkpoint, StateMask::INTEGRATION, subset)
                    .unwrap(),
                expected,
                "{subset:?}",
            );
        }
    }
    #[cfg(feature = "rust-engine")]
    {
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let mut corrupt = bytes.clone();
        let address = image.arrays["plugin_stateadr"].as_ptr() as usize - bytes.as_ptr() as usize;
        corrupt[address + 4..address + 8].copy_from_slice(&1_i32.to_le_bytes());
        let error = Model::from_bytes("mixed.mjb", &corrupt, &assets).err().unwrap();
        assert!(error.contains("plugin_stateadr"), "{error}");
    }
    #[cfg(feature = "rust-engine")]
    let bare = {
        let mut bytes = bytes;
        let image = crate::mjb_bundle::File::read(&bytes).unwrap();
        let names = image.arrays["names"];
        let name = crate::mjb_bundle::PLUGIN_TEXT.as_bytes();
        let offset = names.as_ptr() as usize - bytes.as_ptr() as usize
            + names.windows(name.len()).position(|entry| entry == name).unwrap();
        bytes[offset] = b'_';
        let model = Model::from_bytes("bare.mjb", &bytes, &assets).unwrap();
        assert_eq!(model.to_hermetic_mjb().unwrap(), bytes);
        Some(model)
    };
    #[cfg(not(feature = "rust-engine"))]
    let bare: Option<Model> = None;
    for m in [&model, &loaded].into_iter().chain(bare.iter()) {
        assert_eq!(m.plugin_count(), 3);
        assert_eq!(m.plugin_kind(0), Some("mujoco.sdf.torus"));
        assert_eq!(m.plugin_kind(1), Some("mujoco_world.osc"));
        assert_eq!(m.plugin_kind(2), Some("mujoco.pid"));
        assert_eq!(m.plugin_kind(3), None);
        assert_eq!(m.plugin_config(0, "radius1"), Some(".125"));
        assert_eq!(m.plugin_config(0, "radius2"), Some(""));
        assert_eq!(m.plugin_config(1, "site"), Some("tip"));
        assert_eq!(m.plugin_config(2, "kp"), Some("2"));
        assert_eq!(m.plugin_config(2, "kd"), Some(""));
        assert_eq!(m.plugin_config(2, "kp\0"), None);
        assert_eq!(m.plugin_config(2, "unknown"), None);
        assert_eq!(m.plugin_config(usize::MAX, "kp"), None);
        assert_eq!(m.name2id(Plugin, "arm"), Some(1));
        assert_eq!(m.controller_id("arm"), Some(1));
        let mut data = m.make_data().unwrap();
        assert!(data.plugin_state(0).unwrap().is_empty());
        assert!(data.plugin_state_mut(2).unwrap().is_empty());
        assert_eq!(data.plugin_state(3), None);
        data.plugin_state_mut(1).unwrap()[0] = 0.7;
        assert_eq!(data.state(crate::State::Plugin), [0.7]);
        data.set_state(crate::State::Position, &[0.4]).unwrap();
        data.set_controller_reference(1).unwrap();
        assert_eq!(data.plugin_state(1).unwrap(), &[0.4]);
        assert!(data.set_controller_reference(3).is_err());
        use crate::view::DataView;
        #[cfg(all(feature = "native-bindings", not(feature = "rust-engine")))]
        {
            use crate::raw::{RawLibrary, RawModel};
            use crate::view::ModelView;
            let path = std::env::var_os("MUJOCO_CORE_LIBRARY").unwrap();
            // The owning model outlives both views and uses this library.
            let library = unsafe { RawLibrary::open(std::path::Path::new(&path)) }.unwrap();
            let raw =
                unsafe { RawModel::from_raw(library, std::ptr::from_ref(m.ffi()).cast()) }.unwrap();
            let mut borrowed = raw.make_data().unwrap();
            borrowed.qpos_mut()[0] = 0.6;
            borrowed.set_controller_reference(1, &[0]).unwrap();
            assert!(borrowed.set_controller_reference(1, &[usize::MAX]).is_err());
            assert!(borrowed.set_controller_reference(1, &[0, 0]).is_err());
            borrowed.forward().unwrap();
        }
        data.qpos_mut()[0] = 0.6;
        DataView::set_controller_reference(&mut data, 1, &[]).unwrap();
        assert!(DataView::set_controller_reference(&mut data, 1, &[usize::MAX]).is_err());
        assert!(DataView::set_controller_reference(&mut data, 1, &[0, 0]).is_err());
        assert_eq!(data.plugin_state(1).unwrap(), &[0.4]);
        DataView::set_controller_reference(&mut data, 1, &[0]).unwrap();
        assert_eq!(data.plugin_state(1).unwrap(), &[0.6]);
        data.forward().unwrap();
        data.reset();
        assert_eq!(data.plugin_state(1).unwrap(), &[0.]);
    }
}

#[test]
fn pressure_damping_and_inherited_servo_limits() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"
<mujoco>
  <default>
    <default class="pump"><cylinder timeconst=".1" area="2" bias=".25 -2 -.5"/></default>
    <default class="servo"><position inheritrange=".5"/></default>
    <default class="drag"><damper kv="3" ctrlrange="0 2"/></default>
  </default>
  <worldbody><body><joint name="x" type="slide" range="-1 2"/><geom size=".1" mass="1"/></body></worldbody>
  <tendon><fixed name="t" range="-2 4"><joint joint="x" coef="1"/></fixed></tendon>
  <actuator>
    <cylinder class="pump" joint="x"/>
    <cylinder class="pump" joint="x" diameter="2"/>
    <damper class="drag" joint="x"/>
    <position class="servo" joint="x"/>
    <position class="servo" joint="x" ctrlrange="-2 2"/>
    <intvelocity tendon="t" inheritrange=".5"/>
    <general joint="x" input="pressure" gainprm="2"/>
    <general joint="x" input="pos" gainprm="2" biastype="affine" biasprm="0 -2" inheritrange=".5"/>
    <general joint="x" input="vel" gaintype="affine" gainprm="1 2 3"/>
  </actuator>
</mujoco>
"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let bytes = model.to_hermetic_mjb().unwrap();
    let loaded = Model::from_bytes("actuators.mjb", &bytes, &assets).unwrap();
    let check = |m: &Model| {
        for (id, input) in [
            "pressure", "pressure", "", "pos", "pos", "vel", "pressure", "pos", "vel",
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                m.actuator_input_name(id, 0),
                (!input.is_empty()).then_some(input)
            );
            assert_eq!(m.actuator_controls(id), Some(id..id + 1));
        }
        for (id, range) in [
            (2, [0., 2.]),
            (3, [-0.25, 1.25]),
            (4, [-2., 2.]),
            (7, [-0.25, 1.25]),
        ] {
            assert_eq!(m.actuator_info(id).unwrap().control_limits, [Some(range)]);
        }
        assert_eq!(
            m.actuator_info(5).unwrap().activation_limit,
            Some([-0.5, 2.5])
        );
        let mut d = m.make_data().unwrap();
        d.qpos_mut()[0] = 0.25;
        d.qvel_mut()[0] = 0.5;
        d.ctrl_mut().fill(3.);
        d.act_mut().fill(0.5);
        d.forward().unwrap();
        assert_eq!(d.act_dot(), &[25., 25., 3.]);
        let expected = [
            0.5,
            std::f64::consts::FRAC_PI_2 - 0.5,
            -3.,
            1.,
            1.75,
            0.25,
            6.,
            2.,
            9.,
        ];
        for (&actual, expected) in d.actuator_force().iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        }
        d.step().unwrap();
        assert!(d.act()[0] > 0.5);
    };
    check(&model);
    check(&loaded);

    let unconstrained = xml.replace(" range=", r#" limited="false" range="#);
    let unconstrained = Model::from_xml(&unconstrained, &assets).unwrap();
    check(&unconstrained);
    let saved = unconstrained.to_hermetic_mjb().unwrap();
    check(&Model::from_bytes("unconstrained.mjb", &saved, &assets).unwrap());

    let scaled = xml
        .replace(
            "<worldbody>",
            r#"<worldbody><frame scale="2" massscale="3">"#,
        )
        .replace("</worldbody>", "</frame></worldbody>")
        .replace(
            r#"<cylinder class="pump" joint="x"/>"#,
            r#"<cylinder class="pump" joint="x" ctrlrange="0 4"/>"#,
        );
    let scaled = Model::from_xml(&scaled, &assets).unwrap();
    assert_eq!(
        scaled.actuator_info(0).unwrap().control_limits,
        [Some([0., 6.])]
    );
    assert_eq!(
        scaled.actuator_info(3).unwrap().control_limits,
        [Some([-0.5, 2.5])]
    );
    assert_eq!(
        scaled.actuator_info(5).unwrap().activation_limit,
        Some([-1., 5.])
    );
    let mut data = scaled.make_data().unwrap();
    data.act_mut()[0] = 0.5;
    data.forward().unwrap();
    assert_eq!(data.actuator_force()[0], 5.5);

    #[cfg(all(
        feature = "native-bindings",
        feature = "rust-engine",
        not(target_arch = "wasm32")
    ))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        let library = crate::native::Library::open_installed().unwrap();
        let native = library
            .load_bundle("actuators.xml", xml.as_bytes(), &assets)
            .unwrap();
        for source in [&native, &library.load_mjb(&bytes).unwrap()] {
            let exported = source.to_hermetic_mjb().unwrap();
            check(&Model::from_bytes("native.mjb", &exported, &assets).unwrap());
        }
    }
}

#[test]
fn general_and_shortcut_actuator_defaults_share_parameters() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"
<mujoco><default>
<default class="c"><cylinder timeconst=".5" diameter="2" bias="1 -2 -3"/></default>
<default class="g"><general gainprm="5" biasprm="1 -2 -3" dynprm=".25" ctrlrange="0 1"/></default>
<default class="d"><general gaintype="affine" gainprm="0 0 -3" ctrlrange="0 2"/></default>
</default>
<worldbody><body><joint name="x" type="slide"/><geom size=".1"/></body></worldbody>
<actuator>
<general class="c" joint="x"/><cylinder class="c" area="4" joint="x"/>
<cylinder class="g" joint="x"/><damper class="d" joint="x"/>
</actuator></mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut d = model.make_data().unwrap();
    d.qvel_mut()[0] = 0.5;
    d.ctrl_mut().fill(3.);
    d.act_mut().fill(0.5);
    d.forward().unwrap();
    assert_eq!(d.act_dot(), &[5., 5., 2.]);
    assert_eq!(
        d.actuator_force(),
        &[std::f64::consts::FRAC_PI_2 - 0.5, 1.5, 2., -3.]
    );
}

#[test]
fn actuator_defaults_resolve_the_nearest_compatible_class() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"
<mujoco>
  <default>
    <default class="nested">
      <position kp="7" kv="2" timeconst=".1" ctrlrange="-1 1"/>
      <default class="inner"><velocity kv="3"/></default>
    </default>
    <default class="mixed"><position kp="7"/><velocity kv="3"/></default>
    <default class="fixed">
      <general gainprm="4" biastype="affine" biasprm="0 -4 -2"/>
    </default>
    <default class="pid">
      <pid kp="3" kv=".3" ki=".1" input="pos ff" ffrange="-1 1"/>
    </default>
  </default>
  <worldbody><body><joint type="slide" name="x"/><geom size=".1"/></body></worldbody>
  <actuator>
    <general class="nested" joint="x"/>
    <position class="inner" joint="x"/>
    <velocity class="inner" joint="x"/>
    <position class="mixed" joint="x"/>
    <general class="mixed" joint="x"/>
    <position class="fixed" joint="x"/>
    <velocity class="fixed" joint="x"/>
    <general class="pid" joint="x"/>
  </actuator>
</mujoco>
"#;
    let assets = Assets::new();
    let model = Model::from_xml(xml, &assets).unwrap();
    let check = |m: &Model| {
        assert_eq!(m.actuator_controls(7), Some(7..9));
        assert_eq!(m.actuator_input_name(7, 1), Some("ff"));
        assert_eq!(
            m.actuator_info(7).unwrap().control_limits,
            [None, Some([-1., 1.])]
        );
        let mut d = m.make_data().unwrap();
        d.qpos_mut()[0] = 0.25;
        d.qvel_mut()[0] = 0.5;
        d.act_mut().fill(0.5);
        d.ctrl_mut().fill(2.);
        d.forward().unwrap();
        assert_eq!(d.act_dot(), &[5., 5., 1.75]);
        let expected = [0.75, 0.75, 1.5, 1.75, 4.5, 6., 6., 6.15];
        assert_eq!(d.actuator_force().len(), expected.len());
        for (id, (&actual, expected)) in d.actuator_force().iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-10,
                "actuator {id}: {actual} vs {expected}"
            );
        }
    };
    check(&model);
    let binary = model.to_hermetic_mjb().unwrap();
    check(&Model::from_bytes("defaults.mjb", &binary, &assets).unwrap());
    #[cfg(all(
        feature = "native-bindings",
        feature = "rust-engine",
        not(target_arch = "wasm32")
    ))]
    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_some() {
        let lib = crate::native::Library::open_installed().unwrap();
        for m in [
            lib.load_bundle("defaults.xml", xml.as_bytes(), &assets)
                .unwrap(),
            lib.load_mjb(&binary).unwrap(),
        ] {
            check(
                &Model::from_bytes("native.mjb", &m.to_hermetic_mjb().unwrap(), &assets).unwrap(),
            );
        }
    }
}

#[test]
fn actuator_gear_inherits_remaining_components_across_classes() {
    if cfg!(not(feature = "rust-engine")) && std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let xml = r#"<mujoco>
      <default><motor gear="1 2 3"/><default class="nested"><general gear="4 5"/></default></default>
      <worldbody><body><joint type="ball" name="rot"/><geom size=".1"/></body></worldbody>
      <actuator><motor class="nested" gear="6" joint="rot"/></actuator>
    </mujoco>"#;
    let model = Model::from_xml(xml, &Assets::new()).unwrap();
    let mut d = model.make_data().unwrap();
    d.ctrl_mut()[0] = 1.;
    d.forward().unwrap();
    assert_eq!(d.qfrc_actuator(), &[6., 5., 3.]);
}
