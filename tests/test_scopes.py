from pathlib import Path
from xml.etree import ElementTree

import mujoco
import pytest

from mujoco_world import AssetRepository

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def bundle(tmp_path, source, suffix="jsx"):
    path = tmp_path / f"world.{suffix}"
    path.write_text(source)
    return AssetRepository().load(path)


def test_scoped_references_aliases_and_inline_components(tmp_path):
    world = bundle(tmp_path, """
        import {inline} from "mjcf";

        function Tip(self) {
          return <site name="end"/>;
        }
        const Feet = inline(function Feet(self) {
          return <><site name={self.props.name} size={self.props.radius}/>
                    <Tip name="tip"/></>;
        });
        function Pocket(self) {
          self.alias("contact", self.children.foot);
          return <body name="shell">
            <Feet name="foot" radius={0.04}/>{self.props.children}
          </body>;
        }
        function Drive(self) {
          self.alias("control", self.children.motor);
          return <motor name="motor" joint={self.props.joint}/>;
        }
        function ForceSensor(self) {
          return <actuatorfrc name="force" actuator={self.props.actuator}/>;
        }
        export default function World(self) {
          self.alias("leftDrive", self.children.left.control);
          return <mujoco>
            <sensor><ForceSensor name="sensor" actuator={self.children.left.control}/></sensor>
            <actuator>
              <Drive name="left" joint={self.children.travel}/>
              <Drive name="right" joint={self.children.travel}/>
            </actuator>
            <worldbody>
              <body><joint name="travel" type="slide"/><geom size={0.1}/></body>
              <Pocket name="pocket"><site name="wired"/></Pocket>
            </worldbody>
          </mujoco>;
        }
    """).compile()
    names = world.exports
    assert names["leftDrive"] == names["left/control"] == names["left/motor"] == "left/motor"
    assert names["right/control"] == "right/motor"
    assert names["pocket/contact"] == names["pocket/foot"] == "pocket/foot"
    assert names["pocket/tip/end"] == "pocket/tip/end"
    assert names["wired"] == "wired"
    assert "pocket/wired" not in names
    with pytest.raises(TypeError):
        names["new"] = "new"
    model = world.model
    assert model.sensor(names["sensor/force"]).objid[0] == model.actuator(names["leftDrive"]).id
    assert model.site(names["pocket/foot"]).size[0] == pytest.approx(0.04)


def test_generated_ids_skip_names_and_discarded_components(tmp_path):
    source = bundle(tmp_path, """
        function Part(self) { return <site name="mark"/>; }
        export default function World(self) {
          const discarded = <Part/>;
          return <mujoco><worldbody>
            <Part/><site name="component-1"/><Part name="component-2"/><Part/>
          </worldbody></mujoco>;
        }
    """)
    expected = {
        "component-1": "component-1",
        "component-2/mark": "component-2/mark",
        "component-3/mark": "component-3/mark",
        "component-4/mark": "component-4/mark",
    }
    assert source.compile().exports == source.compile().exports == expected


def test_raw_xml_names_inline_and_scoped(tmp_path):
    (tmp_path / "wedge.obj").write_bytes((EXAMPLES / "assets/meshes/wedge.obj").read_bytes())
    raw = tmp_path / "robot.xml"
    raw.write_text("""
        <mujoco>
          <default><default class="finish"><geom rgba=".2 .6 .8 1"/></default></default>
          <asset><mesh file="wedge.obj"/></asset>
          <worldbody>
            <body name="base"><geom name="shell" type="mesh" mesh="wedge" class="finish"/></body>
          </worldbody>
        </mujoco>
    """)
    world = bundle(tmp_path, """
        import Robot from "./robot.xml";
        export default function World(self) {
          return <mujoco><worldbody>
            <Robot name="left"/><Robot name="right"/>{Robot}
          </worldbody></mujoco>;
        }
    """).compile()
    model = world.model
    output = world.write(tmp_path / "export")
    disk = mujoco.MjModel.from_xml_path(str(output))
    assert AssetRepository().load(output).compile().exports == world.exports
    assert world.exports["wedge"] == "wedge"
    assert world.exports["right/finish"] == "right/finish"
    assert model.nmesh == disk.nmesh == 3
    for prefix in ("", "left/", "right/"):
        geom = model.geom(world.exports[prefix + "shell"])
        assert geom.dataid[0] == model.mesh(world.exports[prefix + "wedge"]).id
        assert geom.rgba == pytest.approx([0.2, 0.6, 0.8, 1])
    standalone = AssetRepository().load(raw).compile()
    assert standalone.exports == {"base": "base", "finish": "finish", "shell": "shell", "wedge": "wedge"}


@pytest.mark.parametrize(("source", "error"), [
    ("""
        export default self => <mujoco><worldbody><body>
          <joint name="reused"/><geom name="reused"/>
        </body></worldbody></mujoco>;
    """, 'duplicate name "reused".*first declared as joint at'),
    ("""
        import {inline} from "mjcf";
        const Part = inline(self => <geom name="reused"/>);
        export default self => <mujoco><worldbody>
          <Part/><Part name="different_prop"/>
        </worldbody></mujoco>;
    """, 'duplicate name "reused"'),
    ("""
        const Part = self => <site name="tip"/>;
        export default self => <mujoco><worldbody>
          <Part name="reused"/><site name="reused"/>
        </worldbody></mujoco>;
    """, 'duplicate name "reused".*first declared as site at'),
    ("""
        const Part = self => <site name="tip"/>;
        export default self => <mujoco><worldbody>
          <Part name="reused"/><Part name="reused"/>
        </worldbody></mujoco>;
    """, 'duplicate name "reused".*first declared as component at'),
    ("""
        export default self => {
          self.alias("reused", self.children.tip);
          return <mujoco><worldbody><site name="tip"/><site name="reused"/></worldbody></mujoco>;
        };
    """, 'duplicate name "reused".*first declared as site at'),
    ("""
        export default self => {
          self.alias("first", self.children.second);
          self.alias("second", self.children.first);
          return <mujoco/>;
        };
    """, "alias cycle"),
    ("""
        const Drive = self => <motor name="motor" joint="travel"/>;
        export default self => <mujoco>
          <worldbody><body><joint name="travel"/></body></worldbody>
          <actuator><Drive name="left"/></actuator>
        </mujoco>;
    """, 'unknown name "travel" in scope "left"'),
    ("""
        export default self => <mujoco>
          <worldbody><site name="travel"/></worldbody>
          <actuator><motor joint={self.children.travel}/></actuator>
        </mujoco>;
    """, 'expected a joint reference, found site "travel"'),
])
def test_scope_diagnostics(tmp_path, source, error):
    with pytest.raises(ValueError, match=error):
        bundle(tmp_path, source).compile()


def test_standalone_xml_rejects_cross_kind_collisions(tmp_path):
    with pytest.raises(ValueError, match='duplicate name "same".*first declared as joint at'):
        bundle(tmp_path, """
            <mujoco><worldbody><body>
              <joint name="same"/><geom name="same"/>
            </body></worldbody></mujoco>
        """, suffix="xml").compile()


def test_native_attachments_inside_scoped_components(tmp_path):
    (tmp_path / "attachment.xml").write_text("""
        <mujoco model="part">
          <worldbody><body name="base"><joint name="slide"/><geom size=".1"/></body></worldbody>
        </mujoco>
    """)
    world = bundle(tmp_path, """
        function Rig(self) {
          return <mujoco>
            <asset><model file="./attachment.xml"/></asset>
            <worldbody><body><attach model="part" body="base" prefix="part_"/></body></worldbody>
            <actuator><motor name="motor" joint="part_slide"/></actuator>
          </mujoco>;
        }
        export default self => <mujoco><worldbody>
          <Rig name="left"/><Rig name="right"/>
        </worldbody></mujoco>;
    """).compile()
    model = world.model
    for instance in ("left", "right"):
        motor = model.actuator(world.exports[f"{instance}/motor"])
        assert motor.trnid[0] == model.joint(f"{instance}/part_slide").id


def test_plugin_config_only_resolves_explicit_references(tmp_path):
    world = bundle(tmp_path, """
        function Rig(self) {
          return <mujoco>
            <worldbody><body><joint name="travel"/></body></worldbody>
            <extension><plugin plugin="test"><instance name="controller">
              <config key="joints" value="travel"/>
              <config key="opaque" value={[self.children.travel, "literal"]}/>
            </instance></plugin></extension>
          </mujoco>;
        }
        export default self => <mujoco><worldbody><Rig name="left"/></worldbody></mujoco>;
    """).compile()
    configs = ElementTree.fromstring(world.xml).findall("./extension/plugin/instance/config")
    assert {config.attrib["key"]: config.attrib["value"] for config in configs} == {
        "joints": "travel",
        "opaque": "left/travel literal",
    }
