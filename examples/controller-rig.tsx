export default function ControllerRig(self: {children: Record<string, unknown>}) {
  const names = self.children;
  return (
    <mujoco model="controller_rig">
      <option timestep="0.002" gravity="0 0 0"/>
      <extension>
        <plugin plugin="mujoco_world.osc">
          <instance name="arm">
            <config key="joints" value={[names.arm_x, names.arm_y, names.arm_yaw]}/>
            <config key="outputs" value={[names.arm_fx, names.arm_fy, names.arm_tz]}/>
            <config key="site" value={names.tool}/>
            <config key="limits" value="30 30 15"/>
            <config key="controls" value={[
                names.arm_px, names.arm_py, names.arm_pz,
                names.arm_qw, names.arm_qx, names.arm_qy, names.arm_qz,
              ]}/>
          </instance>
        </plugin>
        <plugin plugin="mujoco_world.parallel_gripper">
          <instance name="hand">
            <config key="joints" value={[names.finger_left, names.finger_right]}/>
            <config key="outputs" value={[names.finger_fl, names.finger_fr]}/>
            <config key="controls" value={names.closure}/>
            <config key="ranges" value="0 0.03 0 -0.03"/>
          </instance>
        </plugin>
        <plugin plugin="mujoco_world.kinematic_position">
          <instance name="drive">
            <config key="joints" value={names.cart_x}/>
            <config key="outputs" value={names.cart_target}/>
          </instance>
        </plugin>
      </extension>
      <worldbody>
        <body name="arm_body" pos="0 0 0.2">
          <joint name="arm_x" type="slide" axis="1 0 0"/>
          <joint name="arm_y" type="slide" axis="0 1 0"/>
          <joint name="arm_yaw" type="hinge" axis="0 0 1"/>
          <geom type="box" size=".05 .03 .02" mass="1" contype="0" conaffinity="0"/>
          <site name="tool" pos=".04 0 0" size=".012"/>
          <body name="left" pos=".08 -.05 0">
            <joint name="finger_left" type="slide" axis="0 1 0"/>
            <geom type="box" size=".025 .005 .015" mass=".12" contype="0" conaffinity="0"/>
          </body>
          <body name="right" pos=".08 .05 0">
            <joint name="finger_right" type="slide" axis="0 1 0"/>
            <geom type="box" size=".025 .005 .015" mass=".12" contype="0" conaffinity="0"/>
          </body>
        </body>
        <body name="cart" pos="0 .4 0">
          <joint name="cart_x" type="slide" axis="1 0 0"/>
          <geom type="sphere" size=".05" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <plugin name="arm_px" instance="arm" joint="arm_x" gear="0"/>
        <plugin name="arm_py" instance="arm" joint="arm_x" gear="0"/>
        <plugin name="arm_pz" instance="arm" joint="arm_x" gear="0"/>
        <plugin name="arm_qw" instance="arm" joint="arm_x" gear="0"/>
        <plugin name="arm_qx" instance="arm" joint="arm_x" gear="0"/>
        <plugin name="arm_qy" instance="arm" joint="arm_x" gear="0"/>
        <plugin name="arm_qz" instance="arm" joint="arm_x" gear="0"/>
        <plugin name="arm_fx" instance="arm" joint="arm_x"/>
        <plugin name="arm_fy" instance="arm" joint="arm_y"/>
        <plugin name="arm_tz" instance="arm" joint="arm_yaw"/>
        <plugin name="closure" instance="hand" joint="finger_left" gear="0"/>
        <plugin name="finger_fl" instance="hand" joint="finger_left"/>
        <plugin name="finger_fr" instance="hand" joint="finger_right"/>
        <plugin name="cart_target" instance="drive" joint="cart_x"/>
      </actuator>
    </mujoco>
  );
}
