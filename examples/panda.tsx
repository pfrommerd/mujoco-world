import Panda, {HOME, observeArm} from "@robots/panda";
import {task} from "mjcf";

export default function World() {
  task.groups([1]);
  observeArm(0);
  return (
    <mujoco model="panda">
      <compiler angle="radian"/>
      <option timestep={0.002} integrator="implicitfast" iterations={20}/>
      <worldbody>
        <Panda home={HOME} noise={0} gripper={0.04} keyboard hideCollision/>
      </worldbody>
    </mujoco>
  );
}
