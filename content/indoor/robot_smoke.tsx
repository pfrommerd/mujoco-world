// Development entry: one embodiment on an empty floor.
import {task} from "mjcf";
import {embodiment} from "@robots/embodiment";

export const parameters = {robot: {type: "string", default: "panda"}};

export default function RobotSmoke({props}: {props: {robot: string}}) {
  const robot = embodiment(props.robot);
  robot.declare({noise: 0});
  task.horizon(1000);
  return <mujoco model="robot_smoke">
    <compiler angle="radian" autolimits="true"/>
    <option timestep={0.002} integrator="implicitfast"/>
    <worldbody>
      <light pos={[0, 0, 3]} dir={[0, 0, -1]}/>
      <geom name="floor" type="plane" size={[3, 3, 0.1]} rgba={[0.8, 0.8, 0.8, 1]}/>
      <geom name="table" type="box" pos={[0.75, 0, 0.2]} size={[0.2, 0.4, 0.2]} rgba={[0.6, 0.5, 0.4, 1]}/>
      {robot.render()}
    </worldbody>
  </mujoco>;
}
