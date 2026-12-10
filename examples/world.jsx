import {rename} from "mjcf";
import Robot from "asset://robots/robot.xml";

export const parameters = {spacing: {type: "number", default: 0.25}};

export function distribution({rng}) {
  return {spacing: rng.float(0.2, 0.4)};
}

export default function model({spacing}) {
  return (
    <mujoco model="two_sliders">
      <option timestep={0.002}/>
      <worldbody>
        <geom name="floor" type="plane" size={[2, 2, 0.1]}/>
        <body pos={[0, -spacing, 0]}>{rename(Robot, "left_")}</body>
        <body pos={[0, spacing, 0]}>{rename(Robot, "right_")}</body>
      </worldbody>
    </mujoco>
  );
}
