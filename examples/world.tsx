import Robot from "./assets/robot.xml";

export const parameters = {spacing: {type: "number", default: 0.25}};

export function distribution({rng}: {rng: {float(low: number, high: number): number}}) {
  return {spacing: rng.float(0.2, 0.4)};
}

type WorldProps = {spacing: number};

export default function World(self: {props: WorldProps}) {
  const {spacing} = self.props;
  return (
    <mujoco model="two_sliders">
      <option timestep={0.002}/>
      <worldbody>
        <geom name="floor" type="plane" size={[2, 2, 0.1]}/>
        <body pos={[0, -spacing, 0]}><Robot name="left"/></body>
        <body pos={[0, spacing, 0]}><Robot name="right"/></body>
      </worldbody>
    </mujoco>
  );
}
