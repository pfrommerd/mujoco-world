import {rename} from "mjcf";
import rig from "./controllers.xml";

export const parameters = {obstacle: {type: "bool", default: false}};

export default function model({obstacle}) {
  return (
    <mujoco model="controllers">
      <worldbody>
        {rename(rig, "demo_")}
        {obstacle && <geom name="wall" type="box" pos={[0.25, 0.4, 0]} size={[0.02, 0.12, 0.12]}/>}
      </worldbody>
    </mujoco>
  );
}
