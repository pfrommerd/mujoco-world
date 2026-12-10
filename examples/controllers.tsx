import ControllerRig from "./controller-rig.tsx";

export const parameters = {obstacle: {type: "bool", default: false}};

export default function World(self: {props: {obstacle: boolean}}) {
  const {obstacle} = self.props;
  return (
    <mujoco model="controllers">
      <worldbody>
        <ControllerRig name="demo"/>
        {obstacle && <geom name="wall" type="box" pos={[0.25, 0.4, 0]} size={[0.02, 0.12, 0.12]}/>}
      </worldbody>
    </mujoco>
  );
}
