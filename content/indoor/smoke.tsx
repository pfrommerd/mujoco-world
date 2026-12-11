// Development entry: a generated house without a task or robot.
import {generate, render, describe} from "./scene.tsx";

export const parameters = {
  house: {type: "string", default: "any"},
  style: {type: "string", default: "any"},
};

export default function Smoke({props}: {props: {house: string; style: string}}) {
  const scene = generate({house: props.house, style: props.style, fixtures: [], rooms: []});
  return render(scene, "indoor_smoke", describe(scene));
}
