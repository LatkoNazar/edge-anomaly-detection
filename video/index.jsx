import React from "react";
import { Composition, registerRoot } from "remotion";
import { Line } from "./line";
const Root = () => (
  <Composition
    id="Inspection"
    component={Line}
    durationInFrames={900}
    fps={30}
    width={1600}
    height={900}
  />
);
registerRoot(Root);
