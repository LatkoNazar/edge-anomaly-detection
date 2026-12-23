import React from "react";
import { Composition, registerRoot } from "remotion";
import { Line } from "./line";
const Root = () => (
  <Composition
    id="Inspection"
    component={Line}
    durationInFrames={1800}
    fps={60}
    width={1600}
    height={900}
  />
);
registerRoot(Root);
