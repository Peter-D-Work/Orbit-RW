import { describe, expect, it } from "vitest";
import { sceneToPreviewBoxes } from "./previewGeometry";
import { defaultScene } from "./types";

describe("sceneToPreviewBoxes", () => {
  it("includes ground sized from form half-extents", () => {
    const scene = defaultScene();
    scene.ground.size_x = 4;
    scene.ground.size_y = 5;
    const boxes = sceneToPreviewBoxes(scene);
    const ground = boxes.find((item) => item.kind === "ground");
    expect(ground).toBeDefined();
    expect(ground?.size[0]).toBe(8);
    expect(ground?.size[2]).toBe(10);
  });

  it("maps obstacle position and size from form values", () => {
    const scene = defaultScene();
    scene.obstacles = [
      {
        name: "crate",
        position: { x: 1.5, y: -0.5, z: 0.3 },
        half_extents: { x: 0.3, y: 0.2, z: 0.25 },
        orientation: { w: 1, x: 0, y: 0, z: 0 },
      },
    ];
    const boxes = sceneToPreviewBoxes(scene);
    const obstacle = boxes.find((item) => item.kind === "obstacle" && item.name === "crate");
    expect(obstacle).toBeDefined();
    expect(obstacle?.position).toEqual([1.5, 0.3, 0.5]);
    expect(obstacle?.size).toEqual([0.6, 0.5, 0.4]);
  });

  it("places robot marker at initial height", () => {
    const scene = defaultScene();
    scene.robot_init.position.z = 0.42;
    const marker = sceneToPreviewBoxes(scene).find((item) => item.kind === "robot_marker");
    expect(marker?.position[1]).toBe(0.42);
  });
});
