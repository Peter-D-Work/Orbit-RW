import type { TaskScene } from "./types";

export type PreviewBox = {
  kind: "ground" | "obstacle" | "robot_marker";
  name: string;
  position: [number, number, number];
  size: [number, number, number];
  color: number;
};

/** Map form scene values to preview primitives (MuJoCo Z-up → Three Y-up). */
export function sceneToPreviewBoxes(scene: TaskScene): PreviewBox[] {
  const groundThickness = 0.02;
  const boxes: PreviewBox[] = [
    {
      kind: "ground",
      name: "ground",
      // Ground half-extents size_x/size_y on the XY plane (MuJoCo); thickness along up.
      position: [0, -groundThickness / 2, 0],
      size: [scene.ground.size_x * 2, groundThickness, scene.ground.size_y * 2],
      color: 0x3a3f4b,
    },
  ];

  for (const obstacle of scene.obstacles) {
    boxes.push({
      kind: "obstacle",
      name: obstacle.name,
      position: [obstacle.position.x, obstacle.position.z, -obstacle.position.y],
      size: [
        obstacle.half_extents.x * 2,
        obstacle.half_extents.z * 2,
        obstacle.half_extents.y * 2,
      ],
      color: 0xc0ef00,
    });
  }

  boxes.push({
    kind: "robot_marker",
    name: "robot_init",
    position: [
      scene.robot_init.position.x,
      scene.robot_init.position.z,
      -scene.robot_init.position.y,
    ],
    size: [0.12, 0.12, 0.12],
    color: 0x5ab4ee,
  });

  return boxes;
}
