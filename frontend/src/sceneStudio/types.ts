export type SceneVec3 = { x: number; y: number; z: number };
export type SceneQuat = { w: number; x: number; y: number; z: number };

export const MAX_BOX_OBSTACLES = 8;

export type SceneObstacle = {
  name: string;
  position: SceneVec3;
  half_extents: SceneVec3;
  orientation: SceneQuat;
};

export type TaskScene = {
  ground: { size_x: number; size_y: number; friction: number };
  robot_init: {
    position: SceneVec3;
    orientation: SceneQuat;
    joint_positions: Record<string, number>;
  };
  obstacles: SceneObstacle[];
  target: {
    mode: "position" | "direction";
    position: SceneVec3 | null;
    direction: SceneVec3 | null;
  } | null;
  reset: { fall_height: number; max_episode_steps: number | null };
  physics: { gravity: SceneVec3; timestep: number };
  randomization: {
    friction_range: [number, number] | null;
    gravity_z_range: [number, number] | null;
    robot_xy_range: [number, number] | null;
  };
  actuator_models?: Array<Record<string, unknown>> | null;
  terrain?: Record<string, unknown> | null;
  sensors?: Record<string, unknown> | null;
  collisions?: Record<string, unknown> | null;
  solver?: Record<string, unknown> | null;
  soft_joint_pos_limit_factor?: number | null;
};

export type TaskRevision = {
  task_id: string;
  revision_id: string;
  name: string;
  project_id: string;
  revision_number: number;
  parent_revision_id: string | null;
  control_dt: number;
  decimation: number;
  scene: TaskScene;
  content_sha256: string;
};

export type TaskSummary = {
  task_id: string;
  name: string;
  project_id: string;
  latest_revision_id: string;
  latest_revision_number: number;
  content_sha256: string;
};

export const SCENE_FORM_FIELDS = [
  "ground.friction",
  "ground.size_x",
  "ground.size_y",
  "robot_init.position.x",
  "robot_init.position.y",
  "robot_init.position.z",
  "physics.gravity.z",
  "physics.timestep",
  "obstacle.name",
  "obstacle.position.x",
  "obstacle.position.y",
  "obstacle.position.z",
  "obstacle.half_extents.x",
  "obstacle.half_extents.y",
  "obstacle.half_extents.z",
  "randomization.friction_range.low",
  "randomization.friction_range.high",
] as const;

/** Fields that must never appear on the scene page (ModelRevision-only). */
export const FORBIDDEN_SCENE_FIELDS = ["mass", "damping", "inertia"] as const;

export function defaultScene(): TaskScene {
  return {
    ground: { size_x: 10, size_y: 10, friction: 1.0 },
    robot_init: {
      position: { x: 0, y: 0, z: 0 },
      orientation: { w: 1, x: 0, y: 0, z: 0 },
      joint_positions: {},
    },
    obstacles: [],
    target: null,
    reset: { fall_height: -0.5, max_episode_steps: null },
    physics: { gravity: { x: 0, y: 0, z: -9.81 }, timestep: 0.005 },
    randomization: {
      friction_range: null,
      gravity_z_range: null,
      robot_xy_range: null,
    },
  };
}
