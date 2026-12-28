import type { Message } from "../i18n";
import {
  MAX_BOX_OBSTACLES,
  type SceneObstacle,
  type SceneQuat,
  type SceneVec3,
  type TaskScene,
} from "./types";

export const DEFAULT_OBSTACLE_ORIENTATION: SceneQuat = { w: 1, x: 0, y: 0, z: 0 };
export const MJLAB_STATIC_GROUND_FRICTION = 1.0;

const QUAT_NORM_SQ_MIN = 1e-12;
const FRICTION_EPS = 1e-9;

export type Vec3Draft = { x: string; y: string; z: string };

export type ObstacleDraft = {
  name: string;
  position: Vec3Draft;
  half_extents: Vec3Draft;
  orientation: SceneQuat;
};

export type SceneDraft = {
  friction: string;
  groundSizeX: string;
  groundSizeY: string;
  robotHeight: string;
  gravityZ: string;
  timestep: string;
  obstacles: ObstacleDraft[];
  frictionLow: string;
  frictionHigh: string;
};

export type SceneDraftValidationError = {
  field: string;
  key: Message;
  args?: Array<string | number>;
  /** Optional message key to localize the first arg (e.g. a field label). */
  fieldLabelKey?: Message;
};

export function parseFiniteNumber(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === "") return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

export function isIdentityQuaternion(q: SceneQuat): boolean {
  const tol = 1e-6;
  return (
    (Math.abs(q.w - 1) <= tol || Math.abs(q.w + 1) <= tol) &&
    Math.abs(q.x) <= tol &&
    Math.abs(q.y) <= tol &&
    Math.abs(q.z) <= tol
  );
}

export function isValidQuaternion(q: SceneQuat): boolean {
  if (
    !Number.isFinite(q.w) ||
    !Number.isFinite(q.x) ||
    !Number.isFinite(q.y) ||
    !Number.isFinite(q.z)
  ) {
    return false;
  }
  const normSq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
  return Number.isFinite(normSq) && normSq > QUAT_NORM_SQ_MIN;
}

export function hasUnsupportedStaticFriction(frictionRaw: string): boolean {
  const value = parseFiniteNumber(frictionRaw);
  return value !== null && Math.abs(value - MJLAB_STATIC_GROUND_FRICTION) > FRICTION_EPS;
}

export function draftFromScene(scene: TaskScene): SceneDraft {
  return {
    friction: String(scene.ground.friction),
    groundSizeX: String(scene.ground.size_x),
    groundSizeY: String(scene.ground.size_y),
    robotHeight: String(scene.robot_init.position.z),
    gravityZ: String(scene.physics.gravity.z),
    timestep: String(scene.physics.timestep),
    obstacles: scene.obstacles.map((obstacle) => ({
      name: obstacle.name,
      position: {
        x: String(obstacle.position.x),
        y: String(obstacle.position.y),
        z: String(obstacle.position.z),
      },
      half_extents: {
        x: String(obstacle.half_extents.x),
        y: String(obstacle.half_extents.y),
        z: String(obstacle.half_extents.z),
      },
      orientation: { ...obstacle.orientation },
    })),
    frictionLow: scene.randomization.friction_range
      ? String(scene.randomization.friction_range[0])
      : "",
    frictionHigh: scene.randomization.friction_range
      ? String(scene.randomization.friction_range[1])
      : "",
  };
}

export function createObstacleDraft(existing: readonly ObstacleDraft[]): ObstacleDraft {
  const used = new Set(existing.map((item) => item.name.trim()));
  let name = "crate";
  if (used.has(name)) {
    let index = 2;
    while (used.has(`obstacle_${index}`)) {
      index += 1;
    }
    name = `obstacle_${index}`;
  }
  return {
    name,
    position: { x: "1", y: "0", z: "0.25" },
    half_extents: { x: "0.25", y: "0.25", z: "0.25" },
    orientation: { ...DEFAULT_OBSTACLE_ORIENTATION },
  };
}

export function addObstacleDraft(draft: SceneDraft): SceneDraft {
  if (draft.obstacles.length >= MAX_BOX_OBSTACLES) {
    return draft;
  }
  return {
    ...draft,
    obstacles: [...draft.obstacles, createObstacleDraft(draft.obstacles)],
  };
}

export function removeObstacleDraft(draft: SceneDraft, index: number): SceneDraft {
  if (index < 0 || index >= draft.obstacles.length) {
    return draft;
  }
  return {
    ...draft,
    obstacles: draft.obstacles.filter((_, itemIndex) => itemIndex !== index),
  };
}

export function validateSceneDraft(draft: SceneDraft): SceneDraftValidationError | null {
  const friction = parseFiniteNumber(draft.friction);
  if (friction === null || friction < 0) {
    return {
      field: "ground.friction",
      key: "{0} must be a finite number >= 0.",
      fieldLabelKey: "Ground friction",
    };
  }

  const sizeX = parseFiniteNumber(draft.groundSizeX);
  if (sizeX === null || sizeX <= 0) {
    return {
      field: "ground.size_x",
      key: "{0} must be a finite number greater than 0.",
      fieldLabelKey: "Ground half-extent X",
    };
  }

  const sizeY = parseFiniteNumber(draft.groundSizeY);
  if (sizeY === null || sizeY <= 0) {
    return {
      field: "ground.size_y",
      key: "{0} must be a finite number greater than 0.",
      fieldLabelKey: "Ground half-extent Y",
    };
  }

  if (parseFiniteNumber(draft.robotHeight) === null) {
    return {
      field: "robot_init.position.z",
      key: "{0} must be a finite number.",
      fieldLabelKey: "Initial height (z)",
    };
  }

  if (parseFiniteNumber(draft.gravityZ) === null) {
    return {
      field: "physics.gravity.z",
      key: "{0} must be a finite number.",
      fieldLabelKey: "Gravity z",
    };
  }

  const timestep = parseFiniteNumber(draft.timestep);
  if (timestep === null || timestep <= 0) {
    return {
      field: "physics.timestep",
      key: "{0} must be a finite number greater than 0.",
      fieldLabelKey: "Physics timestep",
    };
  }

  if (draft.obstacles.length > MAX_BOX_OBSTACLES) {
    return {
      field: "obstacles",
      key: "At most {0} box obstacles are allowed.",
      args: [MAX_BOX_OBSTACLES],
    };
  }

  const seenNames = new Set<string>();
  for (let index = 0; index < draft.obstacles.length; index += 1) {
    const obstacle = draft.obstacles[index];
    const displayIndex = index + 1;
    const trimmedName = obstacle.name.trim();
    if (trimmedName.length === 0 || trimmedName.length > 64) {
      return {
        field: `obstacles.${index}.name`,
        key: "Obstacle {0} name is required (1–64 characters).",
        args: [displayIndex],
      };
    }
    if (seenNames.has(trimmedName)) {
      return {
        field: `obstacles.${index}.name`,
        key: "Duplicate obstacle name: {0}.",
        args: [trimmedName],
      };
    }
    seenNames.add(trimmedName);

    for (const axis of ["x", "y", "z"] as const) {
      if (parseFiniteNumber(obstacle.position[axis]) === null) {
        return {
          field: `obstacles.${index}.position.${axis}`,
          key: "{0} must be a finite number.",
          args: [`${trimmedName}.position.${axis}`],
        };
      }
    }

    for (const axis of ["x", "y", "z"] as const) {
      const extent = parseFiniteNumber(obstacle.half_extents[axis]);
      if (extent === null || extent <= 0) {
        return {
          field: `obstacles.${index}.half_extents.${axis}`,
          key: "{0} must be a finite number greater than 0.",
          args: [`${trimmedName}.half_extents.${axis}`],
        };
      }
    }

    if (!isValidQuaternion(obstacle.orientation)) {
      return {
        field: `obstacles.${index}.orientation`,
        key: "Obstacle {0} orientation must be a finite non-zero quaternion.",
        args: [displayIndex],
      };
    }
  }

  const lowTrimmed = draft.frictionLow.trim();
  const highTrimmed = draft.frictionHigh.trim();
  if (lowTrimmed !== "" || highTrimmed !== "") {
    if (lowTrimmed === "" || highTrimmed === "") {
      return {
        field: "randomization.friction_range",
        key: "Both friction range bounds are required.",
      };
    }
    const low = parseFiniteNumber(lowTrimmed);
    if (low === null || low < 0) {
      return {
        field: "randomization.friction_range.low",
        key: "{0} must be a finite number >= 0.",
        fieldLabelKey: "Friction low",
      };
    }
    const high = parseFiniteNumber(highTrimmed);
    if (high === null || high < 0) {
      return {
        field: "randomization.friction_range.high",
        key: "{0} must be a finite number >= 0.",
        fieldLabelKey: "Friction high",
      };
    }
    if (low > high) {
      return {
        field: "randomization.friction_range",
        key: "Friction range low must be <= high.",
      };
    }
  }

  return null;
}

function cloneTarget(target: TaskScene["target"]): TaskScene["target"] {
  if (!target) return null;
  return {
    mode: target.mode,
    position: target.position ? { ...target.position } : null,
    direction: target.direction ? { ...target.direction } : null,
  };
}

function cloneRange(range: [number, number] | null): [number, number] | null {
  return range ? [range[0], range[1]] : null;
}

function cloneActuatorModels(
  models: TaskScene["actuator_models"],
): TaskScene["actuator_models"] {
  if (models === undefined) return undefined;
  if (models === null) return null;
  return JSON.parse(JSON.stringify(models)) as Array<Record<string, unknown>>;
}

function cloneTerrain(terrain: TaskScene["terrain"]): TaskScene["terrain"] {
  if (terrain === undefined) return undefined;
  if (terrain === null) return null;
  return JSON.parse(JSON.stringify(terrain)) as Record<string, unknown>;
}

// Scene sections the form does not edit; carried over unchanged (absent stays absent).
function foundationSections(base: TaskScene): Partial<TaskScene> {
  const { sensors, collisions, solver, soft_joint_pos_limit_factor } = base;
  return JSON.parse(
    JSON.stringify({ sensors, collisions, solver, soft_joint_pos_limit_factor }),
  ) as Partial<TaskScene>;
}

function parseVec3(draft: Vec3Draft): SceneVec3 {
  return {
    x: parseFiniteNumber(draft.x)!,
    y: parseFiniteNumber(draft.y)!,
    z: parseFiniteNumber(draft.z)!,
  };
}

function safeVec3(draft: Vec3Draft, fallback: SceneVec3, positive = false): SceneVec3 {
  const resolve = (raw: string, fb: number) => {
    const parsed = parseFiniteNumber(raw);
    if (parsed === null) return fb;
    if (positive && parsed <= 0) return fb;
    return parsed;
  };
  return {
    x: resolve(draft.x, fallback.x),
    y: resolve(draft.y, fallback.y),
    z: resolve(draft.z, fallback.z),
  };
}

/**
 * Losslessly merge editable draft fields onto `base`, preserving all unedited
 * TaskScene fields (obstacle orientations, robot_init x/y/orientation/joints,
 * target, reset, gravity x/y, gravity_z_range, robot_xy_range).
 * Throws if the draft contains NaN, non-finite, or otherwise invalid values.
 */
export function sceneFromDraft(base: TaskScene, draft: SceneDraft): TaskScene {
  const invalid = validateSceneDraft(draft);
  if (invalid) {
    throw new Error(`Invalid scene draft (${invalid.field}): ${invalid.key}`);
  }

  const friction = parseFiniteNumber(draft.friction)!;
  const sizeX = parseFiniteNumber(draft.groundSizeX)!;
  const sizeY = parseFiniteNumber(draft.groundSizeY)!;
  const robotHeight = parseFiniteNumber(draft.robotHeight)!;
  const gravityZ = parseFiniteNumber(draft.gravityZ)!;
  const timestep = parseFiniteNumber(draft.timestep)!;

  const lowTrimmed = draft.frictionLow.trim();
  const highTrimmed = draft.frictionHigh.trim();
  const frictionRange: [number, number] | null =
    lowTrimmed !== "" && highTrimmed !== ""
      ? [parseFiniteNumber(lowTrimmed)!, parseFiniteNumber(highTrimmed)!]
      : null;

  const obstacles: SceneObstacle[] = draft.obstacles.map((obstacle) => ({
    name: obstacle.name.trim(),
    position: parseVec3(obstacle.position),
    half_extents: parseVec3(obstacle.half_extents),
    orientation: { ...obstacle.orientation },
  }));

  return {
    ground: {
      size_x: sizeX,
      size_y: sizeY,
      friction,
    },
    robot_init: {
      position: {
        x: base.robot_init.position.x,
        y: base.robot_init.position.y,
        z: robotHeight,
      },
      orientation: { ...base.robot_init.orientation },
      joint_positions: { ...base.robot_init.joint_positions },
    },
    obstacles,
    target: cloneTarget(base.target),
    reset: { ...base.reset },
    physics: {
      gravity: {
        x: base.physics.gravity.x,
        y: base.physics.gravity.y,
        z: gravityZ,
      },
      timestep,
    },
    randomization: {
      friction_range: frictionRange,
      gravity_z_range: cloneRange(base.randomization.gravity_z_range),
      robot_xy_range: cloneRange(base.randomization.robot_xy_range),
    },
    ...(base.actuator_models !== undefined
      ? { actuator_models: cloneActuatorModels(base.actuator_models) }
      : {}),
    ...(base.terrain !== undefined ? { terrain: cloneTerrain(base.terrain) } : {}),
    ...foundationSections(base),
  };
}

/**
 * Tolerant scene projection for live 3D preview while the user is actively typing
 * (falls back to `base` / safe positive defaults if an input is temporarily empty).
 */
export function previewSceneFromDraft(base: TaskScene, draft: SceneDraft): TaskScene {
  const parsedSizeX = parseFiniteNumber(draft.groundSizeX);
  const parsedSizeY = parseFiniteNumber(draft.groundSizeY);
  const parsedFriction = parseFiniteNumber(draft.friction);
  const parsedRobotZ = parseFiniteNumber(draft.robotHeight);
  const parsedGravityZ = parseFiniteNumber(draft.gravityZ);
  const parsedTimestep = parseFiniteNumber(draft.timestep);

  const defaultPos: SceneVec3 = { x: 1, y: 0, z: 0.25 };
  const defaultExt: SceneVec3 = { x: 0.25, y: 0.25, z: 0.25 };

  const obstacles: SceneObstacle[] = draft.obstacles.map((obstacle, index) => {
    const baseObstacle = base.obstacles[index];
    return {
      name: obstacle.name.trim() || `obstacle_${index + 1}`,
      position: safeVec3(obstacle.position, baseObstacle?.position ?? defaultPos, false),
      half_extents: safeVec3(obstacle.half_extents, baseObstacle?.half_extents ?? defaultExt, true),
      orientation: { ...obstacle.orientation },
    };
  });

  return {
    ground: {
      size_x: parsedSizeX !== null && parsedSizeX > 0 ? parsedSizeX : base.ground.size_x,
      size_y: parsedSizeY !== null && parsedSizeY > 0 ? parsedSizeY : base.ground.size_y,
      friction:
        parsedFriction !== null && parsedFriction >= 0 ? parsedFriction : base.ground.friction,
    },
    robot_init: {
      position: {
        x: base.robot_init.position.x,
        y: base.robot_init.position.y,
        z: parsedRobotZ !== null ? parsedRobotZ : base.robot_init.position.z,
      },
      orientation: { ...base.robot_init.orientation },
      joint_positions: { ...base.robot_init.joint_positions },
    },
    obstacles,
    target: cloneTarget(base.target),
    reset: { ...base.reset },
    physics: {
      gravity: {
        x: base.physics.gravity.x,
        y: base.physics.gravity.y,
        z: parsedGravityZ !== null ? parsedGravityZ : base.physics.gravity.z,
      },
      timestep: parsedTimestep !== null && parsedTimestep > 0 ? parsedTimestep : base.physics.timestep,
    },
    randomization: {
      friction_range: cloneRange(base.randomization.friction_range),
      gravity_z_range: cloneRange(base.randomization.gravity_z_range),
      robot_xy_range: cloneRange(base.randomization.robot_xy_range),
    },
    ...(base.actuator_models !== undefined
      ? { actuator_models: cloneActuatorModels(base.actuator_models) }
      : {}),
    ...(base.terrain !== undefined ? { terrain: cloneTerrain(base.terrain) } : {}),
    ...foundationSections(base),
  };
}
