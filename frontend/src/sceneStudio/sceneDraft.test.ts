import { describe, expect, it } from "vitest";
import {
  addObstacleDraft,
  DEFAULT_OBSTACLE_ORIENTATION,
  draftFromScene,
  hasUnsupportedStaticFriction,
  previewSceneFromDraft,
  removeObstacleDraft,
  sceneFromDraft,
  validateSceneDraft,
} from "./sceneDraft";
import { defaultScene, MAX_BOX_OBSTACLES, type TaskScene } from "./types";

function richRoughScene(): TaskScene {
  return {
    ground: { size_x: 16, size_y: 12, friction: 1.0 },
    robot_init: {
      position: { x: 0.25, y: -0.4, z: 0.38 },
      orientation: { w: 0.9659258, x: 0, y: 0, z: 0.258819 },
      joint_positions: { fl_hip: 0.1, fr_hip: -0.1, rl_knee: 0.45 },
    },
    obstacles: [
      {
        name: "step_1",
        position: { x: 1.0, y: 0.0, z: 0.05 },
        half_extents: { x: 0.3, y: 0.6, z: 0.05 },
        orientation: { w: 0.9238795, x: 0.0, y: 0.0, z: 0.3826834 },
      },
      {
        name: "ramp_2",
        position: { x: 2.2, y: -0.5, z: 0.08 },
        half_extents: { x: 0.4, y: 0.5, z: 0.08 },
        orientation: { w: 0.9807853, x: 0.1950903, y: 0.0, z: 0.0 },
      },
      {
        name: "block_3",
        position: { x: 3.5, y: 0.4, z: 0.12 },
        half_extents: { x: 0.25, y: 0.25, z: 0.12 },
        orientation: { w: 0.7071068, x: 0.0, y: 0.7071068, z: 0.0 },
      },
      {
        name: "beam_4",
        position: { x: 4.8, y: -0.2, z: 0.06 },
        half_extents: { x: 0.5, y: 0.15, z: 0.06 },
        orientation: { w: 0.8660254, x: 0.0, y: 0.0, z: -0.5 },
      },
      {
        name: "platform_5",
        position: { x: 6.0, y: 0.3, z: 0.15 },
        half_extents: { x: 0.6, y: 0.6, z: 0.15 },
        orientation: { w: 0.5, x: 0.5, y: 0.5, z: 0.5 },
      },
    ],
    target: {
      mode: "position",
      position: { x: 8.5, y: 1.2, z: 0.4 },
      direction: null,
    },
    reset: {
      fall_height: 0.12,
      max_episode_steps: 1000,
    },
    physics: {
      gravity: { x: 0.05, y: -0.02, z: -9.81 },
      timestep: 0.004,
    },
    randomization: {
      friction_range: [0.6, 1.3],
      gravity_z_range: [-10.2, -9.4],
      robot_xy_range: [-0.3, 0.3],
    },
  };
}

describe("sceneDraft lossless round-trip and validation", () => {
  it("defaults ground.friction to 1.0 to match backend and mjlab 1.3.0", () => {
    expect(defaultScene().ground.friction).toBe(1.0);
  });

  it("round-trips 5 rotated obstacles, 16x12 ground, target, reset, and randomization losslessly", () => {
    const original = richRoughScene();
    const draft = draftFromScene(original);
    const rebuilt = sceneFromDraft(original, draft);

    expect(rebuilt).toEqual(original);
    expect(rebuilt.obstacles).toHaveLength(5);
    expect(rebuilt.ground).toEqual({ size_x: 16, size_y: 12, friction: 1.0 });
    expect(rebuilt.target).toEqual(original.target);
    expect(rebuilt.randomization).toEqual(original.randomization);
    expect(rebuilt.robot_init).toEqual(original.robot_init);
    expect(rebuilt.reset).toEqual(original.reset);
  });

  it("preserves all 5 obstacles, rotations, ground size_x/size_y, and unedited fields when only timestep changes", () => {
    const original = richRoughScene();
    const draft = { ...draftFromScene(original), timestep: "0.002" };
    const rebuilt = sceneFromDraft(original, draft);

    expect(rebuilt.physics.timestep).toBe(0.002);
    expect(rebuilt.physics.gravity).toEqual(original.physics.gravity);
    expect(rebuilt.ground).toEqual({ size_x: 16, size_y: 12, friction: 1.0 });
    expect(rebuilt.obstacles).toEqual(original.obstacles);
    expect(rebuilt.robot_init).toEqual(original.robot_init);
    expect(rebuilt.target).toEqual(original.target);
    expect(rebuilt.reset).toEqual(original.reset);
    expect(rebuilt.randomization).toEqual(original.randomization);
  });

  it("preserves the other 4 obstacles and all 5 rotations when editing the 3rd obstacle position", () => {
    const original = richRoughScene();
    const draft = draftFromScene(original);
    draft.obstacles[2] = {
      ...draft.obstacles[2],
      position: { x: "3.9", y: "0.8", z: "0.2" },
    };

    const rebuilt = sceneFromDraft(original, draft);
    expect(rebuilt.obstacles).toHaveLength(5);
    expect(rebuilt.obstacles[2].position).toEqual({ x: 3.9, y: 0.8, z: 0.2 });
    expect(rebuilt.obstacles[2].orientation).toEqual(original.obstacles[2].orientation);
    expect(rebuilt.obstacles[0]).toEqual(original.obstacles[0]);
    expect(rebuilt.obstacles[1]).toEqual(original.obstacles[1]);
    expect(rebuilt.obstacles[3]).toEqual(original.obstacles[3]);
    expect(rebuilt.obstacles[4]).toEqual(original.obstacles[4]);
  });

  it("updates ground.size_x and ground.size_y independently", () => {
    const original = richRoughScene();
    const draft = {
      ...draftFromScene(original),
      groundSizeX: "20",
      groundSizeY: "9.5",
    };
    const rebuilt = sceneFromDraft(original, draft);
    expect(rebuilt.ground.size_x).toBe(20);
    expect(rebuilt.ground.size_y).toBe(9.5);
  });

  it("supports adding obstacles up to MAX_BOX_OBSTACLES with unique names and identity quaternion, and removing cleanly", () => {
    const original = richRoughScene();
    let draft = draftFromScene(original);
    expect(draft.obstacles).toHaveLength(5);

    for (let i = 0; i < 6; i += 1) {
      draft = addObstacleDraft(draft);
    }
    expect(draft.obstacles).toHaveLength(MAX_BOX_OBSTACLES);
    const rebuilt = sceneFromDraft(original, draft);
    expect(rebuilt.obstacles).toHaveLength(MAX_BOX_OBSTACLES);
    expect(rebuilt.obstacles[5].orientation).toEqual(DEFAULT_OBSTACLE_ORIENTATION);
    expect(rebuilt.obstacles[0].orientation).toEqual(original.obstacles[0].orientation);

    const afterRemove = removeObstacleDraft(draft, 1);
    const rebuiltAfterRemove = sceneFromDraft(original, afterRemove);
    expect(rebuiltAfterRemove.obstacles).toHaveLength(MAX_BOX_OBSTACLES - 1);
    expect(rebuiltAfterRemove.obstacles[0]).toEqual(original.obstacles[0]);
    expect(rebuiltAfterRemove.obstacles[1]).toEqual(original.obstacles[2]);
  });

  it("detects non-1.0 static ground friction for mjlab_warp capability warning", () => {
    expect(hasUnsupportedStaticFriction("1")).toBe(false);
    expect(hasUnsupportedStaticFriction("1.0")).toBe(false);
    expect(hasUnsupportedStaticFriction("0.8")).toBe(true);
    expect(hasUnsupportedStaticFriction("1.25")).toBe(true);
    expect(hasUnsupportedStaticFriction("")).toBe(false);
    expect(hasUnsupportedStaticFriction("NaN")).toBe(false);
  });

  it("rejects NaN, non-finite, empty, and out-of-range inputs before submission", () => {
    const base = defaultScene();
    const valid = draftFromScene(base);

    expect(validateSceneDraft(valid)).toBeNull();

    const invalidCases = [
      { ...valid, friction: "NaN" },
      { ...valid, friction: "" },
      { ...valid, friction: "-0.1" },
      { ...valid, groundSizeX: "Infinity" },
      { ...valid, groundSizeY: "0" },
      { ...valid, robotHeight: "abc" },
      { ...valid, gravityZ: "-Infinity" },
      { ...valid, timestep: "0" },
      { ...valid, frictionLow: "0.5", frictionHigh: "" },
      { ...valid, frictionLow: "1.2", frictionHigh: "0.8" },
      {
        ...addObstacleDraft(valid),
        obstacles: [
          {
            ...addObstacleDraft(valid).obstacles[0],
            position: { x: "NaN", y: "0", z: "0.25" },
          },
        ],
      },
      {
        ...addObstacleDraft(valid),
        obstacles: [
          {
            ...addObstacleDraft(valid).obstacles[0],
            half_extents: { x: "0", y: "0.25", z: "0.25" },
          },
        ],
      },
      {
        ...addObstacleDraft(valid),
        obstacles: [
          { ...addObstacleDraft(valid).obstacles[0], name: "dup" },
          { ...addObstacleDraft(valid).obstacles[0], name: "dup" },
        ],
      },
    ];

    for (const draftCase of invalidCases) {
      expect(validateSceneDraft(draftCase)).not.toBeNull();
      expect(() => sceneFromDraft(base, draftCase)).toThrow();
    }
  });

  it("keeps live preview finite when inputs are temporarily blank during editing", () => {
    const base = richRoughScene();
    const partial = {
      ...draftFromScene(base),
      groundSizeX: "",
      groundSizeY: "NaN",
      robotHeight: "",
    };
    const preview = previewSceneFromDraft(base, partial);
    expect(preview.ground.size_x).toBe(base.ground.size_x);
    expect(preview.ground.size_y).toBe(base.ground.size_y);
    expect(preview.robot_init.position.z).toBe(base.robot_init.position.z);
    expect(preview.obstacles).toHaveLength(5);
  });

  it("losslessly preserves actuator_models across scene edits", () => {
    const actuatorModels = [
      {
        name: "leg_servos",
        target_names_expr: ["hip", "knee"],
        kind: "parametric_servo",
        stiffness: 25.0,
        damping: 1.0,
        effort_limit: 8.0,
        nominal_voltage: 12.0,
        voltage_sag_resistance: 0.25,
        delay_steps: 3,
        torque_speed_curve: [
          [0.0, 8.0],
          [8.0, 0.0],
        ],
      },
    ];
    const base: TaskScene = {
      ...richRoughScene(),
      actuator_models: actuatorModels,
    };
    const editedDraft = {
      ...draftFromScene(base),
      robotHeight: "0.45",
    };
    const saved = sceneFromDraft(base, editedDraft);
    expect(saved.robot_init.position.z).toBe(0.45);
    expect(saved.actuator_models).toEqual(actuatorModels);
    expect(saved.actuator_models).not.toBe(actuatorModels);

    const preview = previewSceneFromDraft(base, editedDraft);
    expect(preview.actuator_models).toEqual(actuatorModels);
  });

  it("losslessly preserves terrain across scene edits", () => {
    const terrain = {
      kind: "hf_pyramid_sloped",
      size_x: 4.0,
      size_y: 4.0,
      num_rows: 2,
      num_cols: 2,
      border_width: 0.2,
      horizontal_scale: 0.1,
      vertical_scale: 0.005,
      platform_width: 1.0,
      slope_range: [0.05, 0.25],
      difficulty_range: [0.5, 0.5],
      seed: 7,
    };
    const base: TaskScene = { ...richRoughScene(), terrain };
    const editedDraft = {
      ...draftFromScene(base),
      robotHeight: "0.45",
    };
    const saved = sceneFromDraft(base, editedDraft);
    expect(saved.robot_init.position.z).toBe(0.45);
    expect(saved.terrain).toEqual(terrain);
    expect(saved.terrain).not.toBe(terrain);

    const preview = previewSceneFromDraft(base, editedDraft);
    expect(preview.terrain).toEqual(terrain);
  });

  it("does not introduce a terrain key for legacy scenes", () => {
    const base = richRoughScene();
    expect("terrain" in sceneFromDraft(base, draftFromScene(base))).toBe(false);
    expect("terrain" in previewSceneFromDraft(base, draftFromScene(base))).toBe(false);
  });

  it("losslessly preserves nested backlash config in actuator_models across scene edits", () => {
    const backlash = {
      mode: "deadband_hysteresis",
      half_gap_rad: 0.02,
      half_gap_range: [0.0, 0.05],
      half_gap_by_joint: { hip: 0.01, knee: 0.03 },
    };
    const actuatorModels = [
      {
        name: "leg_servos",
        target_names_expr: ["hip", "knee"],
        kind: "parametric_servo",
        stiffness: 25.0,
        damping: 1.0,
        effort_limit: 8.0,
        delay_steps: 2,
        backlash,
      },
    ];
    const base: TaskScene = {
      ...richRoughScene(),
      actuator_models: actuatorModels,
    };
    const editedDraft = {
      ...draftFromScene(base),
      friction: "0.75",
    };
    const saved = sceneFromDraft(base, editedDraft);
    expect(saved.ground.friction).toBe(0.75);
    expect(saved.actuator_models).toEqual(actuatorModels);
    expect(saved.actuator_models?.[0]?.backlash).toEqual(backlash);
    expect(saved.actuator_models?.[0]?.backlash).not.toBe(backlash);

    const preview = previewSceneFromDraft(base, editedDraft);
    expect(preview.actuator_models?.[0]?.backlash).toEqual(backlash);
    expect(preview.actuator_models?.[0]?.backlash).not.toBe(backlash);
  });
});
