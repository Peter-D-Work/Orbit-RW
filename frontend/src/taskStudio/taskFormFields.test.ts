import { describe, expect, it } from "vitest";
import {
  TASK_FORM_FIELDS,
  TASK_SECTIONS,
  catalogFromStructure,
  componentsFromRevision,
  toApiComponents,
  type TaskRevision,
} from "./types";

const sampleRevision = {
  task_id: "tsk_1",
  revision_id: "trev_1",
  name: "walk",
  project_id: "prj_1",
  revision_number: 1,
  parent_revision_id: null,
  control_dt: 0.02,
  decimation: 4,
  commands: [],
  observations: [],
  actions: [],
  rewards: [
    {
      name: "track",
      component_type: "track_lin_vel_xy",
      params: { body_name: "trunk", std: 0.5 },
      weight: 1.0,
    },
  ],
  terminations: [],
  events: [],
  randomization: [],
  curriculum: [],
  scene: {},
  role_binding: {
    model_revision_id: null,
    base_body: null,
    controlled_joints: [],
    actuators: [],
    contact_bodies: [],
    pose_sensors: [],
    target_sites: [],
  },
  content_sha256: "a".repeat(64),
} satisfies TaskRevision;

describe("task form contracts", () => {
  it("exposes eight MDP sections", () => {
    expect(TASK_SECTIONS).toHaveLength(8);
  });

  it("requires studio form fields for AC coverage", () => {
    expect(TASK_FORM_FIELDS).toContain("rewards.weight");
    expect(TASK_FORM_FIELDS).toContain("model_revision_id");
    expect(TASK_FORM_FIELDS).toContain("component.enabled");
  });

  it("drops disabled components when serializing", () => {
    const rewards = componentsFromRevision(sampleRevision, "rewards");
    rewards[0]!.enabled = false;
    expect(toApiComponents(rewards)).toEqual([]);
  });

  it("keeps enabled reward weights", () => {
    const rewards = componentsFromRevision(sampleRevision, "rewards");
    rewards[0]!.weight = 2.5;
    expect(toApiComponents(rewards)[0]?.weight).toBe(2.5);
  });

  it("maps model structure names for autocomplete catalogs", () => {
    const catalog = catalogFromStructure({
      bodies: [{ name: "trunk" }],
      joints: [{ name: "hip" }],
      sensors: [{ name: "imu" }],
      actuators: [{ name: "hip_motor" }],
      geoms: [{ name: "foot" }],
      sites: [{ name: "toe" }],
    });
    expect(catalog.bodies).toEqual(["trunk"]);
    expect(catalog.joints).toEqual(["hip"]);
    expect(catalog.sites).toEqual(["toe"]);
  });
});
