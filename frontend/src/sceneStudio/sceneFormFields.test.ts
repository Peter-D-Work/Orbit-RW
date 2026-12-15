import { describe, expect, it } from "vitest";
import { FORBIDDEN_SCENE_FIELDS, SCENE_FORM_FIELDS } from "./types";

describe("scene form fields", () => {
  it("exposes friction, height, obstacle and gravity controls", () => {
    expect(SCENE_FORM_FIELDS).toContain("ground.friction");
    expect(SCENE_FORM_FIELDS).toContain("robot_init.position.z");
    expect(SCENE_FORM_FIELDS).toContain("obstacle.name");
    expect(SCENE_FORM_FIELDS).toContain("physics.gravity.z");
  });

  it("does not include robot mass or joint damping editors", () => {
    const joined = SCENE_FORM_FIELDS.join(" ").toLowerCase();
    for (const forbidden of FORBIDDEN_SCENE_FIELDS) {
      expect(joined.includes(forbidden)).toBe(false);
    }
  });
});
