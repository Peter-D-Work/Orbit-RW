import { describe, expect, it } from "vitest";
import { defaultScene, FORBIDDEN_SCENE_FIELDS, SCENE_FORM_FIELDS } from "./types";

describe("scene form fields", () => {
  it("exposes friction, independent ground X/Y, height, obstacle and gravity controls", () => {
    expect(SCENE_FORM_FIELDS).toContain("ground.friction");
    expect(SCENE_FORM_FIELDS).toContain("ground.size_x");
    expect(SCENE_FORM_FIELDS).toContain("ground.size_y");
    expect(SCENE_FORM_FIELDS).toContain("robot_init.position.z");
    expect(SCENE_FORM_FIELDS).toContain("obstacle.name");
    expect(SCENE_FORM_FIELDS).toContain("physics.gravity.z");
    expect(defaultScene().ground.friction).toBe(1.0);
  });

  it("does not include robot mass or joint damping editors", () => {
    const joined = SCENE_FORM_FIELDS.join(" ").toLowerCase();
    for (const forbidden of FORBIDDEN_SCENE_FIELDS) {
      expect(joined.includes(forbidden)).toBe(false);
    }
  });
});
