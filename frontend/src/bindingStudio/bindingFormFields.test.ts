import { describe, expect, it } from "vitest";
import { BINDING_FORM_FIELDS, bindingFromApi, emptyBinding } from "./types";

describe("binding form fields", () => {
  it("exposes role slots and status", () => {
    expect(BINDING_FORM_FIELDS).toContain("base_body");
    expect(BINDING_FORM_FIELDS).toContain("controlled_joints");
    expect(BINDING_FORM_FIELDS).toContain("binding.status");
  });

  it("normalizes partial API payloads", () => {
    expect(bindingFromApi(undefined)).toEqual(emptyBinding());
    expect(
      bindingFromApi({
        base_body: "base",
        controlled_joints: ["shoulder"],
      }),
    ).toEqual({
      ...emptyBinding(),
      base_body: "base",
      controlled_joints: ["shoulder"],
    });
  });
});
