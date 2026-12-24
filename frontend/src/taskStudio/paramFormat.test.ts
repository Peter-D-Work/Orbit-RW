import { describe, expect, it } from "vitest";
import { formatParamValue, parseJsonParam } from "./paramFormat";

function roundTrip(value: unknown): unknown {
  return parseJsonParam(formatParamValue(value, "json"));
}

describe("json component parameters", () => {
  const modes = [
    { name: "stand", weight: 0.5, root_position: { z: 0.4 } },
    { name: "prone", weight: 0.5, joint_position_offset: { hip: 0.2 } },
  ];

  it("always shows json values as JSON", () => {
    expect(formatParamValue(modes, "json")).toBe(JSON.stringify(modes));
    expect(formatParamValue({ x: [-1, 1] }, "json")).toBe('{"x":[-1,1]}');
    expect(formatParamValue([0.3, 0.5], "json")).toBe("[0.3,0.5]");
    expect(formatParamValue(null, "json")).toBe("");
    expect(formatParamValue(undefined, "json")).toBe("");
  });

  it("keeps the legacy comma display for list types and plain values", () => {
    expect(formatParamValue(["a", "b"], "string_list")).toBe("a, b");
    expect(formatParamValue([0, 2], "float_list")).toBe("0, 2");
    expect(formatParamValue(0.5, "float")).toBe("0.5");
    expect(formatParamValue(null, "float")).toBe("");
  });

  it("round trips structured params losslessly", () => {
    expect(roundTrip(modes)).toEqual(modes);
    const range = { x: [-0.5, 0.5], yaw: [0, 1] };
    expect(roundTrip(range)).toEqual(range);
  });

  it("round trips primitive json params: action clip pairs, delay ranges and scalars", () => {
    expect(roundTrip([-0.3, 0.5])).toEqual([-0.3, 0.5]); // joint_position.clip [low, high]
    expect(roundTrip(0.25)).toBe(0.25); // clip scalar symmetric limit
    expect(roundTrip([0, 4])).toEqual([0, 4]); // actuator_dynamics_randomize.delay_steps_range
    const perJoint = { "hip.*": [-0.5, 0.5], knee: [-1, 0] };
    expect(roundTrip(perJoint)).toEqual(perJoint);
  });

  it("does not turn numeric strings into numbers", () => {
    expect(roundTrip("0.3")).toBe("0.3");
    expect(roundTrip(["1", "2"])).toEqual(["1", "2"]);
    expect(parseJsonParam('"0.3"')).toBe("0.3");
  });

  it("parses a hand typed comma pair only when it is valid JSON, otherwise keeps the text", () => {
    expect(parseJsonParam("[0.3, 0.5]")).toEqual([0.3, 0.5]);
    expect(parseJsonParam("0.3, 0.5")).toBe("0.3, 0.5"); // not JSON: kept verbatim so validation rejects it
    expect(parseJsonParam("{oops")).toBe("{oops");
    expect(parseJsonParam("  ")).toBeNull();
  });
});
