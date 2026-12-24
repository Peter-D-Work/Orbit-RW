import { describe, expect, it } from "vitest";
import { formatParamValue, parseJsonParam } from "./paramFormat";

describe("json component parameters", () => {
  const modes = [
    { name: "stand", weight: 0.5, root_position: { z: 0.4 } },
    { name: "prone", weight: 0.5, joint_position_offset: { hip: 0.2 } },
  ];

  it("shows structured values as JSON and keeps legacy list display", () => {
    expect(formatParamValue(modes, "json")).toBe(JSON.stringify(modes));
    expect(formatParamValue({ x: [-1, 1] }, "json")).toBe('{"x":[-1,1]}');
    expect(formatParamValue([0, 2], "json")).toBe("0, 2");
    expect(formatParamValue(["a", "b"], "string_list")).toBe("a, b");
    expect(formatParamValue(null, "json")).toBe("");
    expect(formatParamValue(0.5, "float")).toBe("0.5");
  });

  it("round trips structured params losslessly through edit text", () => {
    expect(parseJsonParam(formatParamValue(modes, "json"))).toEqual(modes);
    const range = { x: [-0.5, 0.5], yaw: [0, 1] };
    expect(parseJsonParam(formatParamValue(range, "json"))).toEqual(range);
  });

  it("keeps invalid text so backend validation can reject it", () => {
    expect(parseJsonParam("{oops")).toBe("{oops");
    expect(parseJsonParam("  ")).toBe("");
    expect(parseJsonParam("[0, 2]")).toEqual([0, 2]);
  });
});
