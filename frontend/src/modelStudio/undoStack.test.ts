import { describe, expect, it } from "vitest";
import { emptyUndoStack, pushOverride, redo, undo } from "./undoStack";

describe("undoStack", () => {
  it("supports push, undo, and redo of overrides", () => {
    let state = emptyUndoStack();
    state = pushOverride(state, {
      target_type: "body",
      target_name: "link1",
      attribute: "mass",
      value: 0.9,
    });
    state = pushOverride(state, {
      target_type: "joint",
      target_name: "shoulder",
      attribute: "damping",
      value: 0.2,
    });
    expect(state.present).toHaveLength(2);

    state = undo(state);
    expect(state.present).toEqual([
      { target_type: "body", target_name: "link1", attribute: "mass", value: 0.9 },
    ]);

    state = redo(state);
    expect(state.present).toHaveLength(2);
  });
});
