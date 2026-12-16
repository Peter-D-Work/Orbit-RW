import { describe, expect, it } from "vitest";
import {
  detectExternalRevisionChange,
  formatUnsavedEdit,
  type UnsavedInspectorEdit,
} from "./revisionSync";

describe("Model Studio background revision sync and conflict detection", () => {
  const sampleEdit: UnsavedInspectorEdit = {
    target_type: "joint",
    target_name: "hip",
    attribute: "damping",
    currentValue: 0.5,
    draftValue: "0.9",
  };

  it("reloads automatically when an external revision arrives with no unsaved inspector input", () => {
    const decision = detectExternalRevisionChange({
      currentRevisionId: "mrev_1",
      knownRevisionIds: new Set(["mrev_1"]),
      incomingRevisionId: "mrev_2",
      incomingRevisionNumber: 2,
      actor: "mcp",
      action: "update_model_parameters",
      localSubmitting: false,
      unsavedEdits: [],
    });

    expect(decision).toEqual({ kind: "reload", revisionId: "mrev_2" });
  });

  it("surfaces a conflict without overwriting when unsaved inspector input is present", () => {
    const decision = detectExternalRevisionChange({
      currentRevisionId: "mrev_1",
      knownRevisionIds: new Set(["mrev_1"]),
      incomingRevisionId: "mrev_2",
      incomingRevisionNumber: 2,
      actor: "mcp",
      action: "update_model_parameters",
      localSubmitting: false,
      unsavedEdits: [sampleEdit],
    });

    expect(decision.kind).toBe("conflict");
    if (decision.kind === "conflict") {
      expect(decision.conflict.latestRevisionId).toBe("mrev_2");
      expect(decision.conflict.latestRevisionNumber).toBe(2);
      expect(decision.conflict.actor).toBe("mcp");
      expect(decision.conflict.unsavedEdits).toEqual([sampleEdit]);
    }
  });

  it("ignores known revisions, current revision, or local submissions", () => {
    expect(
      detectExternalRevisionChange({
        currentRevisionId: "mrev_1",
        knownRevisionIds: new Set(["mrev_1"]),
        incomingRevisionId: "mrev_1",
        localSubmitting: false,
        unsavedEdits: [sampleEdit],
      }),
    ).toEqual({ kind: "ignore" });

    expect(
      detectExternalRevisionChange({
        currentRevisionId: "mrev_1",
        knownRevisionIds: new Set(["mrev_1", "mrev_2"]),
        incomingRevisionId: "mrev_2",
        localSubmitting: false,
        unsavedEdits: [sampleEdit],
      }),
    ).toEqual({ kind: "ignore" });

    expect(
      detectExternalRevisionChange({
        currentRevisionId: "mrev_1",
        knownRevisionIds: new Set(["mrev_1"]),
        incomingRevisionId: "mrev_3",
        localSubmitting: true,
        unsavedEdits: [sampleEdit],
      }),
    ).toEqual({ kind: "ignore" });
  });

  it("formats unsaved inspector edits readably", () => {
    expect(formatUnsavedEdit(sampleEdit)).toBe("joint.hip.damping: 0.5 → 0.9");
  });
});
