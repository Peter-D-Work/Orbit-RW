import type { OverrideDraft } from "./undoStack";

export type UnsavedInspectorEdit = {
  target_type: OverrideDraft["target_type"];
  target_name: string;
  attribute: string;
  currentValue: number;
  draftValue: string;
};

export type RevisionConflict = {
  latestRevisionId: string;
  latestRevisionNumber: number | null;
  actor: string | null;
  action: string | null;
  unsavedEdits: UnsavedInspectorEdit[];
};

export type RevisionSyncDecision =
  | { kind: "ignore" }
  | { kind: "reload"; revisionId: string }
  | { kind: "conflict"; conflict: RevisionConflict };

export function detectExternalRevisionChange(params: {
  currentRevisionId: string;
  knownRevisionIds: ReadonlySet<string>;
  incomingRevisionId: string;
  incomingRevisionNumber?: number | null;
  actor?: string | null;
  action?: string | null;
  localSubmitting: boolean;
  unsavedEdits: UnsavedInspectorEdit[];
}): RevisionSyncDecision {
  const {
    currentRevisionId,
    knownRevisionIds,
    incomingRevisionId,
    incomingRevisionNumber = null,
    actor = null,
    action = null,
    localSubmitting,
    unsavedEdits,
  } = params;

  if (!incomingRevisionId || localSubmitting) {
    return { kind: "ignore" };
  }
  if (incomingRevisionId === currentRevisionId || knownRevisionIds.has(incomingRevisionId)) {
    return { kind: "ignore" };
  }
  if (unsavedEdits.length > 0) {
    return {
      kind: "conflict",
      conflict: {
        latestRevisionId: incomingRevisionId,
        latestRevisionNumber: incomingRevisionNumber,
        actor,
        action,
        unsavedEdits: [...unsavedEdits],
      },
    };
  }
  return { kind: "reload", revisionId: incomingRevisionId };
}

export function formatUnsavedEdit(edit: UnsavedInspectorEdit): string {
  return `${edit.target_type}.${edit.target_name}.${edit.attribute}: ${edit.currentValue} → ${edit.draftValue}`;
}
