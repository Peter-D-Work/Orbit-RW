export type OverrideDraft = {
  target_type: "body" | "joint" | "actuator";
  target_name: string;
  attribute: string;
  value: number;
};

export type UndoStackState = {
  past: OverrideDraft[][];
  present: OverrideDraft[];
  future: OverrideDraft[][];
};

export function emptyUndoStack(present: OverrideDraft[] = []): UndoStackState {
  return { past: [], present, future: [] };
}

export function pushOverride(state: UndoStackState, draft: OverrideDraft): UndoStackState {
  const next = upsert(state.present, draft);
  return {
    past: [...state.past, state.present],
    present: next,
    future: [],
  };
}

export function undo(state: UndoStackState): UndoStackState {
  if (state.past.length === 0) {
    return state;
  }
  const previous = state.past[state.past.length - 1] ?? [];
  return {
    past: state.past.slice(0, -1),
    present: previous,
    future: [state.present, ...state.future],
  };
}

export function redo(state: UndoStackState): UndoStackState {
  if (state.future.length === 0) {
    return state;
  }
  const [next, ...rest] = state.future;
  return {
    past: [...state.past, state.present],
    present: next ?? [],
    future: rest,
  };
}

function upsert(list: OverrideDraft[], draft: OverrideDraft): OverrideDraft[] {
  const key = `${draft.target_type}:${draft.target_name}:${draft.attribute}`;
  const without = list.filter(
    (item) => `${item.target_type}:${item.target_name}:${item.attribute}` !== key,
  );
  return [...without, draft];
}
