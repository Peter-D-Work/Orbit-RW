/**
 * Draft state for editing a `json` component parameter as text.
 *
 * The user's raw text is the source of truth while typing: it is rendered verbatim (never
 * re-formatted from a stored value, so no escape characters can accumulate), and a parsed value is
 * committed to the task only when the text is valid JSON. Invalid text stays a draft: nothing is
 * committed (the last valid value remains stored) and the field is marked invalid, so a half typed
 * value can never reach the backend as a bogus string. An empty field commits `null` (parameter
 * unset). The draft is reset when the stored value changes from outside (revision switch, undo).
 */
import { formatParamValue } from "./paramFormat";

export type JsonDraft = {
  /** Text shown in the input, verbatim. */
  text: string;
  /** True when `text` is not valid JSON (nothing committed for it). */
  invalid: boolean;
  /** Last value this draft committed (or was initialised from); used to detect outside changes. */
  committed: unknown;
};

function normalized(value: unknown): string {
  return JSON.stringify(value === undefined ? null : value) ?? "null";
}

export function sameJsonValue(a: unknown, b: unknown): boolean {
  return normalized(a) === normalized(b);
}

export function initialJsonDraft(value: unknown): JsonDraft {
  return { text: formatParamValue(value, "json"), invalid: false, committed: value ?? null };
}

export type JsonEdit = { draft: JsonDraft; commit: { value: unknown } | null };

/** Apply a keystroke / paste / clear: returns the new draft and the value to commit, if any. */
export function editJsonDraft(draft: JsonDraft, raw: string): JsonEdit {
  if (raw.trim() === "") {
    return { draft: { text: raw, invalid: false, committed: null }, commit: { value: null } };
  }
  try {
    const value: unknown = JSON.parse(raw);
    return { draft: { text: raw, invalid: false, committed: value }, commit: { value } };
  } catch {
    return { draft: { ...draft, text: raw, invalid: true }, commit: null };
  }
}

/** Reset the draft when the stored value was changed by something other than this input. */
export function syncJsonDraft(draft: JsonDraft, stored: unknown): JsonDraft {
  return sameJsonValue(draft.committed, stored) ? draft : initialJsonDraft(stored);
}
