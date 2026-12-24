/** Text <-> value conversion for builtin component parameters. */

/**
 * Text shown in the parameter input.
 *
 * `json` parameters are always shown as JSON so that every edit round trips losslessly (a pair like
 * `[0.3, 0.5]` stays an array, a numeric string stays a string). The legacy comma-separated display
 * is kept only for `string_list` / `float_list` parameters.
 */
export function formatParamValue(value: unknown, specType: string): string {
  if (value === undefined || value === null) return "";
  if (specType === "json") return JSON.stringify(value);
  if (Array.isArray(value)) return value.join(", ");
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

/** Value stored for a json parameter after an edit: parsed JSON when valid, otherwise the raw text. */
export function parseJsonParam(raw: string): unknown {
  const text = raw.trim();
  if (text === "") return null;
  try {
    return JSON.parse(text);
  } catch {
    return raw;
  }
}
