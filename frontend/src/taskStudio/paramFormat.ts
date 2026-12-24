/** Text <-> value conversion for builtin component parameters with ``json`` type. */

function isPrimitive(value: unknown): boolean {
  return value === null || ["string", "number", "boolean"].includes(typeof value);
}

/** Text shown in the parameter input. Structured json values (objects, lists of objects) are shown as JSON. */
export function formatParamValue(value: unknown, specType: string): string {
  if (value === undefined || value === null) return "";
  if (Array.isArray(value)) {
    if (specType === "json" && !value.every(isPrimitive)) return JSON.stringify(value);
    return value.join(", ");
  }
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

/** Value stored for a json parameter after an edit: parsed JSON when valid, otherwise the raw text. */
export function parseJsonParam(raw: string): unknown {
  const text = raw.trim();
  if (text === "") return "";
  try {
    return JSON.parse(text);
  } catch {
    return raw;
  }
}
