import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { editJsonDraft, initialJsonDraft, syncJsonDraft, type JsonDraft } from "./jsonDraft";
import { JsonParamInput } from "./JsonParamInput";
import { formatParamValue } from "./paramFormat";

/** Drives the draft exactly like the component's onChange: text -> edit -> (draft, commit). */
class Field {
  draft: JsonDraft;
  stored: unknown;
  commits: unknown[] = [];

  constructor(value: unknown) {
    this.stored = value;
    this.draft = initialJsonDraft(value);
  }

  /** One browser input event with the complete new text of the field. */
  input(text: string): void {
    const edit = editJsonDraft(this.draft, text);
    this.draft = edit.draft;
    if (edit.commit) {
      this.stored = edit.commit.value;
      this.commits.push(edit.commit.value);
    }
    // parent re-renders with the stored value; the input re-syncs its draft from it
    this.draft = syncJsonDraft(this.draft, this.stored);
  }

  type(text: string): void {
    for (const ch of text) this.input(this.draft.text + ch);
  }

  backspace(count = 1): void {
    for (let i = 0; i < count; i += 1) this.input(this.draft.text.slice(0, -1));
  }

  get text(): string {
    return this.draft.text;
  }
}

describe("json draft editing", () => {
  it("types an object char by char without ever adding escape characters", () => {
    const field = new Field(null);
    const target = '{"x":[-1,1],"name":"a b"}';
    for (const ch of target) {
      field.input(field.text + ch);
      expect(field.text).toBe(target.slice(0, field.text.length));
      expect(field.text).not.toContain("\\");
    }
    expect(field.text).toBe(target);
    expect(field.stored).toEqual({ x: [-1, 1], name: "a b" });
    expect(field.draft.invalid).toBe(false);
  });

  it("backspacing through invalid states never compounds escaping", () => {
    const field = new Field({ x: [-1, 1] });
    expect(field.text).toBe('{"x":[-1,1]}');
    field.backspace(); // '{"x":[-1,1]' invalid
    expect(field.text).toBe('{"x":[-1,1]');
    expect(field.draft.invalid).toBe(true);
    field.backspace(); // '{"x":[-1,1'
    expect(field.text).toBe('{"x":[-1,1');
    field.backspace(3);
    expect(field.text).toBe('{"x":[-');
    expect(field.text).not.toContain("\\");
    field.type("2]}");
    expect(field.text).toBe('{"x":[-2]}');
    expect(field.draft.invalid).toBe(false);
    expect(field.stored).toEqual({ x: [-2] });
  });

  it("typing from empty: an opening bracket is shown as typed, not quoted", () => {
    const field = new Field(undefined);
    field.type("[");
    expect(field.text).toBe("[");
    expect(field.draft.invalid).toBe(true);
    field.type("0.3, 0.5");
    expect(field.text).toBe("[0.3, 0.5");
    field.type("]");
    expect(field.stored).toEqual([0.3, 0.5]);
    expect(field.draft.invalid).toBe(false);
  });

  it("keeps the last valid value while the text is invalid and marks the draft invalid", () => {
    const field = new Field([1, 2]);
    field.backspace();
    expect(field.draft.invalid).toBe(true);
    expect(field.stored).toEqual([1, 2]);
    expect(field.commits).toEqual([]);
  });

  it("numbers and quoted strings commit as typed; numeric strings stay strings", () => {
    const num = new Field(null);
    num.type("0.25");
    expect(num.stored).toBe(0.25);
    expect(num.text).toBe("0.25");
    const str = new Field(null);
    str.type('"0.3"');
    expect(str.stored).toBe("0.3");
    expect(str.text).toBe('"0.3"');
    expect(str.draft.invalid).toBe(false);
  });

  it("a partial number like 0. or -  is a draft, then commits when complete", () => {
    const field = new Field(null);
    field.type("-");
    expect(field.draft.invalid).toBe(true);
    field.type("0.");
    expect(field.draft.invalid).toBe(true);
    field.type("5");
    expect(field.stored).toBe(-0.5);
    expect(field.text).toBe("-0.5");
  });

  it("paste of complete JSON replaces the text and commits", () => {
    const field = new Field([1]);
    const pasted = JSON.stringify([{ name: "stand", weight: 1, root_position: { z: 0.4 } }], null, 2);
    field.input(pasted);
    expect(field.text).toBe(pasted); // formatting of pasted text is preserved verbatim
    expect(field.stored).toEqual([{ name: "stand", weight: 1, root_position: { z: 0.4 } }]);
  });

  it("clearing the field commits null (unset) and shows empty text", () => {
    const field = new Field({ x: [0, 1] });
    field.input("");
    expect(field.text).toBe("");
    expect(field.stored).toBeNull();
    expect(field.draft.invalid).toBe(false);
    field.input("   ");
    expect(field.stored).toBeNull();
    expect(field.draft.invalid).toBe(false);
  });

  it("resets the draft when the stored value changes from outside", () => {
    const field = new Field([1, 2]);
    field.backspace(); // invalid draft, stored unchanged
    expect(field.draft.invalid).toBe(true);
    // unchanged stored value: the invalid draft is kept
    expect(syncJsonDraft(field.draft, [1, 2])).toBe(field.draft);
    // outside change (e.g. other revision selected): draft re-initialised from the new value
    const reset = syncJsonDraft(field.draft, { a: 1 });
    expect(reset.text).toBe('{"a":1}');
    expect(reset.invalid).toBe(false);
    // the field's own commit is not treated as an outside change (formatting kept)
    const spaced = new Field(null);
    spaced.input("[ 1,  2 ]");
    expect(spaced.text).toBe("[ 1,  2 ]");
  });
});

describe("JsonParamInput render", () => {
  const render = (value: unknown) =>
    renderToStaticMarkup(
      createElement(JsonParamInput, { name: "params.modes", ariaLabel: "m modes", value, onCommit: () => undefined }),
    );

  it("renders stored values as JSON text and never as an escaped string", () => {
    const html = render({ x: [-1, 1] });
    expect(html).toContain("&quot;x&quot;:[-1,1]");
    expect(html).not.toContain("&amp;quot;");
    expect(html).not.toContain("\\");
    expect(html).not.toContain("aria-invalid");
    expect(render(null)).toContain('value=""');
    expect(render("0.3")).toContain("value=\"&quot;0.3&quot;\""); // a stored string is shown quoted once
  });

  it("formats exactly like the format helper", () => {
    const value = [{ name: "a", weight: 1 }];
    expect(render(value)).toContain(
      formatParamValue(value, "json").replace(/&/g, "&amp;").replace(/"/g, "&quot;"),
    );
  });
});
