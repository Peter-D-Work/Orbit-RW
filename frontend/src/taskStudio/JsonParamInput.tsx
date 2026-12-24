import { useState } from "react";

import { useT } from "../i18n";
import { editJsonDraft, initialJsonDraft, syncJsonDraft } from "./jsonDraft";

type Props = {
  name: string;
  ariaLabel: string;
  value: unknown;
  list?: string;
  onCommit: (value: unknown) => void;
};

/** Text input for a `json` parameter that keeps the raw text while it is being edited. */
export function JsonParamInput({ name, ariaLabel, value, list, onCommit }: Props) {
  const t = useT();
  const [draft, setDraft] = useState(() => initialJsonDraft(value));
  const current = syncJsonDraft(draft, value);
  if (current !== draft) setDraft(current);

  return (
    <>
      <input
        className="orbit-number"
        name={name}
        list={list}
        aria-label={ariaLabel}
        aria-invalid={current.invalid ? true : undefined}
        value={current.text}
        onChange={(event) => {
          const edit = editJsonDraft(current, event.target.value);
          setDraft(edit.draft);
          if (edit.commit) onCommit(edit.commit.value);
        }}
      />
      {current.invalid ? (
        <span className="task-field-error" role="alert">
          {t("Invalid JSON: not saved")}
        </span>
      ) : null}
    </>
  );
}
