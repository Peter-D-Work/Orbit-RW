import { useRef } from "react";
import { useLanguage, useT } from "../i18n";
import { ActionLabel, Button } from "./Controls";

export function Settings() {
  const ref = useRef<HTMLDialogElement>(null);
  const { language, choose } = useLanguage();
  const t = useT();
  return (
    <>
      <Button className="settings-trigger" aria-haspopup="dialog" onClick={() => ref.current?.showModal()}>
        <ActionLabel name="Settings" icon={
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <path d="M2 7h4m6 0h10M2 17h10m6 0h4" />
            <circle cx="9" cy="7" r="3" /><circle cx="15" cy="17" r="3" />
          </svg>
        } />
      </Button>
      <dialog ref={ref} className="orbit-settings" aria-labelledby="settings-title">
        <header>
          <h2 id="settings-title">{t("Settings")}</h2>
          <Button aria-label={t("Close")} onClick={() => ref.current?.close()}>×</Button>
        </header>
        <fieldset>
          <legend>{t("Interface language")}</legend>
          {(["zh-CN", "en"] as const).map(code => (
            <label key={code} lang={code}>
              <input type="radio" name="language" checked={language === code} onChange={() => choose(code)} />
              {code === "en" ? "English" : "简体中文"}
            </label>
          ))}
        </fieldset>
      </dialog>
    </>
  );
}
