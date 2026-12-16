import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { zh } from "./messages";

type Language = "zh-CN" | "en";
export type Message = keyof typeof zh;
const storageKey = "orbit.language";

function initialLanguage(): Language {
  try {
    if (localStorage.getItem(storageKey) === "en") return "en";
  } catch { /* Storage is optional in private browsing. */ }
  return "zh-CN";
}

const LanguageContext = createContext({
  language: "zh-CN" as Language,
  choose: (_language: Language) => {},
});

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [language, choose] = useState(initialLanguage);
  useEffect(() => {
    document.documentElement.lang = language;
    document.title = translate(language, "ORBIT · Robot Training Workbench");
    try { localStorage.setItem(storageKey, language); } catch { /* Keep the in-memory choice. */ }
  }, [language]);
  return <LanguageContext.Provider value={{ language, choose }}>{children}</LanguageContext.Provider>;
}

export function useLanguage() {
  return useContext(LanguageContext);
}

export function translate(language: Language, key: Message, ...values: (string | number)[]) {
  const message = language === "en" ? key : zh[key];
  return message.replace(/\{(\d+)\}/g, (_, index) => String(values[Number(index)]));
}

export function useT() {
  const { language } = useLanguage();
  return (key: Message, ...values: (string | number)[]) => translate(language, key, ...values);
}

export function localizeError(t: ReturnType<typeof useT>, error: string) {
  const [, message, status] = /^(.*?)( \(\d{3}\))?$/.exec(error) ?? [];
  if (message && /^(Failed to |Select a model |.* failed$|Project not found$)/.test(message) && Object.hasOwn(zh, message)) return t(message as Message) + (status ?? "");
  // Server diagnostics and user identifiers are technical data.
  return `${t("Request failed")} · ${error}`;
}
