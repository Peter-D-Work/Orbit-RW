import { useT, localizeError, type Message } from "../i18n";
import type { ComponentProps, ReactNode } from "react";

const add = "M12 3v18M3 12h18";
const actionPaths: Record<string,string> = {
  "Create": add, "New experiment": add, "Create from template": add, "New task": add,
  "Open Model Studio": "M4 20 20 4M6 4h14v14",
  "Import model": "M12 16V3M5 10l7-7 7 7M3 15v6h18v-6",
  "Import": "M12 3v13M5 9l7 7 7-7M3 17v4h18v-4",
  "Archive": "M2 4h20v5H2ZM4 9v12h16V9M9 13h6",
  "Rename": "m4 15 12-12 5 5-12 12-6 1Zm9-9 5 5",
  "Close": "M5 5l14 14M19 5 5 19",
  "Projects": "M2 5h8l3 3h9v12H2ZM2 11h20",
  "Start training": "M6 3v18l14-9Z",
  "Smoke Run": "M2 12h5l3-9 4 18 3-9h5",
  "Runs": "M4 5h16M4 12h10M4 19h10M18 10l4 5-4 5Z",
  "Revisions": "M3 5v6h6M3 11a9 9 0 1 1 2 7M12 7v6l4 2",
  "Pause": "M7 4v16M17 4v16",
  "Resume": "M5 4v16l14-8Z",
  "Stop": "M5 5h14v14H5Z",
  "Undo": "M9 4 3 10l6 6M3 10h12a6 6 0 0 1 6 6v3",
  "Redo": "M15 4l6 6-6 6m6-6H9a6 6 0 0 0-6 6v3",
  "Approve": "M3 12l6 6L21 6",
  "Reject": "M5 5l14 14M19 5 5 19",
  "Save policy": "M4 3h13l4 4v14H4ZM9 3v6h7V3M8 21v-7h9v7",
  "Refresh": "M20 10a8 8 0 1 0 0 5M20 3v7h-7",
};

// Reserve the English advance without adding a second accessible name.
export function ActionLabel({ name, icon }: { name: Message; icon?: ReactNode }) {
  const t = useT();
  return (
    <span className="orbit-label" data-source={name}>
      <span>{icon ?? (actionPaths[name] && <svg className="action-svg" aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round"><path d={actionPaths[name]} /></svg>)}{t(name)}</span>
    </span>
  );
}

export function Button({ variant = "default", type = "button", className = "", ...props }:
  ComponentProps<"button"> & { variant?: "default" | "primary" }) {
  return <button {...props} type={type} className={`orbit-button ${className}`} data-variant={variant} />;
}

export function Form({ className = "", ...props }: ComponentProps<"form">) {
  return <form {...props} className={`orbit-form ${className}`} />;
}

export function NumericInput({ label, ...props }: Omit<ComponentProps<"input">, "type"> & { label: string }) {
  return <input step="any" {...props} aria-label={label} type="number" className="orbit-number" />;
}

export function Feedback({ kind, children, request = false }: {
  request?: boolean;
  kind: "loading" | "empty" | "error";
  children: ReactNode;
}) {
  const t = useT();
  return (
    <p className="orbit-feedback" data-kind={kind} role={kind === "error" ? "alert" : "status"}>
      {request && kind === "error" && typeof children === "string" ? localizeError(t, children) : children}
    </p>
  );
}

export function DataTable({ label, headings, children }: {
  label: string;
  headings: string[];
  children: ReactNode;
}) {
  return (
    <div className="orbit-table">
      <table aria-label={label}>
        <thead><tr>{headings.map(title => <th key={title} scope="col">{title}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}
