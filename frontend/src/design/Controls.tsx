import type { ComponentProps, ReactNode } from "react";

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

export function Feedback({ kind, children }: {
  kind: "loading" | "empty" | "error";
  children: ReactNode;
}) {
  return (
    <p className="orbit-feedback" data-kind={kind} role={kind === "error" ? "alert" : "status"}>
      {children}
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
