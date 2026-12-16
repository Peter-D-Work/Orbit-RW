# Orbit Studio UI

Import orbit.css once from App.tsx before page styles. Import React components from ../design.
Keep data loading, mutations and navigation in page components. The shared components render supplied values.

Use `AppFrame` or `StudioHeader` for shared navigation and settings. Use `TaskNav` with the current revision ID in all task tools. Place commands next to their target. Keep long-form save actions outside scrolling inputs. Use `orbit-stack` on `Form` for vertical layout.

Translate headings, actions, accessible names and feedback with `useT()` from `../i18n`. Add the English key and Chinese translation to `messages.ts`. Keep server identifiers and diagnostics intact. Use `<Feedback kind="error" request>{error}</Feedback>` for request failures.

## Bilingual controls

Use `<ActionLabel name="Projects" />` inside compact links and buttons. Its hidden CSS measurement reserves the English label width while the visible label uses the active language. Use the icon prop for a leading symbol. On small screens the navigation grid supplies the width. Use ordinary translated children for full-width buttons.

The shared minimum heights are --tab-height (34px), --action-height (37px) and --submit-height (46px). Set --button-height on the action to change its role. Keep the line box independent of the localized font size. Use bundled Noto Sans SC for Chinese, with 700 for navigation, 600 for controls and regular text for descriptions. Keep technical identifiers in IBM Plex Mono.

## Typography and layout

- Use Michroma for page titles (23–38px) and uppercase section headings (13–16px). Use IBM Plex Mono for controls, measurements and labels (14–15px). Reserve 12–13px for IDs and secondary metadata.
- Stack related rows with a 6px gap. Round the outside corners of a group. Align labels left and values right. Wrap long text before reducing font size.
- Use --ink for the canvas, --plate for rows, --key for controls and --paper for selection. Use --muted for secondary text. Reserve --lime for primary actions and positive states, --yellow for pending checks and --danger for errors. Always pair color with text or a symbol.
- Keep keyboard focus visible. At 360px check long IDs, file controls and all actions. Model Studio moves the viewport above the panels at 760px.

## Components

Brand links to the project list. Badge pairs a short label with a tone. Use MetricRow in a list and CheckRow inside a description list. Apply orbit-stack to the parent.

~~~tsx
<Brand />
<Badge tone="blue">r3</Badge>
<ul className="orbit-stack">
  <MetricRow icon="training" label={t("Active runs")} value={running} tone={running ? "lime" : "neutral"} />
</ul>
<dl className="orbit-stack">
  <CheckRow label={t("CPU simulation")} ok={ready} result={ready ? t("Available") : t("Unavailable")} />
</dl>
~~~

The training count comes from the project overview. It does not expose start or stop actions.
Run npm test, npm run build and npm run test:e2e from frontend. The language test compares control geometry using the same data at desktop and narrow widths. Screenshots are in test-results.

See the [design system](../../../docs/ui/design-system.md) for navigation, controls, feedback, viewport and telemetry rules.
