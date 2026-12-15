# Orbit Studio UI

Import orbit.css once from App.tsx before page styles. Import React components from ../design.
Keep data loading, mutations and navigation in page components. The shared components render supplied values.

## Typography and layout

- Use Michroma for page titles (23–42px) and uppercase section headings (13–16px). Use IBM Plex Mono for controls, measurements and labels (14–15px). Reserve 12–13px for IDs and secondary metadata.
- Stack related rows with a 6px gap. Round the outside corners of a group. Align labels left and values right. Wrap long text before reducing font size.
- Use --ink for the canvas, --plate for rows, --key for controls and --paper for selection. Use --muted for secondary text. Reserve --lime for primary actions and positive states, --yellow for pending checks and --danger for errors. Always pair color with text or a symbol.
- Keep keyboard focus visible. At 360px check long IDs, file controls and all actions. Model Studio moves the viewport above the panels at 760px.

## Components

Brand links to the project list. Badge pairs a short label with a tone. Use MetricRow in a list and CheckRow inside a description list. Apply orbit-stack to the parent.

~~~tsx
<Brand />
<Badge tone="blue">r3</Badge>
<ul className="orbit-stack">
  <MetricRow icon="training" label="Active runs" value={running} tone={running ? "lime" : "neutral"} />
</ul>
<dl className="orbit-stack">
  <CheckRow label="CPU simulation" ok={ready} result={ready ? "Ready" : "Unavailable"} />
</dl>
~~~

The training count comes from the project overview. It does not expose start or stop actions.
Run npm test, npm run build and npm run test:e2e from frontend. The workspace test captures desktop and narrow screenshots in test-results.

See the [design system](../../../docs/ui/design-system.md) for navigation, controls, feedback, viewport and telemetry rules.
