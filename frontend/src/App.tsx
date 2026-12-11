export function getServiceLabel(): string {
  return "ORBIT Robot Training Workbench";
}

export default function App() {
  return (
    <main style={{ fontFamily: "system-ui, sans-serif", padding: "2rem" }}>
      <h1>{getServiceLabel()}</h1>
      <p>WSL2 development environment is initialized.</p>
    </main>
  );
}
