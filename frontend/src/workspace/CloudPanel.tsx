import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { useT, type Message } from "../i18n";
import { Badge, Button, Feedback } from "../design";
import type { ApiError } from "./api";
import {
  cancelCloudJob,
  confirmCloudJob,
  forgetCloudHost,
  getCloudJob,
  getCloudState,
  isActiveCloudJob,
  startCloudDown,
  startCloudPull,
  startCloudStatus,
  startCloudUp,
  type CloudJob,
  type CloudPending,
  type CloudState,
} from "./cloudApi";

function apiMessage(err: unknown): string {
  const apiError = err as Partial<ApiError> | null;
  return apiError?.message || "Request failed";
}

function parsePort(raw: string): number | null {
  if (!/^\d+$/.test(raw.trim())) {
    return null;
  }
  const value = Number(raw);
  return value >= 1 && value <= 65535 ? value : null;
}

function eventTone(status: string): "lime" | "yellow" | "blue" | "neutral" {
  if (status === "done") return "lime";
  if (status === "fail") return "yellow";
  if (status === "note") return "blue";
  return "neutral";
}

function eventStatusLabel(t: ReturnType<typeof useT>, status: string): string {
  if (status === "done") return t("Done");
  if (status === "fail") return t("Failed");
  if (status === "note") return t("Note");
  if (status === "cancelled") return t("Cancelled");
  if (status === "skip") return t("Skipped");
  return status;
}

function jobStatusLabel(t: ReturnType<typeof useT>, status: string): string {
  const keys: Record<string, Message> = {
    running: "Running operation",
    awaiting_confirmation: "Waiting for confirmation",
    cancelling: "Cancelling",
    succeeded: "Succeeded",
    failed: "Failed",
    cancelled: "Cancelled",
  };
  return t(keys[status] ?? "Operation");
}

function jobStatusTone(status: string): "lime" | "yellow" | "blue" | "neutral" {
  if (status === "succeeded") return "lime";
  if (status === "failed") return "yellow";
  if (status === "running" || status === "awaiting_confirmation" || status === "cancelling") return "blue";
  return "neutral";
}

export function CloudPanel() {
  const t = useT();
  const [state, setState] = useState<CloudState | null>(null);
  const [job, setJob] = useState<CloudJob | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sshCommand, setSshCommand] = useState("");
  const [password, setPassword] = useState("");
  const [localPort, setLocalPort] = useState("8190");
  const [remotePort, setRemotePort] = useState("8090");
  const [hostKeyAck, setHostKeyAck] = useState(false);
  const [useSystemDisk, setUseSystemDisk] = useState(false);
  const pollTimer = useRef<number | null>(null);

  const refreshState = useCallback(async () => {
    try {
      const next = await getCloudState();
      setState(next);
      if (next.job) {
        setJob((current) => (current && isActiveCloudJob(current) && current.id !== next.job?.id ? current : next.job));
      }
    } catch (err) {
      setError(apiMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  const pendingKey = job?.pending?.confirmation_id ?? null;
  useEffect(() => {
    setHostKeyAck(false);
  }, [pendingKey]);

  useEffect(() => {
    if (!job || !isActiveCloudJob(job)) {
      return undefined;
    }
    let cancelled = false;
    const poll = async () => {
      try {
        const next = await getCloudJob(job.id);
        if (cancelled) return;
        setJob(next);
        if (isActiveCloudJob(next)) {
          pollTimer.current = window.setTimeout(() => void poll(), 1000);
        } else {
          await refreshState();
        }
      } catch (err) {
        if (!cancelled) {
          setError(apiMessage(err));
          pollTimer.current = window.setTimeout(() => void poll(), 2000);
        }
      }
    };
    pollTimer.current = window.setTimeout(() => void poll(), 600);
    return () => {
      cancelled = true;
      if (pollTimer.current !== null) {
        window.clearTimeout(pollTimer.current);
        pollTimer.current = null;
      }
    };
  }, [job?.id, job?.status, refreshState]);

  const active = isActiveCloudJob(job);
  const cloudWorkbench = state?.is_cloud_workbench ?? false;
  const instance = state?.instance ?? null;
  const pending = job?.pending ?? null;

  const runJob = useCallback(async (action: () => Promise<CloudJob>) => {
    setBusy(true);
    setError(null);
    try {
      const started = await action();
      setJob(started);
      return true;
    } catch (err) {
      setError(apiMessage(err));
      return false;
    } finally {
      setBusy(false);
    }
  }, []);

  const submitUp = useCallback(
    async (event: FormEvent) => {
      event.preventDefault();
      setError(null);
      if (!sshCommand.trim()) {
        setError(t("Enter an SSH login command first."));
        return;
      }
      const local = parsePort(localPort);
      const remote = parsePort(remotePort);
      if (local === null || remote === null) {
        setError(t("Port must be a number between 1 and 65535."));
        return;
      }
      const secret = password;
      setBusy(true);
      try {
        const started = await startCloudUp({
          sshCommand,
          password: secret || undefined,
          localPort: local,
          remotePort: remote,
          useSystemDisk,
        });
        setJob(started);
        setPassword("");
      } catch (err) {
        setPassword("");
        setError(apiMessage(err));
      } finally {
        setBusy(false);
      }
    },
    [localPort, password, remotePort, sshCommand, t, useSystemDisk],
  );

  const confirmPending = useCallback(
    async (accept: boolean) => {
      if (!job || !pending) return;
      const body: { confirmationId: string; accept: boolean; fingerprint?: string } = {
        confirmationId: pending.confirmation_id,
        accept,
      };
      if (pending.kind === "host_key" && accept) {
        body.fingerprint = pending.fingerprint ?? "";
      }
      setBusy(true);
      setError(null);
      try {
        const updated = await confirmCloudJob(job.id, body);
        setJob(updated);
      } catch (err) {
        setError(apiMessage(err));
      } finally {
        setBusy(false);
      }
    },
    [job, pending],
  );

  const forgetHost = useCallback(() => {
    const command = sshCommand.trim() || instance?.ssh_command || "";
    if (!command) {
      setError(t("Enter an SSH login command first."));
      return;
    }
    void runJob(() => forgetCloudHost(command));
  }, [instance, runJob, sshCommand, t]);

  const refresh = useCallback(() => {
    setError(null);
    setLoading(true);
    void refreshState();
  }, [refreshState]);

  const confirmationTitle = (item: CloudPending): Message => {
    if (item.kind === "shutdown") return "Confirm shutdown";
    if (item.kind === "stop_jobs") return "Confirm stopping active jobs";
    return "Confirm operation";
  };

  const confirmationBody = (item: CloudPending): string => {
    if (item.kind === "shutdown") {
      return t("Results are pulled first. Confirming will issue shutdown; compute billing stops after the instance shows 已关机 in the cloud console.");
    }
    if (item.kind === "stop_jobs") {
      return t("Active jobs will be stopped through the API, then results are pulled and the instance is shut down. Continue?");
    }
    return t("Confirming will run this cloud operation. Continue?");
  };

  const confirmationButton = (item: CloudPending): Message => {
    if (item.kind === "shutdown") return "Confirm shutdown now";
    if (item.kind === "stop_jobs") return "Stop active jobs and continue";
    return "Confirm";
  };

  return (
    <div className="cloud-panel">
      <div className="ws-actions">
        <Button type="button" disabled={loading || busy} onClick={refresh}>
          {t("Refresh")}
        </Button>
      </div>

      {error ? <Feedback kind="error">{t("Cloud operation failed: {0}", error)}</Feedback> : null}
      {loading && !state ? <Feedback kind="loading">{t("Loading cloud connection…")}</Feedback> : null}

      {cloudWorkbench ? (
        <section className="ws-panel cloud-workbench-banner" aria-label={t("Cloud workbench")}>
          <h2>
            <Badge tone="blue">{t("Cloud workbench")}</Badge>
          </h2>
          <p>
            {t("This is the cloud workbench running on the rented instance. It uses separate data from the local host; manage cloud instances from the local host's Environment diagnostics.")}
          </p>
        </section>
      ) : null}

      {state && !cloudWorkbench ? (
        <>
          <section className="ws-panel">
            <h2>{t("Cloud instance")}</h2>
            <p className="ws-muted">
              {t("Cloud instance is a separate workbench. Its training runs, workspace and checkpoints are independent from the local host.")}
            </p>
            {state.frontend_build.status !== "ok" ? (
              <p className="ws-muted cloud-warning">
                <Badge tone="yellow">
                  {state.frontend_build.status === "missing"
                    ? t("Frontend build is missing")
                    : state.frontend_build.status === "stale"
                      ? t("Frontend build is out of date")
                      : t("Frontend build cannot be checked")}
                </Badge>{" "}
                {state.frontend_build.detail}
              </p>
            ) : null}

            <form className="orbit-form orbit-stack cloud-form" onSubmit={(event) => void submitUp(event)}>
              <label>
                {t("SSH login command")}
                <input
                  value={sshCommand}
                  onChange={(event) => setSshCommand(event.target.value)}
                  placeholder="ssh -p 23 root@1.2.3.4"
                  autoComplete="off"
                  spellCheck={false}
                  aria-label={t("SSH login command")}
                />
              </label>
              <p className="ws-muted">
                {t("Copy the SSH login command from the Compshare (优云智算) console.")}
              </p>
              <label>
                {t("First-time SSH password")}
                <input
                  type="password"
                  name="orbit-cloud-ssh-password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete="off"
                  aria-label={t("First-time SSH password")}
                />
              </label>
              <p className="ws-muted">
                {t("Only needed the first time to install the local key. Never saved or written to logs.")}
              </p>
              <label className="cloud-ack">
                <input
                  type="checkbox"
                  checked={useSystemDisk}
                  onChange={(event) => setUseSystemDisk(event.target.checked)}
                />
                {t("Use the system disk (/root/orbit-rw) if no data disk is attached")}
              </label>
              <p className="ws-muted">
                {t("Only enable this if you have no data disk. Data on the system disk is lost when the instance is recycled (7 days after shutdown) or released; pull results before shutting down.")}
              </p>
              <details className="cloud-advanced">
                <summary>{t("Advanced: tunnel ports")}</summary>
                <div className="cloud-port-grid">
                  <label>
                    {t("Local tunnel port")}
                    <input
                      type="number"
                      min={1}
                      max={65535}
                      value={localPort}
                      onChange={(event) => setLocalPort(event.target.value)}
                      aria-label={t("Local tunnel port")}
                    />
                  </label>
                  <label>
                    {t("Remote workbench port")}
                    <input
                      type="number"
                      min={1}
                      max={65535}
                      value={remotePort}
                      onChange={(event) => setRemotePort(event.target.value)}
                      aria-label={t("Remote workbench port")}
                    />
                  </label>
                </div>
              </details>
              <div className="ws-actions">
                <Button type="submit" variant="primary" disabled={busy || active}>
                  {t("Deploy and connect")}
                </Button>
              </div>
            </form>
          </section>

          <section className="ws-panel">
            <h2>{t("Cloud operations")}</h2>
            <div className="ws-actions cloud-actions">
              <Button
                type="button"
                disabled={busy || active || !instance}
                onClick={() => void runJob(startCloudStatus)}
              >
                {t("View status")}
              </Button>
              <Button
                type="button"
                disabled={busy || active || !instance || !instance.tunnel_running}
                onClick={() => {
                  if (instance) {
                    window.open(instance.workbench_url, "_blank", "noopener,noreferrer");
                  }
                }}
              >
                {t("Open cloud workbench")}
              </Button>
              <Button
                type="button"
                disabled={busy || active || !instance}
                onClick={() => void runJob(startCloudPull)}
              >
                {t("Pull results")}
              </Button>
              <Button
                type="button"
                disabled={busy || active || !instance}
                onClick={() => void runJob(startCloudDown)}
              >
                {t("Pull and shut down")}
              </Button>
              <Button
                type="button"
                disabled={busy || active || (!sshCommand.trim() && !instance)}
                onClick={forgetHost}
              >
                {t("Forget host key")}
              </Button>
            </div>
            {instance && !instance.tunnel_running ? (
              <p className="ws-muted">
                {t("Tunnel is not running. Deploy and connect to open the cloud workbench.")}
              </p>
            ) : null}

            {pending && job ? (
              <section className="ws-panel cloud-confirm" aria-label={t("Waiting for your confirmation")}>
                <h2>{t(confirmationTitle(pending))}</h2>
                {pending.kind === "host_key" ? (
                  <>
                    <p>
                      {t(
                        "First connection to {0}@{1}:{2}. Compare this fingerprint with the cloud console before continuing.",
                        pending.user ?? "",
                        pending.host ?? "",
                        String(pending.port ?? ""),
                      )}
                    </p>
                    <dl className="orbit-stack">
                      <div className="orbit-check">
                        <dt>{t("Key type")}</dt>
                        <dd><code>{pending.key_type}</code></dd>
                      </div>
                      <div className="orbit-check">
                        <dt>{t("Fingerprint (SHA256)")}</dt>
                        <dd><code className="cloud-fingerprint">{pending.fingerprint}</code></dd>
                      </div>
                    </dl>
                    <p className="ws-muted">
                      {t("Trust this host key only if the fingerprint matches the instance console. Confirming pins this exact key for future connections.")}
                    </p>
                    <label className="cloud-ack">
                      <input
                        type="checkbox"
                        checked={hostKeyAck}
                        onChange={(event) => setHostKeyAck(event.target.checked)}
                      />
                      {t("I verified this fingerprint matches my cloud instance")}
                    </label>
                    <div className="ws-actions">
                      <Button
                        type="button"
                        variant="primary"
                        disabled={busy || !hostKeyAck}
                        onClick={() => void confirmPending(true)}
                      >
                        {t("Trust and continue")}
                      </Button>
                      <Button type="button" disabled={busy} onClick={() => void confirmPending(false)}>
                        {t("Reject")}
                      </Button>
                    </div>
                  </>
                ) : (
                  <>
                    <p>{confirmationBody(pending)}</p>
                    {pending.prompt ? (
                      <p className="ws-muted">
                        {t("The server requested confirmation before continuing:")} <code>{pending.prompt}</code>
                      </p>
                    ) : null}
                    <p className="ws-muted">{t("This confirmation expires at {0}.", pending.expires_at)}</p>
                    <div className="ws-actions">
                      <Button
                        type="button"
                        variant="primary"
                        disabled={busy}
                        onClick={() => void confirmPending(true)}
                      >
                        {t(confirmationButton(pending))}
                      </Button>
                      <Button type="button" disabled={busy} onClick={() => void confirmPending(false)}>
                        {t("Cancel")}
                      </Button>
                    </div>
                  </>
                )}
              </section>
            ) : null}

            {job ? (
              <section className="ws-panel cloud-job" aria-label={t("Operation history")}>
                <h2>
                  {t("Operation")} <Badge tone={jobStatusTone(job.status)}>{jobStatusLabel(t, job.status)}</Badge>
                </h2>
                {job.error ? <Feedback kind="error">{job.error}</Feedback> : null}
                {job.events.length === 0 && active ? (
                  <Feedback kind="loading">{t("Starting cloud operation…")}</Feedback>
                ) : null}
                <ol className="cloud-step-list">
                  {job.events.map((event) => (
                    <li key={event.seq}>
                      <Badge tone={eventTone(event.status)}>{eventStatusLabel(t, event.status)}</Badge>
                      <div>
                        <strong>{event.step}</strong>
                        <p className="ws-muted">{event.detail}</p>
                      </div>
                    </li>
                  ))}
                </ol>
                {job.can_cancel ? (
                  <div className="ws-actions">
                    <Button
                      type="button"
                      disabled={busy}
                      onClick={() => void runJob(() => cancelCloudJob(job.id))}
                    >
                      {t("Cancel operation")}
                    </Button>
                  </div>
                ) : null}
              </section>
            ) : null}
          </section>

          <section className="ws-panel" aria-label={t("Current cloud instance")}>
            <h2>{t("Current cloud instance")}</h2>
            {instance ? (
              <>
                <dl className="orbit-stack">
                  <div className="orbit-check">
                    <dt>{t("Instance")}</dt>
                    <dd><code>{instance.user}@{instance.host}:{instance.port}</code></dd>
                  </div>
                  <div className="orbit-check">
                    <dt>{t("Workspace")}</dt>
                    <dd>
                      <code>{instance.workspace_dir}</code>{" "}
                      <Badge tone={instance.data_disk === "/" ? "yellow" : "lime"}>
                        {instance.data_disk === "/"
                          ? t("System disk (lost on recycle or release)")
                          : t("Data disk")}
                      </Badge>
                    </dd>
                  </div>
                  <div className="orbit-check">
                    <dt>{t("Ports")}</dt>
                    <dd><code>{instance.local_port} → {instance.remote_port}</code></dd>
                  </div>
                  <div className="orbit-check">
                    <dt>{t("Tunnel")}</dt>
                    <dd>
                      <Badge tone={instance.tunnel_running ? "lime" : "neutral"}>
                        {instance.tunnel_running ? t("Running") : t("Not running")}
                      </Badge>
                    </dd>
                  </div>
                  <div className="orbit-check">
                    <dt>{t("Last pull")}</dt>
                    <dd>
                      {instance.last_pull?.local_dir ? (
                        <code>{instance.last_pull.local_dir}</code>
                      ) : (
                        t("Never")
                      )}
                    </dd>
                  </div>
                  <div className="orbit-check">
                    <dt>{t("Last shutdown")}</dt>
                    <dd>{instance.last_shutdown?.at ?? t("Never")}</dd>
                  </div>
                </dl>
                {instance.last_pull?.at ? (
                  <p className="ws-muted">{t("Last pull at {0}", instance.last_pull.at)}</p>
                ) : null}
              </>
            ) : (
              <p className="ws-muted">
                {t("No cloud instance yet. Paste the SSH login command from the Compshare (优云智算) console and deploy.")}
              </p>
            )}
            {state.recycle_notes.length > 0 ? (
              <details className="cloud-notes">
                <summary>{t("Billing and recycle notes")}</summary>
                <ul className="orbit-stack">
                  {state.recycle_notes.map((note) => (
                    <li key={note} className="ws-muted">{note}</li>
                  ))}
                </ul>
              </details>
            ) : null}
          </section>
        </>
      ) : null}
    </div>
  );
}
