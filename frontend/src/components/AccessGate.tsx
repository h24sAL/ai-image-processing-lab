import { useState } from "react";
import type { FormEvent } from "react";

type AccessGateProps = {
  onUnlock: (password: string) => Promise<void> | void;
  error?: string | null;
};

/** Small unlock prompt when the API requires AILAB_ACCESS_PASSWORD. */
export function AccessGate({ onUnlock, error }: AccessGateProps) {
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!password.trim()) {
      setLocalError("Enter the shared lab password.");
      return;
    }
    setBusy(true);
    setLocalError(null);
    try {
      await onUnlock(password.trim());
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="access-gate" role="dialog" aria-modal="true" aria-labelledby="access-gate-title">
      <form className="access-gate__panel" onSubmit={handleSubmit}>
        <p className="eyebrow">AI Image Processing Lab</p>
        <h1 id="access-gate-title">Unlock lab access</h1>
        <p className="lede">
          This instance requires the shared password printed when public mode was started
          (or set via <code>AILAB_ACCESS_PASSWORD</code>).
        </p>
        <label className="field">
          Shared password
          <input
            type="password"
            autoFocus
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            disabled={busy}
          />
        </label>
        {(localError || error) && (
          <div className="banner banner--error" role="alert">
            {localError || error}
          </div>
        )}
        <button type="submit" className="primary" disabled={busy}>
          {busy ? "Checking…" : "Unlock"}
        </button>
      </form>
    </div>
  );
}
