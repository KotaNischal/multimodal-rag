import { html, React } from "../html.js";

export function LoginView({ accounts, geminiStatus, onLogin, error }) {
  const [username, setUsername] = React.useState("");
  const [password, setPassword] = React.useState("");
  const [busy, setBusy] = React.useState(false);

  const handleManualSubmit = async (e) => {
    e.preventDefault();
    if (!username.trim() || !password) return;
    setBusy(true);
    try {
      await onLogin(username.trim(), password);
    } finally {
      setBusy(false);
    }
  };

  return html`
    <div className="auth">
      <div className="card">
        <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "10px" }}>
          <h2 style=${{ margin: 0 }}>RAG Studio</h2>
          <span className=${`badge ${geminiStatus.configured ? "ok" : "warn"}`}>
            ${geminiStatus.configured ? "Gemini Connected" : "Local Fast Mode"}
          </span>
        </div>
        <p style=${{ color: "var(--mut)", fontSize: "13px", marginTop: 0 }}>
          Unstructured Multimodal RAG • ChromaDB + Hybrid RRF • React 18 UI
        </p>

        ${error && html`<div className="err" style=${{ marginBottom: "10px" }}>${error}</div>`}

        ${accounts.map((a) => html`
          <button
            key=${a.username}
            className="demo"
            disabled=${busy}
            onClick=${() => onLogin(a.username, `${a.company}123`)}
          >
            <span><strong>${a.display_name}</strong> (${a.company.toUpperCase()})</span>
            <span className="badge">${a.primary_role}</span>
          </button>
        `)}

        <form onSubmit=${handleManualSubmit} style=${{ display: "flex", flexDirection: "column", gap: "8px", marginTop: "14px", borderTop: "1px solid var(--bd)", paddingTop: "12px" }}>
          <input
            value=${username}
            onChange=${(e) => setUsername(e.target.value)}
            placeholder="Username or email"
          />
          <input
            type="password"
            value=${password}
            onChange=${(e) => setPassword(e.target.value)}
            placeholder="Password"
          />
          <button className="btn" type="submit" disabled=${busy}>
            ${busy ? "Signing in..." : "Sign In"}
          </button>
        </form>
      </div>
    </div>
  `;
}
