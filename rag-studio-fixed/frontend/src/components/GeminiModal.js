import { html, React } from "../html.js";

export function GeminiModal({ open, onClose, onSave }) {
  const [apiKey, setApiKey] = React.useState("");
  const [error, setError] = React.useState("");
  const [busy, setBusy] = React.useState(false);

  if (!open) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await onSave(apiKey);
      setApiKey("");
      onClose();
    } catch (err) {
      setError(err.message || "Failed to update Gemini key (admin role required)");
    } finally {
      setBusy(false);
    }
  };

  return html`
    <div className="modal-bg" onClick=${onClose}>
      <form className="modal" onClick=${(e) => e.stopPropagation()} onSubmit=${handleSubmit}>
        <h3 style=${{ margin: 0 }}>Gemini API Configuration</h3>
        <p style=${{ fontSize: "13px", color: "var(--mut)", margin: 0 }}>
          Provide your <code>GEMINI_API_KEY</code> (admin only, or set it in <code>.env</code>) for Gemini multimodal answers, vision captioning, and <code>gemini-embedding-001</code> vectors.
        </p>
        ${error && html`<div className="err">${error}</div>`}
        <input
          type="password"
          value=${apiKey}
          onChange=${(e) => setApiKey(e.target.value)}
          placeholder="AQ... or AIza..."
        />
        <div style=${{ display: "flex", gap: "8px", justifyContent: "flex-end" }}>
          <button type="button" className="btn btn-g" onClick=${onClose}>Cancel</button>
          <button type="submit" className="btn" disabled=${busy}>
            ${busy ? "Saving..." : "Save Key"}
          </button>
        </div>
      </form>
    </div>
  `;
}
