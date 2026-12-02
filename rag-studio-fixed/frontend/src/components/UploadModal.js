import { html, React } from "../html.js";

const ALL_ROLES = ["employee", "hr", "finance", "engineering", "it", "legal", "manager", "admin"];

export function UploadModal({ open, jobs, onClose, onUpload }) {
  const [department, setDepartment] = React.useState("oncology");
  const [year, setYear] = React.useState("2025");
  const [roles, setRoles] = React.useState(["employee", "hr"]);
  const [error, setError] = React.useState("");
  const [busy, setBusy] = React.useState(false);
  const fileRef = React.useRef(null);

  if (!open) return null;

  const toggleRole = (r) => {
    setRoles((prev) => (prev.includes(r) ? prev.filter((x) => x !== r) : [...prev, r]));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const files = Array.from(fileRef.current?.files || []);
    if (!files.length) return;
    setError("");
    setBusy(true);
    try {
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f));
      fd.append("department", department);
      fd.append("year", year);
      roles.forEach((r) => fd.append("allowed_roles", r));
      await onUpload(fd);
    } catch (err) {
      setError(err.message || "Upload failed");
    } finally {
      setBusy(false);
    }
  };

  return html`
    <div className="modal-bg" onClick=${onClose}>
      <form
        className="modal"
        style=${{ width: "540px", maxHeight: "86vh", overflowY: "auto" }}
        onClick=${(e) => e.stopPropagation()}
        onSubmit=${handleSubmit}
      >
        <h3 style=${{ margin: 0 }}>Upload Documents (Sequential FIFO Queue + Dedup)</h3>
        <p style=${{ fontSize: "12px", color: "var(--mut)", margin: 0 }}>
          Select 1 or multiple files. Processed one-by-one; duplicates skipped automatically via metadata (filename, size, SHA-256).
        </p>
        ${error && html`<div className="err">${error}</div>`}
        <input ref=${fileRef} type="file" multiple required />
        <div style=${{ display: "flex", gap: "8px" }}>
          <input value=${department} onChange=${(e) => setDepartment(e.target.value)} placeholder="Department" style=${{ flex: 1 }} />
          <input value=${year} onChange=${(e) => setYear(e.target.value)} placeholder="Year" style=${{ width: "110px" }} />
        </div>
        <div className="roles-grid">
          ${ALL_ROLES.map((r) => html`
            <label key=${r} className="role-chk">
              <input type="checkbox" checked=${roles.includes(r)} onChange=${() => toggleRole(r)} />
              ${r}
            </label>
          `)}
        </div>
        <div style=${{ display: "flex", gap: "8px", justifyContent: "flex-end" }}>
          <button type="button" className="btn btn-g" onClick=${onClose}>Close</button>
          <button className="btn" type="submit" disabled=${busy}>
            ${busy ? "Uploading..." : "Enqueue Files"}
          </button>
        </div>

        ${jobs.length > 0 && html`
          <div style=${{ display: "flex", flexDirection: "column", gap: "6px" }}>
            ${jobs.map((j, i) => html`
              <div
                key=${j.id}
                className=${`step ${j.status === "stored" ? "done" : j.status === "skipped" ? "warn" : j.status === "failed" ? "bad" : "active"}`}
              >
                <strong>#${j.queue_pos || i + 1} ${j.filename}</strong> — <span className="badge mut">${j.status}</span> (Step ${j.step}/5)
                <div style=${{ fontSize: "11px", marginTop: "2px" }}>${j.detail}</div>
              </div>
            `)}
          </div>
        `}
      </form>
    </div>
  `;
}
