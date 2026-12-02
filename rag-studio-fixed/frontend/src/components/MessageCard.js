import { html } from "../html.js";

export function MessageCard({ message, onInspect }) {
  const md = message.metadata || {};
  const isAssistant = message.role === "assistant";
  const tables = md.tables || [];
  const images = md.images || [];
  const citations = md.citations || [];

  return html`
    <div className=${`msg ${message.role}`}>
      <div style=${{ whiteSpace: "pre-wrap" }}>${message.content}</div>
      ${isAssistant && html`
        <div>
          <span className="badge mut">${md.mode}/${md.scan_type}</span>
          ${md.trace?.history_turns_used ? html`
            <span className="badge">History (${md.trace.history_turns_used} msgs)</span>
          ` : null}
          ${md.grounding != null ? html`
            <span className="badge ok">Grounding ${Math.round(md.grounding * 100)}%</span>
          ` : null}
          ${md.quality && md.quality.quality_score != null ? html`
            <span className=${`badge ${md.quality.verdict === "pass" ? "ok" : "warn"}`}>
              Quality ${Math.round(md.quality.quality_score * 100)}%${md.quality.attempts && md.quality.attempts.length > 1 ? ` · ${md.quality.attempts.length} tries` : ""}
            </span>
          ` : null}
          ${md.generator === "extractive_fallback" ? html`
            <span className="badge warn">Fallback answer (LLM unavailable)</span>
          ` : null}
          <span className=${`badge ${(md.latency_ms ?? 0) <= 200 ? "ok" : "warn"}`}>
            ${md.latency_ms ?? 0} ms
          </span>
          ${md.cache_hit ? html`<span className="badge ok">Cache Hit</span>` : null}
        </div>

        ${tables.map((t, idx) => html`
          <div key=${idx} className="mm-box">
            <div style=${{ fontSize: "11px", fontWeight: 600, color: "var(--mut)", marginBottom: "4px" }}>
              Retrieved Table — ${t.source}
            </div>
            <div dangerouslySetInnerHTML=${{ __html: t.html }} />
          </div>
        `)}

        ${images.length > 0 && html`
          <div className=${images.length > 1 ? "mm-grid" : ""}>
            ${images.map((im, idx) => html`
              <div key=${idx} className="mm-box" style=${{ marginTop: images.length > 1 ? "0" : "10px" }}>
                <div style=${{ fontSize: "11px", fontWeight: 600, color: "var(--mut)", wordBreak: "break-all" }}>
                  ${im.source}
                </div>
                <img className="mm-img" src=${im.url || im.data_uri} alt=${im.alt || "Figure"} />
                <div style=${{ fontSize: "11px", color: "var(--mut)", marginTop: "4px" }}>
                  ${im.caption || im.alt}
                </div>
              </div>
            `)}
          </div>
        `}

        <div>
          ${citations.map((c) => html`
            <button
              key=${`${c.doc_id}-${c.chunk_id}`}
              className="cit"
              onClick=${() => onInspect(c.doc_id, c.chunk_id)}
            >
              ${c.source} ${(c.content_types || []).length ? `[${c.content_types.join("+")}]` : ""}
            </button>
          `)}
        </div>
      `}
    </div>
  `;
}
