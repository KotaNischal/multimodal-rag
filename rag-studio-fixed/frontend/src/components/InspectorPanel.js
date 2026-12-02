import { html } from "../html.js";

export function InspectorPanel({ doc }) {
  return html`
    <aside className="insp">
      <div className="hdr"><strong>Cited Evidence (Unstructured)</strong></div>
      <div className="scroll">
        ${!doc ? html`
          <p style=${{ color: "var(--mut)", fontSize: "13px" }}>
            Click any cited document pill inside a response to inspect its Unstructured chunk metadata, tables, and images.
          </p>
        ` : html`
          <div>
            <strong>${doc.source}</strong>
            <div>
              <span className="badge">${doc.partition}</span>
              <span className="badge mut">${(doc.allowed_roles || []).join(", ")}</span>
            </div>
            <br />
            ${(doc.chunks || []).slice(0, 40).map((c) => html`
              <div key=${c.id} className=${`chunk ${doc.highlighted_chunk_id === c.id ? "hl" : ""}`}>
                <div>
                  <span className="badge">${c.chunker}</span>
                  <span className="badge mut">${c.element_type}</span>
                  ${(c.content_types || []).map((ct) => html`
                    <span key=${ct} className="badge ok">${ct}</span>
                  `)}
                </div>
                <div style=${{ fontSize: "11px", color: "var(--mut)", margin: "4px 0" }}>
                  orig_elements: ${(c.orig_element_categories || []).join(", ")}
                </div>
                <div>${c.text}</div>
                ${(c.tables_html || []).map((t, idx) => html`
                  <div key=${idx} className="mm-box" dangerouslySetInnerHTML=${{ __html: t }} />
                `)}
                ${(c.images || []).map((im, idx) => html`
                  <img key=${idx} className="mm-img" src=${im.url || im.data_uri} alt=${im.alt || ""} />
                `)}
              </div>
            `)}
          </div>
        `}
      </div>
    </aside>
  `;
}
