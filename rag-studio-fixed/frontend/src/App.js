import { html, React } from "./html.js";
import * as api from "./api.js";
import { LoginView } from "./components/LoginView.js";
import { MessageCard } from "./components/MessageCard.js";
import { InspectorPanel } from "./components/InspectorPanel.js";
import { UploadModal } from "./components/UploadModal.js";
import { GeminiModal } from "./components/GeminiModal.js";

export function App() {
  const [user, setUser] = React.useState(null);
  const [accounts, setAccounts] = React.useState([]);
  const [gemini, setGemini] = React.useState({ configured: false });
  const [chats, setChats] = React.useState([]);
  const [activeChatId, setActiveChatId] = React.useState("");
  const [messages, setMessages] = React.useState([]);
  const [inspectedDoc, setInspectedDoc] = React.useState(null);
  const [view, setView] = React.useState("chat");
  const [library, setLibrary] = React.useState([]);
  const [mode, setMode] = React.useState("routed");
  const [scanType, setScanType] = React.useState("hybrid_rrf");
  const [question, setQuestion] = React.useState("");
  const [sending, setSending] = React.useState(false);
  const [showUpload, setShowUpload] = React.useState(false);
  const [showGemini, setShowGemini] = React.useState(false);
  const [jobs, setJobs] = React.useState([]);
  const [authError, setAuthError] = React.useState("");
  const [chatError, setChatError] = React.useState("");
  const pollRef = React.useRef(null);

  const loadWorkspace = React.useCallback(async () => {
    const listRes = await api.listChats();
    const chatList = listRes.chats || [];
    if (!chatList.length) {
      chatList.push(await api.createChat("Main Chat"));
    }
    setChats(chatList);
    setActiveChatId(chatList[0].id);
    const full = await api.getChat(chatList[0].id);
    setMessages(full.messages || []);
    setInspectedDoc(null);
    setView("chat");
  }, []);

  React.useEffect(() => {
    (async () => {
      try {
        const [accRes, gemRes] = await Promise.all([api.getDemoAccounts(), api.getGeminiStatus()]);
        setAccounts(accRes.accounts || []);
        setGemini(gemRes || { configured: false });
        if (api.getToken()) {
          try {
            const me = await api.getMe();
            setUser(me.user);
            await loadWorkspace();
          } catch {
            api.setToken("");
          }
        }
      } catch (err) {
        setAuthError(err.message || "Could not initialize app");
      }
    })();
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, [loadWorkspace]);

  const handleLogin = async (username, password) => {
    setAuthError("");
    try {
      const res = await api.loginUser(username, password);
      api.setToken(res.token);
      setUser(res.user);
      await loadWorkspace();
    } catch (err) {
      setAuthError(err.message || "Invalid credentials");
    }
  };

  const handleLogout = () => {
    api.setToken("");
    setUser(null);
    setChats([]);
    setMessages([]);
    setInspectedDoc(null);
  };

  const handleNewChat = async () => {
    const c = await api.createChat(`Chat ${chats.length + 1}`);
    setChats((prev) => [c, ...prev]);
    setActiveChatId(c.id);
    setMessages([]);
    setView("chat");
  };

  const handleSelectChat = async (cid) => {
    setActiveChatId(cid);
    setView("chat");
    const full = await api.getChat(cid);
    setMessages(full.messages || []);
  };

  const handleSend = async (e) => {
    e.preventDefault();
    const q = question.trim();
    if (!q || !activeChatId || sending) return;
    setQuestion("");
    setChatError("");
    setSending(true);
    try {
      await api.sendChatMessage(activeChatId, { question: q, mode, scan_type: scanType });
      const full = await api.getChat(activeChatId);
      setMessages(full.messages || []);
    } catch (err) {
      setChatError(err.message || "Request failed");
    } finally {
      setSending(false);
    }
  };

  const handleOpenLibrary = async () => {
    if (view === "lib") {
      setView("chat");
      return;
    }
    const res = await api.getLibrary();
    setLibrary(res.documents || []);
    setView("lib");
  };

  const handleInspect = async (did, cid = "") => {
    const doc = await api.getDocument(did, cid);
    setInspectedDoc(doc);
  };

  const handleUploadBatch = async (formData) => {
    const res = await api.uploadBatch(formData);
    const created = res.jobs || [];
    setJobs(created);
    const ids = new Set(created.map((j) => j.id));
    if (pollRef.current) clearInterval(pollRef.current);
    pollRef.current = setInterval(async () => {
      const all = await api.getJobs();
      const filtered = (all.jobs || []).filter((j) => ids.has(j.id));
      setJobs(filtered);
      const done = new Set(["stored", "skipped", "failed"]);
      if (filtered.length && filtered.every((j) => done.has(j.status))) {
        clearInterval(pollRef.current);
        pollRef.current = null;
        if (view === "lib") {
          const libRes = await api.getLibrary();
          setLibrary(libRes.documents || []);
        }
      }
    }, 300);
  };

  const handleSaveGeminiKey = async (key) => {
    const updated = await api.setGeminiKey(key);
    setGemini(updated);
  };

  if (!user) {
    return html`<${LoginView} accounts=${accounts} geminiStatus=${gemini} onLogin=${handleLogin} error=${authError} />`;
  }

  return html`
    <div className="app">
      <aside className="side">
        <div className="hdr">
          <strong>Chats</strong>
          <button className="btn" onClick=${handleNewChat}>+ New</button>
        </div>
        <div className="scroll">
          ${chats.map((c) => html`
            <div
              key=${c.id}
              className=${`chat-item ${c.id === activeChatId ? "active" : ""}`}
              onClick=${() => handleSelectChat(c.id)}
            >
              ${c.title}
            </div>
          `)}
        </div>
      </aside>

      <main className="main">
        <div className="top">
          <div style=${{ display: "flex", alignItems: "center", gap: "6px" }}>
            <span className="badge">${user.company.toUpperCase()}</span>
            <strong>${user.display_name}</strong>
            <span className="badge mut">${user.primary_role}</span>
            <button
              className=${`badge ${gemini.configured ? "ok" : "warn"}`}
              style=${{ border: "none", cursor: "pointer" }}
              onClick=${() => setShowGemini(true)}
            >
              ${gemini.configured ? (gemini.chat_model || "Gemini Connected") : "Gemini Key: Not Set ⚙"}
            </button>
          </div>
          <div style=${{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
            <select aria-label="Retrieval Mode" value=${mode} onChange=${(e) => setMode(e.target.value)}>
              <option value="routed">Routed (10M Shard)</option>
              <option value="vectorless">Vectorless</option>
              <option value="vector">Vector</option>
            </select>
            <select aria-label="Scan Type" value=${scanType} onChange=${(e) => setScanType(e.target.value)}>
              <option value="hybrid_rrf">Hybrid RRF</option>
              <option value="vector_only">Vector Only</option>
              <option value="mmr">MMR</option>
            </select>
            <button className="btn btn-g" onClick=${handleOpenLibrary}>
              ${view === "lib" ? "Back to Chat" : "Uploaded Library"}
            </button>
            <button className="btn" onClick=${() => { setJobs([]); setShowUpload(true); }}>
              Upload Docs
            </button>
            <a href="http://127.0.0.1:8002/" target="_blank" className="btn btn-g" style=${{ textDecoration: "none" }}>
              Observatory ↗
            </a>
            <button className="btn btn-g" onClick=${handleLogout}>Logout</button>
          </div>
        </div>

        ${view === "lib" ? html`
          <div className="msgs">
            <h3 style=${{ margin: 0 }}>${user.company.toUpperCase()} Uploaded Library</h3>
            ${library.length === 0 ? html`<p style=${{ color: "var(--mut)" }}>No uploaded documents yet.</p>` : library.map((d) => html`
              <div key=${d.id} className="chunk">
                <strong>${d.filename}</strong>
                <div>
                  <span className="badge mut">${d.partition}</span>
                  <span className="badge">${(d.allowed_roles || []).join(", ")}</span>
                  <span className=${`badge ${d.status === "stored" ? "ok" : "warn"}`}>${d.status}</span>
                  ${d.tables_count ? html`<span className="badge ok">${d.tables_count} tables</span>` : null}
                  ${d.images_count ? html`<span className="badge ok">${d.images_count} images</span>` : null}
                </div>
                ${d.doc_id && html`<button className="cit" onClick=${() => handleInspect(d.doc_id)}>Inspect Chunks</button>`}
              </div>
            `)}
          </div>
        ` : html`
          <div className="msgs">
            ${messages.map((m, i) => html`<${MessageCard} key=${i} message=${m} onInspect=${handleInspect} />`)}
            ${sending && html`<div className="msg assistant" style=${{ color: "var(--mut)" }}>Retrieving & verifying answer...</div>`}
            ${chatError && html`<div className="err">${chatError}</div>`}
          </div>
          <form className="comp" onSubmit=${handleSend}>
            <input
              value=${question}
              onChange=${(e) => setQuestion(e.target.value)}
              placeholder="Ask about YOLOv11 lung nodules, VGG16 CT scans, prompt security, or Sentinel-2..."
              disabled=${sending}
            />
            <button className="btn" type="submit" disabled=${sending}>
              ${sending ? "Sending..." : "Send"}
            </button>
          </form>
        `}
      </main>

      <${InspectorPanel} doc=${inspectedDoc} />
      <${UploadModal} open=${showUpload} jobs=${jobs} onClose=${() => setShowUpload(false)} onUpload=${handleUploadBatch} />
      <${GeminiModal} open=${showGemini} onClose=${() => setShowGemini(false)} onSave=${handleSaveGeminiKey} />
    </div>
  `;
}
