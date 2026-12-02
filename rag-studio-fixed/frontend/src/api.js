const TOKEN_KEY = "rag1_tok";

export function getToken() {
  return localStorage.getItem(TOKEN_KEY) || "";
}

export function setToken(tok) {
  if (tok) localStorage.setItem(TOKEN_KEY, tok);
  else localStorage.removeItem(TOKEN_KEY);
}

export async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const tok = getToken();
  if (tok) headers.set("Authorization", `Bearer ${tok}`);
  if (!(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(path, { ...options, headers });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json();
}

export const getDemoAccounts = () => api("/auth/demo-accounts");
export const getGeminiStatus = () => api("/api/gemini/status");
export const getMe = () => api("/auth/me");
export const loginUser = (username_or_email, password) =>
  api("/auth/login", { method: "POST", body: JSON.stringify({ username_or_email, password }) });
export const listChats = () => api("/chats");
export const createChat = (title) => api("/chats", { method: "POST", body: JSON.stringify({ title }) });
export const getChat = (cid) => api(`/chats/${cid}`);
export const sendChatMessage = (cid, payload) =>
  api(`/chats/${cid}/messages`, { method: "POST", body: JSON.stringify(payload) });
export const getLibrary = () => api("/library");
export const getDocument = (did, chunkId = "") =>
  api(`/documents/${did}${chunkId ? `?chunk_id=${encodeURIComponent(chunkId)}` : ""}`);
export const uploadBatch = (formData) => api("/documents/upload-batch", { method: "POST", body: formData });
export const getJobs = () => api("/jobs");
export const setGeminiKey = (api_key) =>
  api("/api/gemini/key", { method: "POST", body: JSON.stringify({ api_key }) });
