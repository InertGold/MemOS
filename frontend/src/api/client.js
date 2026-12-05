import axios from "axios";

/**
 * Axios instance configured for Vite dev proxy (/chat, /memory, /versions, /settings, /health)
 * and direct same-origin FastAPI serving in production builds.
 */
const api = axios.create({
  baseURL: "",
  timeout: 60000,
  headers: {
    "Content-Type": "application/json",
  },
});

/**
 * Extract a human-readable error message from an Axios/FastAPI error response.
 * @param {unknown} error
 * @returns {string}
 */
export function extractApiError(error) {
  if (!axios.isAxiosError(error)) {
    return error instanceof Error ? error.message : "Unexpected client error.";
  }

  if (!error.response) {
    if (error.code === "ECONNABORTED") {
      return "Request timed out waiting for the MemOS backend.";
    }
    return "Backend unreachable at http://localhost:8000. Verify FastAPI is running.";
  }

  const { status, data } = error.response;
  if (data && typeof data === "object") {
    if (typeof data.detail === "string") {
      return data.detail;
    }
    if (Array.isArray(data.detail)) {
      const formatted = data.detail
        .map((item) => {
          const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
          return loc ? `${loc}: ${item.msg}` : item.msg;
        })
        .filter(Boolean)
        .join("; ");
      if (formatted) return formatted;
    }
  }

  return `HTTP ${status}: ${error.response.statusText || "Request failed"}`;
}

/**
 * Determine whether an Axios error indicates the backend server is offline or unreachable.
 * @param {unknown} error
 * @returns {boolean}
 */
export function isNetworkOfflineError(error) {
  if (!axios.isAxiosError(error)) return false;
  if (!error.response) return true;
  return error.response.status >= 502 && error.response.status <= 504;
}

// ---------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------

/**
 * Check FastAPI readiness via GET /health.
 * @returns {Promise<{ status: string, phase: string }>}
 */
export async function checkHealth() {
  const { data } = await api.get("/health");
  return data;
}

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

/**
 * Send a user chat message through the MemOS Step 1-8 pipeline.
 * @param {string} message
 * @param {string | null} [branchId]
 * @param {string | null} [topicLabel]
 * @returns {Promise<{
 *   turn: number,
 *   reply: string,
 *   memory_id: string,
 *   version_id: string | null,
 *   branch_id: string,
 *   token_stats: {
 *     prompt_tokens: number,
 *     response_tokens: number,
 *     total_turn_tokens: number,
 *     user_message_tokens: number,
 *     active_memory_tokens: number,
 *     hot_count: number,
 *     warm_count: number,
 *     cold_count: number,
 *     archive_count: number,
 *     token_budget: number,
 *     budget_utilization: number,
 *     full_history_tokens: number,
 *     tokens_saved: number
 *   },
 *   page_faults: Array<{
 *     memory_id: string,
 *     score: number,
 *     breakdown: Record<string, number>,
 *     similarity: number,
 *     previous_tier: string,
 *     new_tier: string,
 *     raw_text: string | null,
 *     token_count: number,
 *     reason: string
 *   }>,
 *   decision_log: Array<{
 *     id: number | null,
 *     turn: number,
 *     action: string,
 *     memory_id: string | null,
 *     score: number | null,
 *     reason: string,
 *     timestamp: string
 *   }>
 * }>}
 */
export async function sendMessage(message, branchId = null, topicLabel = null) {
  const payload = { message };
  if (branchId && branchId.trim()) {
    payload.branch_id = branchId.trim();
  }
  if (topicLabel && topicLabel.trim()) {
    payload.topic_label = topicLabel.trim();
  }
  const { data } = await api.post("/chat/message", payload);
  return data;
}

// ---------------------------------------------------------------------------
// Memory Controls
// ---------------------------------------------------------------------------

/**
 * Fetch the live tier, score, and metadata listing for all memories.
 * @returns {Promise<{
 *   memories: Array<{
 *     memory_id: string,
 *     tier: "HOT" | "WARM" | "COLD" | "ARCHIVE",
 *     score: number,
 *     topic: string | null,
 *     pinned: boolean,
 *     created_turn: number,
 *     last_access_turn: number,
 *     access_count: number,
 *     token_count: number,
 *     score_breakdown: Record<string, number>
 *   }>,
 *   total_count: number,
 *   active_branch: string,
 *   current_turn: number,
 *   counts_by_tier: Record<string, number>
 * }>}
 */
export async function getMemoryState() {
  const { data } = await api.get("/memory/state");
  return data;
}

/**
 * Pin a memory to protect it from compression and eviction.
 * @param {string} id
 * @param {string | null} [reason]
 */
export async function pinMemory(id, reason = null) {
  const body = reason ? { reason } : undefined;
  const { data } = await api.post(`/memory/${encodeURIComponent(id)}/pin`, body);
  return data;
}

/**
 * Unpin a previously pinned memory so it participates in eviction normally.
 * @param {string} id
 * @param {string | null} [reason]
 */
export async function unpinMemory(id, reason = null) {
  const body = reason ? { reason } : undefined;
  const { data } = await api.post(`/memory/${encodeURIComponent(id)}/unpin`, body);
  return data;
}

/**
 * Force-evict a memory directly to ARCHIVE.
 * @param {string} id
 * @param {string | null} [reason]
 */
export async function evictMemory(id, reason = null) {
  const body = reason ? { reason } : undefined;
  const { data } = await api.post(`/memory/${encodeURIComponent(id)}/evict`, body);
  return data;
}

/**
 * Force-restore a COLD or ARCHIVE memory back into HOT active context.
 * @param {string} id
 * @param {string | null} [reason]
 */
export async function restoreMemory(id, reason = null) {
  const body = reason ? { reason } : undefined;
  const { data } = await api.post(`/memory/${encodeURIComponent(id)}/restore`, body);
  return data;
}

/**
 * Fetch the original verbatim raw_text and compressed summary for a memory.
 * @param {string} id
 * @returns {Promise<{
 *   memory_id: string,
 *   tier: "HOT" | "WARM" | "COLD" | "ARCHIVE",
 *   raw_text: string,
 *   summary: string | null,
 *   token_count: number
 * }>}
 */
export async function expandMemory(id) {
  const { data } = await api.get(`/memory/${encodeURIComponent(id)}/expand`);
  return data;
}

// ---------------------------------------------------------------------------
// Versioning
// ---------------------------------------------------------------------------

/**
 * Fetch commit timeline and branch metadata for a branch (defaults to active branch).
 * @param {string | null} [branchId]
 * @param {boolean} [includeAncestors]
 * @returns {Promise<{
 *   branch_id: string,
 *   head_version_id: string | null,
 *   versions: Array<{
 *     version_id: string,
 *     parent_version: string | null,
 *     branch_id: string,
 *     timestamp: string,
 *     topic_label: string | null,
 *     active_memories: string[],
 *     warm_memories: string[],
 *     decision_log: Array<{ action: string, memory: string | null, reason: string, score: number | null }>
 *   }>,
 *   branches: Array<{
 *     branch_id: string,
 *     parent_version: string | null,
 *     head_version_id: string | null,
 *     is_active: boolean,
 *     commit_count: number
 *   }>
 * }>}
 */
export async function getVersions(branchId = null, includeAncestors = false) {
  const params = {};
  if (branchId && branchId.trim()) {
    params.branch_id = branchId.trim();
  }
  if (includeAncestors) {
    params.include_ancestors = true;
  }
  const { data } = await api.get("/versions", { params });
  return data;
}

/**
 * Inspect a specific version commit manifest.
 * @param {string} id
 */
export async function getVersionDetail(id) {
  const { data } = await api.get(`/versions/${encodeURIComponent(id)}`);
  return data;
}

/**
 * Roll back SQLite and ChromaDB memory state to the specified version commit.
 * @param {string} id
 */
export async function rollbackVersion(id) {
  const { data } = await api.post(`/versions/${encodeURIComponent(id)}/rollback`);
  return data;
}

/**
 * Fork a new branch from the specified version commit and switch to it.
 * @param {string} id
 * @param {string} newBranchId
 */
export async function branchVersion(id, newBranchId) {
  const { data } = await api.post(`/versions/${encodeURIComponent(id)}/branch`, {
    new_branch_id: newBranchId,
  });
  return data;
}

// ---------------------------------------------------------------------------
// Providers
// ---------------------------------------------------------------------------

/**
 * Fetch sanitized provider configuration, active target, and masked key previews.
 */
export async function getProviderSettings() {
  const { data } = await api.get("/settings/providers");
  return data;
}

/**
 * Update Gemini settings, upsert/delete OpenAI-compatible profiles, or switch active provider.
 * @param {Record<string, unknown>} payload
 */
export async function updateProviderSettings(payload) {
  const { data } = await api.post("/settings/providers", payload);
  return data;
}

/**
 * Run a lightweight connectivity & key verification ping on the specified provider target.
 * @param {Record<string, unknown>} [payload]
 * @returns {Promise<{
 *   ok: boolean,
 *   provider_type: "gemini" | "openai_compatible",
 *   profile_id: string | null,
 *   model: string,
 *   detail: string,
 *   token_count: number | null,
 *   latency_ms: number | null
 * }>}
 */
export async function testProviderConnection(payload = {}) {
  const { data } = await api.post("/settings/providers/test", payload);
  return data;
}

export default api;
