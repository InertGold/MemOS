import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowUp,
  Clock,
  Cpu,
  GitCommitHorizontal,
  Loader2,
  Tag,
  Terminal,
  Zap,
} from "lucide-react";
import { extractApiError, sendMessage } from "../api/client";
import { shortHash } from "./tierStyles";

export default function ChatWindow({
  activeBranch,
  backendStatus,
  onTurnResponse,
  messages,
  setMessages,
}) {
  const [input, setInput] = useState("");
  const [topicLabel, setTopicLabel] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState(null);
  const endRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  async function handleSend(e) {
    e?.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;

    setError(null);
    const optimisticId = `user-${Date.now()}`;
    const userMsg = {
      id: optimisticId,
      role: "user",
      content: trimmed,
      topicLabel: topicLabel.trim() || null,
      branchId: activeBranch,
      timestamp: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setSending(true);

    const startedAt = performance.now();
    try {
      const response = await sendMessage(
        trimmed,
        activeBranch || null,
        topicLabel.trim() || null
      );
      const latencyMs = Math.round(performance.now() - startedAt);

      const assistantMsg = {
        id: `assistant-${response.turn}-${Date.now()}`,
        role: "assistant",
        content: response.reply,
        turn: response.turn,
        memoryId: response.memory_id,
        versionId: response.version_id,
        branchId: response.branch_id,
        latencyMs,
        tokenStats: response.token_stats,
        pageFaults: response.page_faults || [],
        decisionLog: response.decision_log || [],
        timestamp: new Date().toISOString(),
      };

      setMessages((prev) => [
        ...prev.map((m) =>
          m.id === optimisticId ? { ...m, turn: response.turn } : m
        ),
        assistantMsg,
      ]);
      setTopicLabel("");
      onTurnResponse?.(response);
    } catch (err) {
      setError(extractApiError(err));
      // Restore draft so user does not lose input on transient/config error
      setMessages((prev) => prev.filter((m) => m.id !== optimisticId));
      setInput(trimmed);
    } finally {
      setSending(false);
      textareaRef.current?.focus();
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  }

  return (
    <section className="flex flex-col h-full min-h-0 bg-zinc-950">
      {/* Sub-header bar */}
      <div className="h-9 shrink-0 px-3 border-b border-zinc-800 bg-zinc-950 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Terminal className="h-3.5 w-3.5 text-zinc-400" />
          <span className="text-[12px] font-semibold tracking-tight text-zinc-200">
            Agent Session
          </span>
          <span className="text-[11px] tabular-mono text-zinc-500">
            branch:{activeBranch || "main"}
          </span>
        </div>
        <span className="text-[11px] tabular-mono text-zinc-500">
          {messages.length} msg{messages.length === 1 ? "" : "s"}
        </span>
      </div>

      {/* Scrollable Conversation Stream */}
      <div className="flex-1 min-h-0 overflow-y-auto px-3 py-3 space-y-2.5">
        {messages.length === 0 ? (
          <div className="h-full flex items-center justify-center">
            <div className="max-w-md w-full rounded-md border border-zinc-800 bg-zinc-900/50 p-4 space-y-2.5">
              <div className="flex items-center gap-2 text-zinc-200">
                <Cpu className="h-4 w-4 text-zinc-400" />
                <h3 className="text-[13px] font-semibold tracking-tight">
                  MemOS Managed Context Session
                </h3>
              </div>
              <p className="text-[12px] text-zinc-400 leading-relaxed">
                Every message passes through MemOS semantic paging, adaptive scoring,
                budget eviction, and Git-style version commits before reaching the active
                model provider.
              </p>
              <div className="pt-1 grid grid-cols-1 gap-1.5 text-[11px] tabular-mono text-zinc-400">
                <button
                  type="button"
                  onClick={() => {
                    setInput(
                      "Architecture decision: We chose PostgreSQL 16 for JSONB indexing and strict ACID transactions."
                    );
                    setTopicLabel("database");
                    textareaRef.current?.focus();
                  }}
                  className="text-left rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 hover:border-zinc-700 hover:text-zinc-200 cursor-pointer transition-colors"
                >
                  + Seed decision: PostgreSQL 16 + JSONB (topic: database)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setInput(
                      "Security policy: All REST endpoints validate JWT RS256 bearer tokens with 900s TTL."
                    );
                    setTopicLabel("auth");
                    textareaRef.current?.focus();
                  }}
                  className="text-left rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 hover:border-zinc-700 hover:text-zinc-200 cursor-pointer transition-colors"
                >
                  + Seed policy: JWT RS256 900s TTL (topic: auth)
                </button>
              </div>
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === "user";
            return (
              <article
                key={msg.id}
                className={`rounded-md border px-3 py-2.5 ${
                  isUser
                    ? "border-zinc-800 bg-zinc-900/80 ml-4 sm:ml-10"
                    : "border-zinc-800 bg-zinc-900/35 mr-2 sm:mr-6"
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <div className="flex items-center gap-2">
                    <span
                      className={`text-[11px] font-bold tabular-mono ${
                        isUser ? "text-zinc-200" : "text-emerald-400"
                      }`}
                    >
                      {isUser ? "USER" : "MEMOS"}
                    </span>
                    {msg.turn != null && (
                      <span className="text-[10px] tabular-mono text-zinc-500">
                        turn #{msg.turn}
                      </span>
                    )}
                    {msg.topicLabel && (
                      <span className="inline-flex items-center gap-1 rounded-sm border border-zinc-700 bg-zinc-800/80 px-1.5 py-0.5 text-[10px] tabular-mono text-zinc-300">
                        <Tag className="h-2.5 w-2.5 text-zinc-400" />
                        {msg.topicLabel}
                      </span>
                    )}
                  </div>
                  {msg.branchId && (
                    <span className="text-[10px] tabular-mono text-zinc-500">
                      {msg.branchId}
                    </span>
                  )}
                </div>

                <div className="text-[13px] leading-[1.55] text-zinc-100 whitespace-pre-wrap break-words max-w-[78ch]">
                  {msg.content}
                </div>

                {/* Assistant Monospace Telemetry Chips */}
                {!isUser && (
                  <div className="mt-2.5 pt-2 border-t border-zinc-800/80 flex flex-wrap items-center gap-1.5">
                    {msg.tokenStats && (
                      <>
                        <span
                          className="inline-flex items-center gap-1 rounded-sm border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 text-[10px] tabular-mono text-zinc-300"
                          title={`Prompt: ${msg.tokenStats.prompt_tokens} | Response: ${msg.tokenStats.response_tokens}`}
                        >
                          <Cpu className="h-2.5 w-2.5 text-zinc-500" />
                          {msg.tokenStats.total_turn_tokens} tok
                          <span className="text-zinc-500">
                            ({msg.tokenStats.prompt_tokens}p/{msg.tokenStats.response_tokens}r)
                          </span>
                        </span>
                        {msg.tokenStats.tokens_saved > 0 && (
                          <span className="inline-flex items-center rounded-sm border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] tabular-mono text-emerald-400">
                            -{msg.tokenStats.tokens_saved} saved
                          </span>
                        )}
                      </>
                    )}

                    {msg.latencyMs != null && (
                      <span className="inline-flex items-center gap-1 rounded-sm border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 text-[10px] tabular-mono text-zinc-400">
                        <Clock className="h-2.5 w-2.5 text-zinc-500" />
                        {msg.latencyMs}ms
                      </span>
                    )}

                    {msg.versionId && (
                      <span
                        className="inline-flex items-center gap-1 rounded-sm border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 text-[10px] tabular-mono text-zinc-400"
                        title={msg.versionId}
                      >
                        <GitCommitHorizontal className="h-2.5 w-2.5 text-zinc-500" />
                        {shortHash(msg.versionId, 12)}
                      </span>
                    )}

                    {msg.pageFaults?.length > 0 && (
                      <span className="inline-flex items-center gap-1 rounded-sm border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-[10px] tabular-mono text-amber-400">
                        <Zap className="h-2.5 w-2.5" />
                        {msg.pageFaults.length} page fault
                        {msg.pageFaults.length > 1 ? "s" : ""}
                      </span>
                    )}
                  </div>
                )}
              </article>
            );
          })
        )}

        {sending && (
          <div className="rounded-md border border-zinc-800 bg-zinc-900/40 px-3 py-2.5 mr-6 flex items-center gap-2 text-[12px] tabular-mono text-zinc-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-zinc-300" />
            <span>Executing Step 1-8 MemOS pipeline (embed, page-fault, evict, generate, commit)...</span>
          </div>
        )}
        <div ref={endRef} />
      </div>

      {/* Inline Error Banner */}
      {error && (
        <div className="mx-3 mb-2 rounded border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300 flex items-start gap-2">
          <AlertCircle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
          <span className="tabular-mono flex-1 break-words">{error}</span>
          <button
            type="button"
            onClick={() => setError(null)}
            className="text-rose-300 hover:text-rose-100 cursor-pointer text-[10px] underline"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Composer Bar */}
      <form
        onSubmit={handleSend}
        className="shrink-0 border-t border-zinc-800 bg-zinc-950 p-2.5 space-y-2"
      >
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5 rounded border border-zinc-800 bg-zinc-900 px-2 h-7 w-48 sm:w-56">
            <Tag className="h-3 w-3 text-zinc-500 shrink-0" />
            <input
              type="text"
              value={topicLabel}
              onChange={(e) => setTopicLabel(e.target.value)}
              placeholder="topic_label (optional)"
              className="w-full bg-transparent text-[11px] tabular-mono text-zinc-200 placeholder:text-zinc-600 focus:outline-none"
            />
          </div>
          <span className="text-[10px] tabular-mono text-zinc-500 hidden sm:inline">
            Enter to send · Shift+Enter for newline
          </span>
        </div>

        <div className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={sending || backendStatus === "offline"}
            placeholder={
              backendStatus === "offline"
                ? "Backend offline — start FastAPI on port 8000..."
                : "Send message through MemOS managed memory..."
            }
            className="flex-1 rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-2 text-[13px] text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-600 resize-none disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={sending || !input.trim() || backendStatus === "offline"}
            className="h-9 px-3 rounded-md border border-zinc-700 bg-zinc-100 text-zinc-950 text-[12px] font-semibold hover:bg-zinc-200 disabled:opacity-40 disabled:bg-zinc-800 disabled:text-zinc-500 disabled:border-zinc-800 cursor-pointer transition-colors inline-flex items-center gap-1.5 shrink-0"
          >
            {sending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <ArrowUp className="h-3.5 w-3.5" />
            )}
            <span>Send</span>
          </button>
        </div>
      </form>
    </section>
  );
}
