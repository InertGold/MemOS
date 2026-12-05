import { useMemo, useState } from "react";
import {
  ArchiveRestore,
  ChevronDown,
  ChevronRight,
  Database,
  Flame,
  Pin,
  PinOff,
  RefreshCw,
  Search,
  Trash2,
  Zap,
} from "lucide-react";
import {
  evictMemory,
  expandMemory,
  extractApiError,
  pinMemory,
  restoreMemory,
  unpinMemory,
} from "../api/client";
import {
  formatTimestamp,
  getActionStyle,
  getTierStyle,
  shortHash,
} from "./tierStyles";

const TIER_FILTERS = ["ALL", "HOT", "WARM", "COLD", "ARCHIVE"];

export default function MemoryPanel({
  memoryState,
  tokenStats,
  decisionLog,
  pageFaults,
  loading,
  onRefresh,
  onActionDecision,
}) {
  const [tierFilter, setTierFilter] = useState("ALL");
  const [searchQuery, setSearchQuery] = useState("");
  const [logTab, setLogTab] = useState("decisions"); // "decisions" | "page_faults"
  const [busyMap, setBusyMap] = useState({});
  const [expandedMap, setExpandedMap] = useState({});
  const [scoreDetailOpen, setScoreDetailOpen] = useState({});
  const [actionError, setActionError] = useState(null);

  const memories = memoryState?.memories || [];
  const countsByTier = memoryState?.counts_by_tier || {
    HOT: 0,
    WARM: 0,
    COLD: 0,
    ARCHIVE: 0,
  };

  // Compute active tokens & budget cleanly from latest token_stats or live memory list
  const budgetTelemetry = useMemo(() => {
    const budget = tokenStats?.token_budget || 2048;
    const liveActiveTokens = memories
      .filter((m) => m.tier === "HOT" || m.tier === "WARM")
      .reduce((sum, m) => sum + (m.token_count || 0), 0);

    const activeTokens =
      tokenStats?.active_memory_tokens != null
        ? tokenStats.active_memory_tokens
        : liveActiveTokens;
    const promptTokens =
      tokenStats?.prompt_tokens != null ? tokenStats.prompt_tokens : liveActiveTokens;
    const pct = Math.min(100, Math.round((promptTokens / Math.max(budget, 1)) * 100));
    const tokensSaved = tokenStats?.tokens_saved ?? 0;
    const fullHistoryTokens = tokenStats?.full_history_tokens ?? 0;
    const savingsPct =
      fullHistoryTokens > 0
        ? Math.round((tokensSaved / fullHistoryTokens) * 100)
        : 0;

    return {
      budget,
      activeTokens,
      promptTokens,
      pct,
      tokensSaved,
      fullHistoryTokens,
      savingsPct,
    };
  }, [memories, tokenStats]);

  const filteredMemories = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return [...memories]
      .filter((m) => tierFilter === "ALL" || m.tier === tierFilter)
      .filter((m) => {
        if (!q) return true;
        return (
          m.memory_id.toLowerCase().includes(q) ||
          (m.topic || "").toLowerCase().includes(q)
        );
      })
      .sort((a, b) => b.score - a.score);
  }, [memories, tierFilter, searchQuery]);

  async function runMemoryAction(memoryId, actionKey, fn) {
    setActionError(null);
    setBusyMap((prev) => ({ ...prev, [memoryId]: actionKey }));
    try {
      const res = await fn();
      if (res?.decision) {
        onActionDecision?.(res.decision);
      }
      await onRefresh?.();
    } catch (err) {
      setActionError(extractApiError(err));
    } finally {
      setBusyMap((prev) => {
        const next = { ...prev };
        delete next[memoryId];
        return next;
      });
    }
  }

  async function handleToggleExpand(memoryId) {
    if (expandedMap[memoryId]?.open) {
      setExpandedMap((prev) => ({
        ...prev,
        [memoryId]: { ...prev[memoryId], open: false },
      }));
      return;
    }

    setActionError(null);
    setBusyMap((prev) => ({ ...prev, [memoryId]: "expand" }));
    try {
      const data = await expandMemory(memoryId);
      setExpandedMap((prev) => ({
        ...prev,
        [memoryId]: {
          open: true,
          raw_text: data.raw_text,
          summary: data.summary,
          tier: data.tier,
          token_count: data.token_count,
        },
      }));
      onActionDecision?.({
        id: null,
        turn: memoryState?.current_turn ?? 0,
        action: "expand",
        memory_id: memoryId,
        score: null,
        reason: `Expanded memory ${shortHash(memoryId, 10)} to inspect original verbatim text.`,
        timestamp: new Date().toISOString(),
      });
    } catch (err) {
      setActionError(extractApiError(err));
    } finally {
      setBusyMap((prev) => {
        const next = { ...prev };
        delete next[memoryId];
        return next;
      });
    }
  }

  const meterColor =
    budgetTelemetry.pct >= 90
      ? "bg-rose-500"
      : budgetTelemetry.pct >= 72
      ? "bg-amber-400"
      : "bg-emerald-500";

  return (
    <div className="flex flex-col h-full min-h-0 bg-zinc-950">
      {/* 1. Token Budget Meter */}
      <div className="shrink-0 p-3 border-b border-zinc-800 bg-zinc-900/40 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-semibold text-zinc-200 tracking-tight">
              Token Budget
            </span>
            <span className="text-[11px] tabular-mono text-zinc-400">
              {budgetTelemetry.promptTokens.toLocaleString()} /{" "}
              {budgetTelemetry.budget.toLocaleString()}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-[11px] tabular-mono text-zinc-300">
              {budgetTelemetry.pct}%
            </span>
            <button
              type="button"
              onClick={onRefresh}
              disabled={loading}
              className="p-1 rounded border border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-100 hover:border-zinc-700 cursor-pointer transition-colors"
              title="Refresh memory state"
              aria-label="Refresh memory state"
            >
              <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        {/* Progress Bar */}
        <div className="h-1.5 w-full rounded-sm bg-zinc-800 overflow-hidden">
          <div
            className={`h-full ${meterColor} transition-all duration-200`}
            style={{ width: `${budgetTelemetry.pct}%` }}
          />
        </div>

        {/* Tokens Saved + Tier Counts */}
        <div className="flex items-center justify-between gap-2 flex-wrap text-[11px] tabular-mono">
          <div className="flex items-center gap-1.5">
            <span className="text-zinc-500">Saved:</span>
            <span className="text-emerald-400 font-medium">
              {budgetTelemetry.tokensSaved.toLocaleString()} tok
            </span>
            {budgetTelemetry.savingsPct > 0 && (
              <span className="text-zinc-500">({budgetTelemetry.savingsPct}%)</span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {["HOT", "WARM", "COLD", "ARCHIVE"].map((tier) => {
              const st = getTierStyle(tier);
              return (
                <span
                  key={tier}
                  className={`inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-[10px] ${st.badge}`}
                >
                  {tier[0]}:{countsByTier[tier] ?? 0}
                </span>
              );
            })}
          </div>
        </div>
      </div>

      {/* 2. Tiered Memory Inspector */}
      <div className="flex-1 min-h-0 flex flex-col border-b border-zinc-800">
        {/* Filter + Search Bar */}
        <div className="shrink-0 px-3 py-2 border-b border-zinc-800 bg-zinc-950 flex flex-col gap-1.5">
          <div className="flex items-center justify-between gap-1.5 flex-wrap">
            <div className="flex items-center gap-1">
              {TIER_FILTERS.map((tier) => {
                const active = tierFilter === tier;
                return (
                  <button
                    key={tier}
                    type="button"
                    onClick={() => setTierFilter(tier)}
                    className={`px-2 py-0.5 rounded-sm border text-[10px] tabular-mono cursor-pointer transition-colors ${
                      active
                        ? "border-zinc-600 bg-zinc-800 text-zinc-100"
                        : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {tier}
                  </button>
                );
              })}
            </div>
            <span className="text-[10px] tabular-mono text-zinc-500">
              {filteredMemories.length} / {memories.length}
            </span>
          </div>

          <div className="relative">
            <Search className="h-3 w-3 text-zinc-500 absolute left-2 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter by topic or memory_id..."
              className="h-7 w-full rounded border border-zinc-800 bg-zinc-900 pl-7 pr-2 text-[11px] tabular-mono text-zinc-200 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-600"
            />
          </div>
        </div>

        {actionError && (
          <div className="mx-3 mt-2 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] tabular-mono text-rose-300 flex items-center justify-between gap-2">
            <span className="truncate">{actionError}</span>
            <button
              type="button"
              onClick={() => setActionError(null)}
              className="text-rose-200 underline cursor-pointer shrink-0"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Scrollable Memory Cards */}
        <div className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-2">
          {filteredMemories.length === 0 ? (
            <div className="h-full min-h-[120px] flex flex-col items-center justify-center text-center px-4 text-zinc-500">
              <Database className="h-5 w-5 mb-1.5 text-zinc-600" />
              <p className="text-[12px] text-zinc-400">
                {memories.length === 0
                  ? "No memory units stored yet."
                  : "No memories match the active filter."}
              </p>
              <p className="text-[11px] text-zinc-600 mt-0.5">
                Send a message in Agent Session to populate tiered memory.
              </p>
            </div>
          ) : (
            filteredMemories.map((mem) => {
              const tierStyle = getTierStyle(mem.tier);
              const busy = busyMap[mem.memory_id];
              const expanded = expandedMap[mem.memory_id];
              const showBreakdown = Boolean(scoreDetailOpen[mem.memory_id]);

              return (
                <div
                  key={mem.memory_id}
                  className="rounded-md border border-zinc-800 bg-zinc-900/60 p-2.5 space-y-2 hover:border-zinc-700 transition-colors"
                >
                  {/* Top Row: Tier Badge, Topic, Score */}
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
                      <span
                        className={`inline-flex items-center rounded-sm border px-1.5 py-0.5 text-[10px] font-semibold tabular-mono ${tierStyle.badge}`}
                      >
                        {mem.tier}
                      </span>
                      {mem.pinned && (
                        <span className="inline-flex items-center gap-0.5 rounded-sm border border-zinc-600 bg-zinc-800 px-1.5 py-0.5 text-[10px] tabular-mono text-zinc-200">
                          <Pin className="h-2.5 w-2.5" />
                          PIN
                        </span>
                      )}
                      <span className="text-[12px] font-medium text-zinc-100 truncate">
                        {mem.topic || "unlabeled"}
                      </span>
                    </div>

                    <button
                      type="button"
                      onClick={() =>
                        setScoreDetailOpen((prev) => ({
                          ...prev,
                          [mem.memory_id]: !prev[mem.memory_id],
                        }))
                      }
                      className="inline-flex items-center gap-1 text-[11px] tabular-mono text-zinc-200 hover:text-white cursor-pointer shrink-0"
                      title="Toggle score breakdown"
                    >
                      <span>{mem.score.toFixed(3)}</span>
                      {showBreakdown ? (
                        <ChevronDown className="h-3 w-3 text-zinc-500" />
                      ) : (
                        <ChevronRight className="h-3 w-3 text-zinc-500" />
                      )}
                    </button>
                  </div>

                  {/* Metadata Line */}
                  <div className="flex items-center justify-between gap-2 text-[10px] tabular-mono text-zinc-500">
                    <span title={mem.memory_id}>id:{shortHash(mem.memory_id, 12)}</span>
                    <div className="flex items-center gap-2">
                      <span>acc:{mem.access_count}</span>
                      <span>{mem.token_count} tok</span>
                      <span>
                        t:{mem.created_turn}→{mem.last_access_turn}
                      </span>
                    </div>
                  </div>

                  {/* Optional Score Breakdown */}
                  {showBreakdown && mem.score_breakdown && (
                    <div className="grid grid-cols-4 gap-1 rounded border border-zinc-800 bg-zinc-950 p-1.5 text-[10px] tabular-mono text-zinc-400">
                      <div>
                        <div className="text-zinc-500">recency</div>
                        <div className="text-zinc-200">
                          {(mem.score_breakdown.recency ?? 0).toFixed(2)}
                        </div>
                      </div>
                      <div>
                        <div className="text-zinc-500">freq</div>
                        <div className="text-zinc-200">
                          {(mem.score_breakdown.frequency ?? 0).toFixed(2)}
                        </div>
                      </div>
                      <div>
                        <div className="text-zinc-500">relev</div>
                        <div className="text-zinc-200">
                          {(mem.score_breakdown.relevance ?? 0).toFixed(2)}
                        </div>
                      </div>
                      <div>
                        <div className="text-zinc-500">pin</div>
                        <div className="text-zinc-200">
                          {(mem.score_breakdown.pin_bonus ?? 0).toFixed(2)}
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Action Controls */}
                  <div className="flex items-center gap-1 flex-wrap pt-0.5">
                    <button
                      type="button"
                      disabled={Boolean(busy)}
                      onClick={() =>
                        runMemoryAction(
                          mem.memory_id,
                          mem.pinned ? "unpin" : "pin",
                          () =>
                            mem.pinned
                              ? unpinMemory(mem.memory_id)
                              : pinMemory(mem.memory_id)
                        )
                      }
                      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-medium cursor-pointer transition-colors disabled:opacity-40 ${
                        mem.pinned
                          ? "border-zinc-600 bg-zinc-800 text-zinc-100 hover:bg-zinc-700"
                          : "border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
                      }`}
                    >
                      {mem.pinned ? (
                        <>
                          <PinOff className="h-2.5 w-2.5" />
                          Unpin
                        </>
                      ) : (
                        <>
                          <Pin className="h-2.5 w-2.5" />
                          Pin
                        </>
                      )}
                    </button>

                    <button
                      type="button"
                      disabled={Boolean(busy) || mem.tier === "ARCHIVE"}
                      onClick={() =>
                        runMemoryAction(mem.memory_id, "evict", () =>
                          evictMemory(mem.memory_id)
                        )
                      }
                      className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 text-[10px] font-medium text-zinc-300 hover:border-amber-500/40 hover:text-amber-300 disabled:opacity-35 cursor-pointer transition-colors"
                    >
                      <Trash2 className="h-2.5 w-2.5" />
                      Evict
                    </button>

                    <button
                      type="button"
                      disabled={Boolean(busy) || mem.tier === "HOT"}
                      onClick={() =>
                        runMemoryAction(mem.memory_id, "restore", () =>
                          restoreMemory(mem.memory_id)
                        )
                      }
                      className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 text-[10px] font-medium text-zinc-300 hover:border-emerald-500/40 hover:text-emerald-300 disabled:opacity-35 cursor-pointer transition-colors"
                    >
                      <ArchiveRestore className="h-2.5 w-2.5" />
                      Restore
                    </button>

                    <button
                      type="button"
                      disabled={Boolean(busy)}
                      onClick={() => handleToggleExpand(mem.memory_id)}
                      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-medium cursor-pointer transition-colors ml-auto ${
                        expanded?.open
                          ? "border-sky-500/40 bg-sky-500/10 text-sky-300"
                          : "border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
                      }`}
                    >
                      {expanded?.open ? (
                        <ChevronDown className="h-2.5 w-2.5" />
                      ) : (
                        <ChevronRight className="h-2.5 w-2.5" />
                      )}
                      {expanded?.open ? "Hide Raw" : "Expand"}
                    </button>
                  </div>

                  {/* Expanded Verbatim vs Summary Comparison */}
                  {expanded?.open && (
                    <div className="mt-1.5 rounded border border-zinc-800 bg-zinc-950 p-2 space-y-2">
                      <div>
                        <div className="text-[10px] tabular-mono text-zinc-400 mb-1 flex items-center justify-between">
                          <span>VERBATIM RAW TEXT</span>
                          <span>{expanded.token_count} tok</span>
                        </div>
                        <pre className="text-[11px] tabular-mono text-zinc-200 whitespace-pre-wrap break-words max-h-36 overflow-y-auto leading-relaxed">
                          {expanded.raw_text}
                        </pre>
                      </div>
                      <div className="pt-1.5 border-t border-zinc-800">
                        <div className="text-[10px] tabular-mono text-sky-400 mb-1">
                          COMPRESSED SUMMARY (WARM)
                        </div>
                        {expanded.summary ? (
                          <p className="text-[11px] text-zinc-300 whitespace-pre-wrap break-words leading-relaxed">
                            {expanded.summary}
                          </p>
                        ) : (
                          <p className="text-[11px] tabular-mono text-zinc-500">
                            No compressed summary generated yet (memory has not entered WARM).
                          </p>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* 3. Tabbed Observability Logs */}
      <div className="h-56 shrink-0 flex flex-col bg-zinc-950">
        <div className="shrink-0 h-8 px-3 border-b border-zinc-800 bg-zinc-900/50 flex items-center justify-between">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setLogTab("decisions")}
              className={`px-2 py-0.5 rounded-sm text-[11px] font-medium cursor-pointer transition-colors ${
                logTab === "decisions"
                  ? "bg-zinc-800 text-zinc-100 border border-zinc-700"
                  : "text-zinc-400 hover:text-zinc-200 border border-transparent"
              }`}
            >
              Decision Log{" "}
              <span className="tabular-mono text-zinc-400">({decisionLog.length})</span>
            </button>
            <button
              type="button"
              onClick={() => setLogTab("page_faults")}
              className={`px-2 py-0.5 rounded-sm text-[11px] font-medium cursor-pointer transition-colors inline-flex items-center gap-1 ${
                logTab === "page_faults"
                  ? "bg-zinc-800 text-zinc-100 border border-zinc-700"
                  : "text-zinc-400 hover:text-zinc-200 border border-transparent"
              }`}
            >
              <Zap className="h-3 w-3 text-amber-400" />
              Page Faults{" "}
              <span className="tabular-mono text-zinc-400">({pageFaults.length})</span>
            </button>
          </div>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto p-2 space-y-1.5">
          {logTab === "decisions" ? (
            decisionLog.length === 0 ? (
              <div className="h-full flex items-center justify-center text-[11px] tabular-mono text-zinc-500">
                No eviction, compression, or control decisions logged yet.
              </div>
            ) : (
              decisionLog.map((entry, idx) => (
                <div
                  key={`${entry.id ?? idx}-${entry.timestamp}-${entry.action}`}
                  className="rounded border border-zinc-800/80 bg-zinc-900/40 px-2 py-1.5 space-y-0.5"
                >
                  <div className="flex items-center justify-between gap-2 text-[10px] tabular-mono">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span
                        className={`rounded-sm border px-1 py-0.2 font-semibold uppercase ${getActionStyle(
                          entry.action
                        )}`}
                      >
                        {entry.action}
                      </span>
                      {entry.memory_id && (
                        <span className="text-zinc-300 truncate">
                          {shortHash(entry.memory_id, 10)}
                        </span>
                      )}
                      {entry.score != null && (
                        <span className="text-zinc-400">
                          score:{Number(entry.score).toFixed(3)}
                        </span>
                      )}
                    </div>
                    <span className="text-zinc-500 shrink-0">
                      t#{entry.turn} · {formatTimestamp(entry.timestamp)}
                    </span>
                  </div>
                  <p className="text-[11px] text-zinc-300 leading-snug">{entry.reason}</p>
                </div>
              ))
            )
          ) : pageFaults.length === 0 ? (
            <div className="h-full flex items-center justify-center text-[11px] tabular-mono text-zinc-500">
              No semantic page faults triggered in this session yet.
            </div>
          ) : (
            pageFaults.map((pf, idx) => (
              <div
                key={`${pf.memory_id}-${idx}`}
                className="rounded border border-amber-500/20 bg-amber-500/5 px-2 py-1.5 space-y-1"
              >
                <div className="flex items-center justify-between gap-2 text-[10px] tabular-mono">
                  <div className="flex items-center gap-1.5">
                    <Flame className="h-3 w-3 text-amber-400" />
                    <span className="text-zinc-200 font-medium">
                      {shortHash(pf.memory_id, 10)}
                    </span>
                    <span className="text-zinc-400">
                      {pf.previous_tier} → {pf.new_tier}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 text-zinc-400">
                    <span>sim:{Number(pf.similarity).toFixed(3)}</span>
                    <span>score:{Number(pf.score).toFixed(3)}</span>
                    <span>{pf.token_count} tok</span>
                  </div>
                </div>
                <p className="text-[11px] text-zinc-300 leading-snug">{pf.reason}</p>
                {pf.raw_text && (
                  <p className="text-[10px] tabular-mono text-zinc-500 line-clamp-2">
                    {pf.raw_text}
                  </p>
                )}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
