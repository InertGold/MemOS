import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Database,
  GitBranch,
  Loader2,
  MessageSquare,
  RefreshCw,
} from "lucide-react";
import {
  checkHealth,
  extractApiError,
  getMemoryState,
  getProviderSettings,
  getVersions,
  isNetworkOfflineError,
} from "./api/client";
import ChatWindow from "./components/ChatWindow";
import MemoryPanel from "./components/MemoryPanel";
import ProviderBar from "./components/ProviderBar";
import VersionHistory from "./components/VersionHistory";

export default function App() {
  const [backendStatus, setBackendStatus] = useState("checking"); // "checking" | "online" | "offline"
  const [initialLoading, setInitialLoading] = useState(true);
  const [globalError, setGlobalError] = useState(null);

  const [providerSettings, setProviderSettings] = useState(null);
  const [memoryState, setMemoryState] = useState(null);
  const [versionTimeline, setVersionTimeline] = useState(null);

  const [activeBranch, setActiveBranch] = useState("main");
  const [includeAncestors, setIncludeAncestors] = useState(false);

  const [messages, setMessages] = useState([]);
  const [tokenStats, setTokenStats] = useState(null);
  const [decisionLog, setDecisionLog] = useState([]);
  const [pageFaults, setPageFaults] = useState([]);

  const [inspectorTab, setInspectorTab] = useState("memory"); // "memory" | "versions"
  const [mobilePane, setMobilePane] = useState("chat"); // "chat" | "memory" | "versions"
  const [memoryLoading, setMemoryLoading] = useState(false);
  const [versionsLoading, setVersionsLoading] = useState(false);

  const refreshMemoryState = useCallback(async () => {
    setMemoryLoading(true);
    try {
      const state = await getMemoryState();
      setMemoryState(state);
      if (state?.active_branch) {
        setActiveBranch(state.active_branch);
      }
      return state;
    } catch (err) {
      if (isNetworkOfflineError(err)) {
        setBackendStatus("offline");
      }
      throw err;
    } finally {
      setMemoryLoading(false);
    }
  }, []);

  const refreshVersions = useCallback(
    async (branchOverride = null, ancestorsOverride = null) => {
      setVersionsLoading(true);
      try {
        const targetBranch = branchOverride ?? activeBranch;
        const ancestors = ancestorsOverride ?? includeAncestors;
        const timeline = await getVersions(targetBranch, ancestors);
        setVersionTimeline(timeline);
        return timeline;
      } catch (err) {
        if (isNetworkOfflineError(err)) {
          setBackendStatus("offline");
        }
        throw err;
      } finally {
        setVersionsLoading(false);
      }
    },
    [activeBranch, includeAncestors]
  );

  const bootstrapConsole = useCallback(async () => {
    setBackendStatus("checking");
    setGlobalError(null);
    setInitialLoading(true);

    try {
      await checkHealth();
      setBackendStatus("online");

      const [providers, memState, versions] = await Promise.all([
        getProviderSettings(),
        getMemoryState(),
        getVersions(null, false),
      ]);

      setProviderSettings(providers);
      setMemoryState(memState);
      setVersionTimeline(versions);
      setActiveBranch(memState?.active_branch || versions?.branch_id || "main");
    } catch (err) {
      if (isNetworkOfflineError(err)) {
        setBackendStatus("offline");
        setGlobalError(
          "Cannot reach MemOS FastAPI backend at http://localhost:8000. Start uvicorn and retry."
        );
      } else {
        setBackendStatus("online");
        setGlobalError(extractApiError(err));
      }
    } finally {
      setInitialLoading(false);
    }
  }, []);

  useEffect(() => {
    bootstrapConsole();
  }, [bootstrapConsole]);

  const handleTurnResponse = useCallback(
    (response) => {
      if (response.token_stats) {
        setTokenStats(response.token_stats);
      }
      if (Array.isArray(response.decision_log) && response.decision_log.length > 0) {
        setDecisionLog((prev) => [...[...response.decision_log].reverse(), ...prev]);
      }
      if (Array.isArray(response.page_faults) && response.page_faults.length > 0) {
        setPageFaults((prev) => [...[...response.page_faults].reverse(), ...prev]);
      }

      const nextBranch = response.branch_id || activeBranch;
      setActiveBranch(nextBranch);

      Promise.all([
        refreshMemoryState().catch(() => null),
        refreshVersions(nextBranch, includeAncestors).catch(() => null),
      ]);
    },
    [activeBranch, includeAncestors, refreshMemoryState, refreshVersions]
  );

  const handleActionDecision = useCallback((decision) => {
    if (!decision) return;
    setDecisionLog((prev) => [decision, ...prev]);
  }, []);

  const handleSelectBranch = useCallback(
    async (branchId) => {
      setActiveBranch(branchId);
      try {
        await refreshVersions(branchId, includeAncestors);
      } catch (err) {
        setGlobalError(extractApiError(err));
      }
    },
    [includeAncestors, refreshVersions]
  );

  const handleToggleAncestors = useCallback(
    async (nextVal) => {
      setIncludeAncestors(nextVal);
      try {
        await refreshVersions(activeBranch, nextVal);
      } catch (err) {
        setGlobalError(extractApiError(err));
      }
    },
    [activeBranch, refreshVersions]
  );

  const handleAfterRollback = useCallback(
    async (rollbackRes) => {
      const restoredBranch = rollbackRes?.active_branch || activeBranch;
      setActiveBranch(restoredBranch);
      setTokenStats(null);
      setDecisionLog((prev) => [
        {
          id: null,
          turn: memoryState?.current_turn ?? 0,
          action: "rollback",
          memory_id: rollbackRes?.rolled_back_to?.version_id || null,
          score: null,
          reason: `Rolled back branch "${restoredBranch}" to version ${
            rollbackRes?.rolled_back_to?.version_id || ""
          }.`,
          timestamp: new Date().toISOString(),
        },
        ...prev,
      ]);
      await Promise.all([
        refreshMemoryState().catch(() => null),
        refreshVersions(restoredBranch, includeAncestors).catch(() => null),
      ]);
    },
    [activeBranch, includeAncestors, memoryState?.current_turn, refreshMemoryState, refreshVersions]
  );

  const handleAfterBranch = useCallback(
    async (branchRes) => {
      const newBranch = branchRes?.branch?.branch_id;
      if (newBranch) {
        setActiveBranch(newBranch);
        setDecisionLog((prev) => [
          {
            id: null,
            turn: memoryState?.current_turn ?? 0,
            action: "branch",
            memory_id: branchRes?.forked_from_version || null,
            score: null,
            reason: `Forked branch "${newBranch}" from version ${
              branchRes?.forked_from_version || ""
            }.`,
            timestamp: new Date().toISOString(),
          },
          ...prev,
        ]);
        await refreshVersions(newBranch, includeAncestors).catch(() => null);
      }
    },
    [includeAncestors, memoryState?.current_turn, refreshVersions]
  );

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden bg-zinc-950 text-zinc-100">
      {/* Top Telemetry & Provider Header */}
      <ProviderBar
        providerSettings={providerSettings}
        onSettingsChange={setProviderSettings}
        activeBranch={activeBranch}
        currentTurn={memoryState?.current_turn ?? 0}
        backendStatus={backendStatus}
        onRetryHealth={bootstrapConsole}
      />

      {/* Offline / Global Error Banner */}
      {globalError && (
        <div className="shrink-0 border-b border-rose-500/30 bg-rose-500/10 px-3 py-1.5 flex items-center justify-between gap-3 text-[11px] text-rose-300">
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span className="tabular-mono truncate">{globalError}</span>
          </div>
          <button
            type="button"
            onClick={bootstrapConsole}
            className="shrink-0 inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-[10px] font-medium text-rose-200 hover:bg-rose-500/25 cursor-pointer"
          >
            <RefreshCw className="h-3 w-3" />
            Retry
          </button>
        </div>
      )}

      {/* Mobile / Narrow Viewport Switcher (< lg) */}
      <div className="lg:hidden shrink-0 h-9 px-2 border-b border-zinc-800 bg-zinc-900/60 flex items-center gap-1">
        {[
          { id: "chat", label: "Chat", icon: MessageSquare },
          { id: "memory", label: "Memory", icon: Database },
          { id: "versions", label: "Versions", icon: GitBranch },
        ].map((item) => {
          const Icon = item.icon;
          const active = mobilePane === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setMobilePane(item.id)}
              className={`flex-1 h-7 rounded-sm border text-[11px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                active
                  ? "border-zinc-700 bg-zinc-800 text-zinc-100"
                  : "border-transparent text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span>{item.label}</span>
            </button>
          );
        })}
      </div>

      {/* Main Split-Pane Telemetry Workspace */}
      {initialLoading ? (
        <div className="flex-1 flex items-center justify-center text-[12px] tabular-mono text-zinc-400 gap-2">
          <Loader2 className="h-4 w-4 animate-spin text-zinc-300" />
          <span>Initializing MemOS telemetry console...</span>
        </div>
      ) : (
        <main className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_440px] xl:grid-cols-[minmax(0,1fr)_480px]">
          {/* Left / Center Pane: Chat Interface */}
          <div
            className={`min-h-0 h-full ${
              mobilePane === "chat" ? "block" : "hidden lg:block"
            }`}
          >
            <ChatWindow
              activeBranch={activeBranch}
              backendStatus={backendStatus}
              onTurnResponse={handleTurnResponse}
              messages={messages}
              setMessages={setMessages}
            />
          </div>

          {/* Right Pane: Tabbed Transparency & Version Inspector */}
          <aside
            className={`min-h-0 h-full flex flex-col border-l border-zinc-800 bg-zinc-950 ${
              mobilePane !== "chat" ? "flex" : "hidden lg:flex"
            }`}
          >
            {/* Desktop Tab Switcher */}
            <div className="hidden lg:flex h-9 shrink-0 px-2 border-b border-zinc-800 bg-zinc-950 items-center justify-between">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setInspectorTab("memory")}
                  className={`h-7 px-2.5 rounded-sm border text-[11px] font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
                    inspectorTab === "memory"
                      ? "border-zinc-700 bg-zinc-800 text-zinc-100"
                      : "border-transparent text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  <Database className="h-3.5 w-3.5" />
                  <span>Memory Inspector</span>
                  <span className="tabular-mono text-[10px] text-zinc-400">
                    {memoryState?.total_count ?? 0}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => setInspectorTab("versions")}
                  className={`h-7 px-2.5 rounded-sm border text-[11px] font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
                    inspectorTab === "versions"
                      ? "border-zinc-700 bg-zinc-800 text-zinc-100"
                      : "border-transparent text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  <GitBranch className="h-3.5 w-3.5" />
                  <span>Version History</span>
                  <span className="tabular-mono text-[10px] text-zinc-400">
                    {versionTimeline?.versions?.length ?? 0}
                  </span>
                </button>
              </div>
            </div>

            {/* Active Right Pane Body */}
            <div className="flex-1 min-h-0">
              {(mobilePane === "memory" ||
                (mobilePane === "chat" && inspectorTab === "memory")) && (
                <MemoryPanel
                  memoryState={memoryState}
                  tokenStats={tokenStats}
                  decisionLog={decisionLog}
                  pageFaults={pageFaults}
                  loading={memoryLoading}
                  onRefresh={() => refreshMemoryState().catch(() => null)}
                  onActionDecision={handleActionDecision}
                />
              )}

              {(mobilePane === "versions" ||
                (mobilePane === "chat" && inspectorTab === "versions")) && (
                <VersionHistory
                  versionTimeline={versionTimeline}
                  activeBranch={activeBranch}
                  loading={versionsLoading}
                  includeAncestors={includeAncestors}
                  onToggleAncestors={handleToggleAncestors}
                  onSelectBranch={handleSelectBranch}
                  onRefresh={() =>
                    refreshVersions(activeBranch, includeAncestors).catch(() => null)
                  }
                  onAfterRollback={handleAfterRollback}
                  onAfterBranch={handleAfterBranch}
                />
              )}
            </div>
          </aside>
        </main>
      )}
    </div>
  );
}
