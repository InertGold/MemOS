import { useState } from "react";
import {
  GitBranch,
  GitCommitHorizontal,
  History,
  Loader2,
  Plus,
  RefreshCw,
  RotateCcw,
} from "lucide-react";
import {
  branchVersion,
  extractApiError,
  getVersionDetail,
  rollbackVersion,
} from "../api/client";
import {
  formatTimestamp,
  getActionStyle,
  shortHash,
} from "./tierStyles";

export default function VersionHistory({
  versionTimeline,
  activeBranch,
  loading,
  includeAncestors,
  onToggleAncestors,
  onSelectBranch,
  onRefresh,
  onAfterRollback,
  onAfterBranch,
}) {
  const [newBranchName, setNewBranchName] = useState("");
  const [selectedVersionId, setSelectedVersionId] = useState(null);
  const [detailCache, setDetailCache] = useState({});
  const [detailLoadingId, setDetailLoadingId] = useState(null);
  const [busyAction, setBusyAction] = useState(null);
  const [error, setError] = useState(null);
  const [statusNotice, setStatusNotice] = useState(null);

  const versions = versionTimeline?.versions || [];
  const branches = versionTimeline?.branches || [];
  const headVersionId = versionTimeline?.head_version_id || null;
  const displayedBranch = versionTimeline?.branch_id || activeBranch || "main";

  // Display newest commits at the top of the timeline
  const orderedVersions = [...versions].reverse();

  // Target version for the inline "New Branch" form: selected commit or current HEAD
  const inlineForkTarget = selectedVersionId || headVersionId;

  async function handleInspectCommit(versionId) {
    if (selectedVersionId === versionId) {
      setSelectedVersionId(null);
      return;
    }
    setSelectedVersionId(versionId);
    setError(null);
    if (!detailCache[versionId]) {
      setDetailLoadingId(versionId);
      try {
        const detail = await getVersionDetail(versionId);
        setDetailCache((prev) => ({ ...prev, [versionId]: detail }));
      } catch (err) {
        setError(extractApiError(err));
      } finally {
        setDetailLoadingId(null);
      }
    }
  }

  async function handleRollback(versionId) {
    setError(null);
    setStatusNotice(null);
    setBusyAction(`rollback:${versionId}`);
    try {
      const res = await rollbackVersion(versionId);
      setStatusNotice(
        `Rolled back branch "${res.active_branch}" to ${shortHash(versionId, 12)}.`
      );
      await onAfterRollback?.(res);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusyAction(null);
    }
  }

  async function handleForkBranch(versionId, branchNameOverride = null) {
    const candidate = (branchNameOverride ?? newBranchName).trim();
    if (!versionId || !candidate) return;
    setError(null);
    setStatusNotice(null);
    setBusyAction(`branch:${versionId}`);
    try {
      const res = await branchVersion(versionId, candidate);
      setNewBranchName("");
      setStatusNotice(
        `Forked branch "${res.branch.branch_id}" from ${shortHash(versionId, 12)}.`
      );
      await onAfterBranch?.(res);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setBusyAction(null);
    }
  }

  return (
    <div className="flex flex-col h-full min-h-0 bg-zinc-950">
      {/* Branch Controls Header */}
      <div className="shrink-0 p-3 border-b border-zinc-800 bg-zinc-900/40 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0 flex-1">
            <GitBranch className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
            <select
              aria-label="Branch switcher"
              value={displayedBranch}
              onChange={(e) => onSelectBranch?.(e.target.value)}
              className="h-7 flex-1 min-w-0 rounded border border-zinc-800 bg-zinc-900 px-2 text-[12px] tabular-mono text-zinc-100 focus:outline-none focus:border-zinc-600 cursor-pointer"
            >
              {branches.length === 0 ? (
                <option value="main">main (0 commits)</option>
              ) : (
                branches.map((b) => (
                  <option key={b.branch_id} value={b.branch_id}>
                    {b.branch_id} ({b.commit_count} commits)
                    {b.is_active ? " [active]" : ""}
                  </option>
                ))
              )}
            </select>
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="h-7 px-2 rounded border border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-100 hover:border-zinc-700 cursor-pointer transition-colors"
            title="Refresh version timeline"
          >
            <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>

        {/* Inline New Branch Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleForkBranch(inlineForkTarget);
          }}
          className="flex items-center gap-1.5"
        >
          <input
            type="text"
            value={newBranchName}
            onChange={(e) => setNewBranchName(e.target.value)}
            disabled={!inlineForkTarget || Boolean(busyAction)}
            placeholder={
              inlineForkTarget
                ? `New branch from ${shortHash(inlineForkTarget, 8)}...`
                : "Commit a turn first to branch..."
            }
            className="h-7 flex-1 rounded border border-zinc-800 bg-zinc-900 px-2 text-[11px] tabular-mono text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-600 disabled:opacity-40"
          />
          <button
            type="submit"
            disabled={!inlineForkTarget || !newBranchName.trim() || Boolean(busyAction)}
            className="h-7 px-2.5 rounded border border-zinc-700 bg-zinc-800 text-[11px] font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-40 cursor-pointer transition-colors inline-flex items-center gap-1 shrink-0"
          >
            <Plus className="h-3 w-3" />
            Branch
          </button>
        </form>

        <div className="flex items-center justify-between text-[10px] tabular-mono text-zinc-500">
          <label className="inline-flex items-center gap-1.5 cursor-pointer hover:text-zinc-300">
            <input
              type="checkbox"
              checked={includeAncestors}
              onChange={(e) => onToggleAncestors?.(e.target.checked)}
              className="rounded border-zinc-700 bg-zinc-900 accent-zinc-300 cursor-pointer"
            />
            <span>Include parent branch ancestors</span>
          </label>
          <span>{versions.length} commits</span>
        </div>
      </div>

      {/* Feedback Banners */}
      {error && (
        <div className="mx-3 mt-2 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1.5 text-[11px] tabular-mono text-rose-300 flex items-center justify-between gap-2">
          <span className="truncate">{error}</span>
          <button
            type="button"
            onClick={() => setError(null)}
            className="underline cursor-pointer shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {statusNotice && (
        <div className="mx-3 mt-2 rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-1.5 text-[11px] tabular-mono text-emerald-300 flex items-center justify-between gap-2">
          <span className="truncate">{statusNotice}</span>
          <button
            type="button"
            onClick={() => setStatusNotice(null)}
            className="underline cursor-pointer shrink-0"
          >
            OK
          </button>
        </div>
      )}

      {/* Git-Style Vertical Commit Timeline */}
      <div className="flex-1 min-h-0 overflow-y-auto p-3">
        {orderedVersions.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center px-4 text-zinc-500">
            <History className="h-5 w-5 mb-1.5 text-zinc-600" />
            <p className="text-[12px] text-zinc-400">
              No version commits on branch "{displayedBranch}".
            </p>
            <p className="text-[11px] text-zinc-600 mt-0.5">
              Each chat turn snapshots HOT/WARM membership into a lossless commit.
            </p>
          </div>
        ) : (
          <div className="relative pl-5 space-y-2.5 before:content-[''] before:absolute before:left-[7px] before:top-2 before:bottom-2 before:w-px before:bg-zinc-800">
            {orderedVersions.map((ver) => {
              const isHead = ver.version_id === headVersionId;
              const isSelected = selectedVersionId === ver.version_id;
              const detail = detailCache[ver.version_id] || ver;
              const isRollingBack = busyAction === `rollback:${ver.version_id}`;
              const isBranching = busyAction === `branch:${ver.version_id}`;

              return (
                <div key={ver.version_id} className="relative">
                  {/* Timeline Node Dot */}
                  <span
                    className={`absolute -left-5 top-3 h-3.5 w-3.5 rounded-full border-2 border-zinc-950 flex items-center justify-center ${
                      isHead
                        ? "bg-emerald-500"
                        : isSelected
                        ? "bg-sky-400"
                        : "bg-zinc-700"
                    }`}
                  />

                  <div
                    className={`rounded-md border p-2.5 transition-colors ${
                      isSelected
                        ? "border-zinc-600 bg-zinc-900"
                        : "border-zinc-800 bg-zinc-900/50 hover:border-zinc-700"
                    }`}
                  >
                    {/* Commit Header */}
                    <button
                      type="button"
                      onClick={() => handleInspectCommit(ver.version_id)}
                      className="w-full text-left cursor-pointer space-y-1"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <GitCommitHorizontal className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
                          <span className="text-[11px] font-semibold tabular-mono text-zinc-100 truncate">
                            {shortHash(ver.version_id, 14)}
                          </span>
                          {isHead && (
                            <span className="rounded-sm border border-emerald-500/30 bg-emerald-500/10 px-1 py-0.2 text-[9px] tabular-mono text-emerald-400">
                              HEAD
                            </span>
                          )}
                          <span className="text-[10px] tabular-mono text-zinc-500">
                            {ver.branch_id}
                          </span>
                        </div>
                        <span className="text-[10px] tabular-mono text-zinc-500 shrink-0">
                          {formatTimestamp(ver.timestamp)}
                        </span>
                      </div>

                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[12px] text-zinc-300 truncate">
                          {ver.topic_label || "unlabeled commit"}
                        </span>
                        <div className="flex items-center gap-1.5 text-[10px] tabular-mono shrink-0">
                          <span className="rounded-sm border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-amber-400">
                            HOT:{ver.active_memories?.length ?? 0}
                          </span>
                          <span className="rounded-sm border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 text-sky-400">
                            WARM:{ver.warm_memories?.length ?? 0}
                          </span>
                        </div>
                      </div>
                    </button>

                    {/* Commit Actions */}
                    <div className="mt-2 pt-2 border-t border-zinc-800/80 flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={Boolean(busyAction)}
                        onClick={() => handleRollback(ver.version_id)}
                        className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 text-[10px] font-medium text-zinc-300 hover:border-amber-500/40 hover:text-amber-300 disabled:opacity-40 cursor-pointer transition-colors"
                      >
                        {isRollingBack ? (
                          <Loader2 className="h-2.5 w-2.5 animate-spin" />
                        ) : (
                          <RotateCcw className="h-2.5 w-2.5" />
                        )}
                        Rollback to Version
                      </button>

                      <button
                        type="button"
                        disabled={Boolean(busyAction)}
                        onClick={() => {
                          const targetName =
                            newBranchName.trim() ||
                            `branch-${shortHash(ver.version_id, 6)}`;
                          handleForkBranch(ver.version_id, targetName);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 text-[10px] font-medium text-zinc-300 hover:border-sky-500/40 hover:text-sky-300 disabled:opacity-40 cursor-pointer transition-colors"
                        title="Fork new branch from this commit (uses New Branch input if filled)"
                      >
                        {isBranching ? (
                          <Loader2 className="h-2.5 w-2.5 animate-spin" />
                        ) : (
                          <GitBranch className="h-2.5 w-2.5" />
                        )}
                        Branch from Version
                      </button>
                    </div>

                    {/* Expanded Commit Manifest Detail */}
                    {isSelected && (
                      <div className="mt-2 pt-2 border-t border-zinc-800 space-y-2 text-[11px]">
                        {detailLoadingId === ver.version_id ? (
                          <div className="flex items-center gap-1.5 text-zinc-400 tabular-mono">
                            <Loader2 className="h-3 w-3 animate-spin" />
                            Loading manifest...
                          </div>
                        ) : (
                          <>
                            <div className="grid grid-cols-1 gap-1 tabular-mono text-[10px] text-zinc-400 bg-zinc-950 rounded border border-zinc-800 p-2">
                              <div>
                                <span className="text-zinc-500">version_id: </span>
                                <span className="text-zinc-200 break-all">
                                  {detail.version_id}
                                </span>
                              </div>
                              <div>
                                <span className="text-zinc-500">parent: </span>
                                <span className="text-zinc-300">
                                  {detail.parent_version || "root (null)"}
                                </span>
                              </div>
                              <div>
                                <span className="text-zinc-500">HOT IDs: </span>
                                <span className="text-amber-300">
                                  {detail.active_memories?.length
                                    ? detail.active_memories
                                        .map((id) => shortHash(id, 8))
                                        .join(", ")
                                    : "none"}
                                </span>
                              </div>
                              <div>
                                <span className="text-zinc-500">WARM IDs: </span>
                                <span className="text-sky-300">
                                  {detail.warm_memories?.length
                                    ? detail.warm_memories
                                        .map((id) => shortHash(id, 8))
                                        .join(", ")
                                    : "none"}
                                </span>
                              </div>
                            </div>

                            {detail.decision_log?.length > 0 && (
                              <div className="space-y-1">
                                <div className="text-[10px] tabular-mono text-zinc-500">
                                  Commit Decisions ({detail.decision_log.length})
                                </div>
                                {detail.decision_log.map((d, i) => (
                                  <div
                                    key={i}
                                    className="rounded border border-zinc-800 bg-zinc-950 px-2 py-1 text-[10px]"
                                  >
                                    <div className="flex items-center gap-1.5 tabular-mono">
                                      <span
                                        className={`rounded-sm border px-1 uppercase ${getActionStyle(
                                          d.action
                                        )}`}
                                      >
                                        {d.action}
                                      </span>
                                      {d.memory && (
                                        <span className="text-zinc-300">
                                          {shortHash(d.memory, 8)}
                                        </span>
                                      )}
                                      {d.score != null && (
                                        <span className="text-zinc-500">
                                          {Number(d.score).toFixed(3)}
                                        </span>
                                      )}
                                    </div>
                                    <p className="text-zinc-400 mt-0.5">{d.reason}</p>
                                  </div>
                                ))}
                              </div>
                            )}
                          </>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
