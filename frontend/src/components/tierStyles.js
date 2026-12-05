/**
 * Shared restrained semantic style mappings for memory tiers and decision actions.
 * Adheres to DESIGN.md: 1px crisp borders, muted translucent fills, zero neon glows.
 */

export const TIER_STYLES = {
  HOT: {
    badge: "text-amber-400 bg-amber-500/10 border-amber-500/30",
    bar: "bg-amber-400",
    dot: "bg-amber-400",
    label: "HOT",
  },
  WARM: {
    badge: "text-sky-400 bg-sky-500/10 border-sky-500/30",
    bar: "bg-sky-400",
    dot: "bg-sky-400",
    label: "WARM",
  },
  COLD: {
    badge: "text-zinc-300 bg-zinc-500/10 border-zinc-600/40",
    bar: "bg-zinc-400",
    dot: "bg-zinc-400",
    label: "COLD",
  },
  ARCHIVE: {
    badge: "text-zinc-500 bg-zinc-800/60 border-zinc-800",
    bar: "bg-zinc-600",
    dot: "bg-zinc-600",
    label: "ARCHIVE",
  },
};

export const ACTION_STYLES = {
  page_in: "text-emerald-400 bg-emerald-500/10 border-emerald-500/30",
  restore: "text-emerald-400 bg-emerald-500/10 border-emerald-500/30",
  compress: "text-sky-400 bg-sky-500/10 border-sky-500/30",
  evict: "text-amber-400 bg-amber-500/10 border-amber-500/30",
  force_evict: "text-rose-400 bg-rose-500/10 border-rose-500/30",
  pin: "text-zinc-200 bg-zinc-800 border-zinc-600/50",
  unpin: "text-zinc-400 bg-zinc-900 border-zinc-700",
  expand: "text-zinc-300 bg-zinc-800/70 border-zinc-700",
  rollback: "text-amber-300 bg-amber-500/10 border-amber-500/30",
  branch: "text-sky-300 bg-sky-500/10 border-sky-500/30",
};

export function getTierStyle(tier) {
  return TIER_STYLES[tier] || TIER_STYLES.ARCHIVE;
}

export function getActionStyle(action) {
  return (
    ACTION_STYLES[String(action || "").toLowerCase()] ||
    "text-zinc-300 bg-zinc-800 border-zinc-700"
  );
}

export function shortHash(value, head = 10) {
  if (!value) return "—";
  const str = String(value);
  return str.length > head ? `${str.slice(0, head)}` : str;
}

export function formatTimestamp(iso) {
  if (!iso) return "—";
  try {
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return iso;
    return date.toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return iso;
  }
}
