# MemOS Telemetry Console — Design System (`DESIGN.md`)

> Derived from `ui-ux-pro-max` developer observability baseline and `frontend-design` studio discipline, adapted strictly for MemOS high-density engineering telemetry.

---

## 1. Design Direction & Aesthetic Discipline

**Product Identity:** An OS-inspired context memory telemetry console for inspecting live LLM token budgets, semantic page faults, tier transitions (`HOT` / `WARM` / `COLD` / `ARCHIVE`), and Git-style memory commits.

**Visual Reference:** Linear, Vercel Observability, Grafana Tempo/Logs — dark zinc surfaces separated by crisp `1px` hairlines, tabular monospace telemetry, and zero decorative clutter.

### Strict Design Bans (Enforced)
- **No** purple, pink, or blue neon glows (`box-shadow` glow effects prohibited).
- **No** generic gradient backgrounds on shells, headers, cards, or buttons.
- **No** oversized rounded corners (`rounded-2xl` / `16px+` prohibited; max radius `6px`).
- **No** oversized padding (`p-6` / `p-8` cards prohibited; dense `10px–12px` internal spacing).
- **No** emoji icons in UI chrome (all glyphs rendered via `lucide-react` 1px–1.5px stroke SVGs).

---

## 2. Color Tokens (Deep Zinc / Slate Dark Mode)

### Surface & Border Hierarchy
| Token | Tailwind Class | Hex / Value | Usage |
|---|---|---|---|
| `--bg-canvas` | `bg-zinc-950` | `#09090b` | Root viewport canvas, top header bar |
| `--bg-panel` | `bg-zinc-900` | `#18181b` | Cards, drawers, inspector panes, inputs |
| `--bg-elevated` | `bg-zinc-900/70` / `bg-zinc-800/60` | `#1e1e22` | Hover rows, active tabs, expanded raw-text blocks |
| `--border-subtle` | `border-zinc-800` | `#27272a` | All `1px` structural dividers and panel outlines |
| `--border-active` | `border-zinc-700` | `#3f3f46` | Focused inputs, active buttons, selected commit node |

### Typography & Ink
| Token | Tailwind Class | Hex / Value | Usage |
|---|---|---|---|
| `--text-primary` | `text-zinc-100` | `#f4f4f5` | Primary message copy, headings, active labels |
| `--text-secondary` | `text-zinc-400` | `#a1a1aa` | Subtitles, secondary telemetry descriptions |
| `--text-muted` | `text-zinc-500` | `#71717a` | Timestamps, inactive labels, structural metadata |
| `--accent-ok` | `text-emerald-400` / `bg-emerald-500` | `#34d399` / `#10b981` | Live backend indicator, connection test pass, token savings |
| `--accent-err` | `text-rose-400` / `bg-rose-500` | `#fb7185` / `#f43f5e` | Backend offline banner, test failure, critical budget alert |

### Semantic Memory Tier Badges
All tier badges use a crisp `1px` border, `rounded-sm` (`2px–4px`), `10px–11px` JetBrains Mono uppercase text, and restrained low-opacity fills:

| Tier | Text Color | Surface Fill | Border | Meaning |
|---|---|---|---|---|
| `HOT` | `text-amber-400` (`#fbbf24`) | `bg-amber-500/10` | `border-amber-500/30` | Verbatim in active prompt context |
| `WARM` | `text-sky-400` (`#38bdf8`) | `bg-sky-500/10` | `border-sky-500/30` | Single-pass compressed summary in context |
| `COLD` | `text-zinc-300` (`#d4d4d8`) | `bg-zinc-500/10` | `border-zinc-600/40` | Paged out, searchable via Semantic Page Fault |
| `ARCHIVE` | `text-zinc-500` (`#71717a`) | `bg-zinc-800/50` | `border-zinc-800` | Deep storage, manual/version restore only |

---

## 3. Typography System

- **UI Sans (`--font-sans`):** `'Inter', -apple-system, BlinkMacSystemFont, sans-serif`
  - Panel titles: `13px`, `font-semibold`, `tracking-tight`, `text-zinc-100`
  - Body / Chat prose: `13.5px`, `leading-[1.55]`, `max-w-[78ch]`
  - Control labels: `12px`, `font-medium`, sentence case (no gratuitous all-caps)
- **Telemetry Mono (`--font-mono`):** `'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace`
  - Mandatory `font-variant-numeric: tabular-nums` on all numeric telemetry.
  - Applied to: `memory_id`, `version_id` hashes, `score` (`0.842`), `similarity` (`0.91`), `token_count`, `TOKEN_BUDGET` ratios, latency (`412ms`), timestamps, API base URLs, and masked keys (`sk-...4a9f`).

---

## 4. Split-Pane Dashboard Grid & Layout Architecture

Viewport-locked desktop layout (`h-screen flex flex-col overflow-hidden bg-zinc-950`):

```
+------------------------------------------------------------------------------+
| [● MemOS]  branch: main | turn: 14    [● Gemini: gemini-3.5-flash-lite v] [⚙] |  44px fixed
+------------------------------------------------------------------------------+
| (Collapsible Provider Management Drawer — Gemini + OpenAI-Compatible Profiles)|  0px / auto
+-----------------------------------------------+------------------------------+
|  CHAT STREAM (Left / Center, flex-1)          |  TELEMETRY INSPECTOR (460px) |
|  -------------------------------------------  |  [Memory]  [Versions]        |
|  [User Turn #13]                              |  --------------------------  |
|  "We chose PostgreSQL 16..."                  |  TOKEN BUDGET  1,420 / 2,048 |
|                                               |  [================-----] 69% |
|  [Assistant Turn #13]                         |  Saved: 3,840 tok vs history |
|  Response body (<= 78ch)                      |  --------------------------  |
|  [248 tok] [412ms] [v-9a1c] [1 page fault]    |  MEMORIES (Filter: All/Tier) |
|                                               |  +------------------------+  |
|                                               |  | HOT  database   0.892  |  |
|                                               |  | m-4f2a  acc:4   184 tok|  |
|                                               |  | [Pin][Evict][Expand]   |  |
|                                               |  +------------------------+  |
|  -------------------------------------------  |  --------------------------  |
|  [Topic: optional]                            |  LOGS: [Decision] [PageFault]|
|  [ Message input...                   ] [Send]|  12:04:11 COMPRESS m-1b3c... |
+-----------------------------------------------+------------------------------+
```

### Alignment & Responsiveness
- **Desktop (`>= 1024px`):** Fixed 2-column CSS grid (`grid-cols-[minmax(0,1fr)_440px]` at `lg`, `grid-cols-[minmax(0,1fr)_480px]` at `xl`), left-aligned telemetry tables and commit lists.
- **Mobile / Narrow (`< 1024px`):** Compact view switcher bar (`Chat` | `Memory` | `Versions`) below `ProviderBar` so each pane gets full width with zero horizontal overflow.

---

## 5. Component Interaction & Radii Rules

- **Radii:** `rounded` (`4px`) for chips/inputs/buttons; `rounded-md` (`6px`) for cards/drawers.
- **Borders:** `1px solid #27272a` (`border-zinc-800`) on every pane, card, and control group.
- **Transitions:** Color/border transitions only (`transition-colors duration-150`), respecting `prefers-reduced-motion`. No scale transforms on hover.
- **Interactive Affordance:** Every button, tab, and expandable header carries `cursor-pointer` and visible `:focus-visible` ring (`ring-1 ring-zinc-500`).
- **Error & Empty States:** Direct, actionable engineering copy — e.g., when `/health` fails, display an inline status banner explaining `Backend unreachable at http://localhost:8000` with a `Retry` trigger rather than silent failure.
