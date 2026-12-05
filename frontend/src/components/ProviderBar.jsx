import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Check,
  ChevronDown,
  ChevronUp,
  Cpu,
  Eye,
  EyeOff,
  GitBranch,
  KeyRound,
  Plus,
  RefreshCw,
  Settings2,
  Trash2,
  X,
} from "lucide-react";
import {
  extractApiError,
  testProviderConnection,
  updateProviderSettings,
} from "../api/client";

const GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"];

const OPENAI_URL_PRESETS = [
  { id: "openai", label: "OpenAI", base_url: "https://api.openai.com/v1", defaultModel: "gpt-4o-mini" },
  { id: "xai-grok", label: "xAI Grok", base_url: "https://api.x.ai/v1", defaultModel: "grok-3-mini" },
  { id: "groq", label: "Groq", base_url: "https://api.groq.com/openai/v1", defaultModel: "llama-3.3-70b-versatile" },
  { id: "custom", label: "Custom", base_url: "", defaultModel: "" },
];

function maskKeyClient(key) {
  const s = (key || "").trim();
  if (!s) return "";
  if (s.length <= 8) return `${"*".repeat(Math.max(s.length - 2, 2))}${s.slice(-2)}`;
  return `${s.slice(0, 4)}...${s.slice(-4)}`;
}

function parseKeyLines(raw) {
  return raw
    .split(/[\n,]+/)
    .map((k) => k.trim())
    .filter(Boolean);
}

export default function ProviderBar({
  providerSettings,
  onSettingsChange,
  activeBranch,
  currentTurn,
  backendStatus,
  onRetryHealth,
}) {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [switchingTarget, setSwitchingTarget] = useState(false);
  const [bannerError, setBannerError] = useState(null);

  // Gemini form state
  const [geminiKeyInput, setGeminiKeyInput] = useState("");
  const [geminiKeyPool, setGeminiKeyPool] = useState([]);
  const [activeGeminiPoolIndex, setActiveGeminiPoolIndex] = useState(0);
  const [showGeminiKey, setShowGeminiKey] = useState(false);
  const [geminiModel, setGeminiModel] = useState("gemini-3.5-flash-lite");
  const [geminiSaving, setGeminiSaving] = useState(false);
  const [geminiTesting, setGeminiTesting] = useState(false);
  const [geminiStatus, setGeminiStatus] = useState(null);

  // OpenAI-Compatible profile form state
  const [selectedProfileId, setSelectedProfileId] = useState("openai");
  const [isCreatingProfile, setIsCreatingProfile] = useState(false);
  const [profileLabel, setProfileLabel] = useState("OpenAI");
  const [profileBaseUrl, setProfileBaseUrl] = useState("https://api.openai.com/v1");
  const [profileModel, setProfileModel] = useState("gpt-4o-mini");
  const [newKeysText, setNewKeysText] = useState("");
  const [stagedKeys, setStagedKeys] = useState([]);
  const [removedIndices, setRemovedIndices] = useState([]);
  const [showNewKeys, setShowNewKeys] = useState(false);
  const [openaiSaving, setOpenaiSaving] = useState(false);
  const [openaiTesting, setOpenaiTesting] = useState(false);
  const [openaiDeleting, setOpenaiDeleting] = useState(false);
  const [openaiStatus, setOpenaiStatus] = useState(null);

  const profiles = providerSettings?.openai_profiles || [];
  const activeTarget = providerSettings?.active_target || {
    provider_type: "gemini",
    profile_id: null,
  };

  // Sync Gemini model from backend snapshot
  useEffect(() => {
    if (providerSettings?.gemini?.model) {
      setGeminiModel(providerSettings.gemini.model);
    }
  }, [providerSettings?.gemini?.model]);

  // Sync selected OpenAI profile fields when selection or backend snapshot changes
  const selectedProfile = useMemo(
    () => profiles.find((p) => p.id === selectedProfileId) || profiles[0] || null,
    [profiles, selectedProfileId]
  );

  useEffect(() => {
    if (isCreatingProfile) return;
    if (selectedProfile) {
      setSelectedProfileId(selectedProfile.id);
      setProfileLabel(selectedProfile.label);
      setProfileBaseUrl(selectedProfile.base_url);
      setProfileModel(selectedProfile.model);
      setRemovedIndices([]);
      setStagedKeys([]);
      setNewKeysText("");
    }
  }, [selectedProfile, isCreatingProfile]);

  const geminiModelOptions = useMemo(() => {
    const opts = [...GEMINI_MODELS];
    if (geminiModel && !opts.includes(geminiModel)) {
      opts.push(geminiModel);
    }
    return opts;
  }, [geminiModel]);

  const isActiveGemini = activeTarget.provider_type === "gemini";
  const activeProfileObj =
    activeTarget.provider_type === "openai_compatible"
      ? profiles.find((p) => p.id === activeTarget.profile_id) || profiles[0]
      : null;

  const activeProviderReady = isActiveGemini
    ? Boolean(providerSettings?.has_gemini_key)
    : Boolean(activeProfileObj?.has_key);

  async function handleQuickSwitch(providerType, profileId = null) {
    setSwitchingTarget(true);
    setBannerError(null);
    try {
      const updated = await updateProviderSettings({
        active_target: {
          provider_type: providerType,
          profile_id: providerType === "gemini" ? null : profileId,
        },
      });
      onSettingsChange?.(updated);
    } catch (err) {
      setBannerError(extractApiError(err));
    } finally {
      setSwitchingTarget(false);
    }
  }

  // Gemini multiple-key rotation helpers
  function handleStageGeminiKeys() {
    const parsed = parseKeyLines(geminiKeyInput);
    if (parsed.length === 0) return;
    setGeminiKeyPool((prev) => {
      const merged = [...prev];
      for (const k of parsed) {
        if (!merged.includes(k)) merged.push(k);
      }
      return merged;
    });
    setGeminiKeyInput("");
  }

  async function handleSelectGeminiPoolKey(index) {
    const key = geminiKeyPool[index];
    if (!key) return;
    setActiveGeminiPoolIndex(index);
    setGeminiSaving(true);
    setGeminiStatus(null);
    try {
      const updated = await updateProviderSettings({
        gemini: { api_key: key, model: geminiModel },
      });
      onSettingsChange?.(updated);
      setGeminiStatus({
        ok: true,
        detail: `Rotated active Gemini key to slot #${index + 1} (${maskKeyClient(key)}).`,
      });
    } catch (err) {
      setGeminiStatus({ ok: false, detail: extractApiError(err) });
    } finally {
      setGeminiSaving(false);
    }
  }

  async function handleSaveGemini(e) {
    e?.preventDefault();
    setGeminiSaving(true);
    setGeminiStatus(null);

    const parsedInput = parseKeyLines(geminiKeyInput);
    let nextPool = [...geminiKeyPool];
    if (parsedInput.length > 0) {
      for (const k of parsedInput) {
        if (!nextPool.includes(k)) nextPool.push(k);
      }
      setGeminiKeyPool(nextPool);
      setGeminiKeyInput("");
    }

    const keyToApply =
      parsedInput[0] || (nextPool.length > 0 ? nextPool[activeGeminiPoolIndex] || nextPool[0] : undefined);

    try {
      const geminiPayload = { model: geminiModel };
      if (keyToApply) {
        geminiPayload.api_key = keyToApply;
      }
      const updated = await updateProviderSettings({ gemini: geminiPayload });
      onSettingsChange?.(updated);
      setGeminiStatus({
        ok: true,
        detail: keyToApply
          ? `Saved Gemini config (${geminiModel}) with key ${maskKeyClient(keyToApply)}.`
          : `Updated Gemini model to ${geminiModel}.`,
      });
    } catch (err) {
      setGeminiStatus({ ok: false, detail: extractApiError(err) });
    } finally {
      setGeminiSaving(false);
    }
  }

  async function handleTestGemini() {
    setGeminiTesting(true);
    setGeminiStatus(null);
    const parsedInput = parseKeyLines(geminiKeyInput);
    const keyOverride =
      parsedInput[0] || (geminiKeyPool.length > 0 ? geminiKeyPool[activeGeminiPoolIndex] : undefined);
    try {
      const res = await testProviderConnection({
        provider_type: "gemini",
        model: geminiModel,
        ...(keyOverride ? { api_key: keyOverride } : {}),
      });
      setGeminiStatus({
        ok: res.ok,
        detail: res.detail,
        latencyMs: res.latency_ms,
        tokenCount: res.token_count,
      });
    } catch (err) {
      setGeminiStatus({ ok: false, detail: extractApiError(err) });
    } finally {
      setGeminiTesting(false);
    }
  }

  // OpenAI-compatible helpers
  function handleApplyPreset(preset) {
    if (preset.id === "custom") {
      setProfileBaseUrl("");
      if (isCreatingProfile) setProfileLabel("Custom OpenAI-Compatible");
      return;
    }
    setProfileBaseUrl(preset.base_url);
    if (isCreatingProfile || !profileLabel.trim()) {
      setProfileLabel(preset.label);
    }
    if (preset.defaultModel) {
      setProfileModel(preset.defaultModel);
    }
  }

  function handleStartNewProfile() {
    setIsCreatingProfile(true);
    setSelectedProfileId("");
    setProfileLabel("xAI Grok");
    setProfileBaseUrl("https://api.x.ai/v1");
    setProfileModel("grok-3-mini");
    setStagedKeys([]);
    setNewKeysText("");
    setRemovedIndices([]);
    setOpenaiStatus(null);
  }

  function handleSelectExistingProfile(id) {
    setIsCreatingProfile(false);
    setSelectedProfileId(id);
    setOpenaiStatus(null);
  }

  function handleAddStagedKeys() {
    const parsed = parseKeyLines(newKeysText);
    if (parsed.length === 0) return;
    setStagedKeys((prev) => {
      const merged = [...prev];
      for (const k of parsed) {
        if (!merged.includes(k)) merged.push(k);
      }
      return merged;
    });
    setNewKeysText("");
  }

  async function handleSaveOpenAI(e) {
    e?.preventDefault();
    setOpenaiSaving(true);
    setOpenaiStatus(null);

    const inlineParsed = parseKeyLines(newKeysText);
    const keysToAdd = [...stagedKeys, ...inlineParsed].filter(
      (k, idx, arr) => arr.indexOf(k) === idx
    );

    try {
      const upsert = {
        label: profileLabel.trim() || "OpenAI",
        base_url: profileBaseUrl.trim(),
        model: profileModel.trim(),
      };
      if (!isCreatingProfile && selectedProfile?.id) {
        upsert.id = selectedProfile.id;
      }
      if (isCreatingProfile) {
        upsert.api_keys = keysToAdd;
      } else {
        if (keysToAdd.length > 0) {
          upsert.add_api_keys = keysToAdd;
        }
        if (removedIndices.length > 0) {
          upsert.remove_key_indices = removedIndices;
        }
      }

      const updated = await updateProviderSettings({ upsert_profile: upsert });
      onSettingsChange?.(updated);

      if (isCreatingProfile && updated?.openai_profiles?.length) {
        const created =
          updated.openai_profiles.find(
            (p) => p.label.toLowerCase() === upsert.label.toLowerCase()
          ) || updated.openai_profiles[updated.openai_profiles.length - 1];
        setIsCreatingProfile(false);
        if (created) setSelectedProfileId(created.id);
      }

      setStagedKeys([]);
      setNewKeysText("");
      setRemovedIndices([]);
      setOpenaiStatus({
        ok: true,
        detail: `Saved profile "${upsert.label}" (${upsert.model}).`,
      });
    } catch (err) {
      setOpenaiStatus({ ok: false, detail: extractApiError(err) });
    } finally {
      setOpenaiSaving(false);
    }
  }

  async function handleTestOpenAI() {
    setOpenaiTesting(true);
    setOpenaiStatus(null);
    const inlineParsed = parseKeyLines(newKeysText);
    const keyOverride = stagedKeys[0] || inlineParsed[0] || undefined;

    try {
      const res = await testProviderConnection({
        provider_type: "openai_compatible",
        ...(!isCreatingProfile && selectedProfile?.id ? { profile_id: selectedProfile.id } : {}),
        base_url: profileBaseUrl.trim() || undefined,
        model: profileModel.trim() || undefined,
        ...(keyOverride ? { api_key: keyOverride } : {}),
      });
      setOpenaiStatus({
        ok: res.ok,
        detail: res.detail,
        latencyMs: res.latency_ms,
        tokenCount: res.token_count,
      });
    } catch (err) {
      setOpenaiStatus({ ok: false, detail: extractApiError(err) });
    } finally {
      setOpenaiTesting(false);
    }
  }

  async function handleDeleteProfile() {
    if (isCreatingProfile || !selectedProfile?.id) return;
    setOpenaiDeleting(true);
    setOpenaiStatus(null);
    try {
      const updated = await updateProviderSettings({
        delete_profile_id: selectedProfile.id,
      });
      onSettingsChange?.(updated);
      const nextFirst = updated?.openai_profiles?.[0];
      if (nextFirst) {
        setSelectedProfileId(nextFirst.id);
      } else {
        handleStartNewProfile();
      }
      setOpenaiStatus({
        ok: true,
        detail: `Deleted profile "${selectedProfile.label}".`,
      });
    } catch (err) {
      setOpenaiStatus({ ok: false, detail: extractApiError(err) });
    } finally {
      setOpenaiDeleting(false);
    }
  }

  return (
    <header className="shrink-0 border-b border-zinc-800 bg-zinc-950 z-30">
      {/* Compact Top Telemetry Bar */}
      <div className="h-12 px-3 flex items-center justify-between gap-3">
        {/* Left: Product + Live Backend + Branch/Turn */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2 shrink-0">
            <span className="inline-flex h-6 w-6 items-center justify-center rounded border border-zinc-700 bg-zinc-900 text-zinc-100">
              <Cpu className="h-3.5 w-3.5" />
            </span>
            <div className="flex items-baseline gap-2">
              <span className="text-2xl leading-none font-semibold tracking-tight text-zinc-100">
                MemOS
              </span>
              <span className="hidden sm:inline-block text-[11px] text-zinc-500 tabular-mono">
                v0.3
              </span>
            </div>
          </div>

          <div className="h-4 w-px bg-zinc-800 hidden sm:block" />

          {/* Backend health status */}
          <div className="flex items-center gap-1.5 text-[11px] tabular-mono shrink-0">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                backendStatus === "online"
                  ? "bg-emerald-500"
                  : backendStatus === "checking"
                  ? "bg-amber-400"
                  : "bg-rose-500"
              }`}
            />
            <span
              className={
                backendStatus === "online"
                  ? "text-zinc-400"
                  : backendStatus === "checking"
                  ? "text-amber-400"
                  : "text-rose-400"
              }
            >
              {backendStatus === "online"
                ? "engine online"
                : backendStatus === "checking"
                ? "connecting"
                : "engine offline"}
            </span>
            {backendStatus === "offline" && (
              <button
                type="button"
                onClick={onRetryHealth}
                className="ml-1 inline-flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-1.5 py-0.5 text-[10px] text-rose-300 hover:bg-rose-500/20 cursor-pointer transition-colors"
              >
                <RefreshCw className="h-2.5 w-2.5" />
                Retry
              </button>
            )}
          </div>

          <div className="h-4 w-px bg-zinc-800 hidden md:block" />

          {/* Active Branch & Turn Telemetry */}
          <div className="hidden md:flex items-center gap-2 text-[11px] tabular-mono text-zinc-400 truncate">
            <span className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 text-zinc-300">
              <GitBranch className="h-3 w-3 text-zinc-500" />
              {activeBranch || "main"}
            </span>
            <span className="text-zinc-500">turn:{currentTurn ?? 0}</span>
          </div>
        </div>

        {/* Right: Quick Switcher Pill + Management Drawer Toggle */}
        <div className="flex items-center gap-2 shrink-0">
          {/* Quick Switcher Pill */}
          <div
            className="flex items-center rounded border border-zinc-800 bg-zinc-900 p-0.5 gap-0.5"
            role="group"
            aria-label="Active LLM provider switcher"
          >
            <button
              type="button"
              disabled={switchingTarget}
              onClick={() => handleQuickSwitch("gemini")}
              className={`inline-flex items-center gap-1.5 rounded-sm px-2 py-0.5 text-[11px] font-medium cursor-pointer transition-colors ${
                isActiveGemini
                  ? "bg-zinc-800 text-zinc-100 border border-zinc-700"
                  : "text-zinc-400 hover:text-zinc-200 border border-transparent"
              }`}
              title={`Gemini (${providerSettings?.gemini?.model || geminiModel})`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  providerSettings?.has_gemini_key ? "bg-emerald-500" : "bg-amber-400"
                }`}
              />
              <span>Gemini</span>
              {isActiveGemini && (
                <span className="hidden xl:inline text-[10px] text-zinc-400 tabular-mono">
                  {providerSettings?.gemini?.model || geminiModel}
                </span>
              )}
            </button>

            {profiles.map((prof) => {
              const isSelected =
                activeTarget.provider_type === "openai_compatible" &&
                activeTarget.profile_id === prof.id;
              return (
                <button
                  key={prof.id}
                  type="button"
                  disabled={switchingTarget}
                  onClick={() => handleQuickSwitch("openai_compatible", prof.id)}
                  className={`inline-flex items-center gap-1.5 rounded-sm px-2 py-0.5 text-[11px] font-medium cursor-pointer transition-colors ${
                    isSelected
                      ? "bg-zinc-800 text-zinc-100 border border-zinc-700"
                      : "text-zinc-400 hover:text-zinc-200 border border-transparent"
                  }`}
                  title={`${prof.label} (${prof.model}) — ${prof.key_count} key(s)`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      prof.has_key ? "bg-emerald-500" : "bg-amber-400"
                    }`}
                  />
                  <span className="max-w-[96px] truncate">{prof.label}</span>
                  {isSelected && (
                    <span className="hidden xl:inline text-[10px] text-zinc-400 tabular-mono">
                      {prof.model}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Drawer Toggle Button */}
          <button
            type="button"
            onClick={() => setDrawerOpen((prev) => !prev)}
            aria-expanded={drawerOpen}
            className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-[11px] font-medium cursor-pointer transition-colors ${
              drawerOpen
                ? "border-zinc-600 bg-zinc-800 text-zinc-100"
                : "border-zinc-800 bg-zinc-900 text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
            }`}
          >
            <Settings2 className="h-3.5 w-3.5 text-zinc-400" />
            <span className="hidden sm:inline">Providers</span>
            {!activeProviderReady && (
              <span className="h-1.5 w-1.5 rounded-full bg-amber-400" title="API key required" />
            )}
            {drawerOpen ? (
              <ChevronUp className="h-3 w-3 text-zinc-400" />
            ) : (
              <ChevronDown className="h-3 w-3 text-zinc-400" />
            )}
          </button>
        </div>
      </div>

      {bannerError && (
        <div className="px-3 py-1.5 border-t border-rose-500/30 bg-rose-500/10 text-rose-300 text-[11px] flex items-center justify-between">
          <span className="tabular-mono">{bannerError}</span>
          <button
            type="button"
            onClick={() => setBannerError(null)}
            className="text-rose-300 hover:text-rose-100 cursor-pointer"
            aria-label="Dismiss error"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Collapsible Provider Management Drawer */}
      {drawerOpen && (
        <div className="border-t border-zinc-800 bg-zinc-900/95 px-3 py-3 max-h-[75vh] overflow-y-auto">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            {/* Gemini Section */}
            <form
              onSubmit={handleSaveGemini}
              className="rounded-md border border-zinc-800 bg-zinc-950 p-3 flex flex-col gap-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      providerSettings?.has_gemini_key ? "bg-emerald-500" : "bg-amber-400"
                    }`}
                  />
                  <h2 className="text-[12px] font-semibold text-zinc-100 tracking-tight">
                    Google Gemini
                  </h2>
                  {isActiveGemini && (
                    <span className="rounded-sm border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] tabular-mono text-emerald-400">
                      ACTIVE
                    </span>
                  )}
                </div>
                {providerSettings?.gemini?.masked_key && (
                  <span className="text-[11px] tabular-mono text-zinc-400">
                    saved: {providerSettings.gemini.masked_key}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-zinc-400">Model</span>
                  <select
                    value={geminiModel}
                    onChange={(e) => setGeminiModel(e.target.value)}
                    className="h-8 rounded border border-zinc-800 bg-zinc-900 px-2 text-[12px] tabular-mono text-zinc-100 focus:outline-none focus:border-zinc-600 cursor-pointer"
                  >
                    {geminiModelOptions.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-zinc-400">
                    API Key (supports comma/newline keys for rotation)
                  </span>
                  <div className="flex items-center gap-1">
                    <div className="relative flex-1">
                      <input
                        type={showGeminiKey ? "text" : "password"}
                        value={geminiKeyInput}
                        onChange={(e) => setGeminiKeyInput(e.target.value)}
                        placeholder={
                          providerSettings?.has_gemini_key
                            ? "Enter new key or add rotation key..."
                            : "AIza..."
                        }
                        className="h-8 w-full rounded border border-zinc-800 bg-zinc-900 pl-2 pr-7 text-[12px] tabular-mono text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-600"
                      />
                      <button
                        type="button"
                        onClick={() => setShowGeminiKey((v) => !v)}
                        className="absolute right-1.5 top-1/2 -translate-y-1/2 text-zinc-500 hover:text-zinc-300 cursor-pointer"
                        aria-label={showGeminiKey ? "Hide API key" : "Show API key"}
                      >
                        {showGeminiKey ? (
                          <EyeOff className="h-3.5 w-3.5" />
                        ) : (
                          <Eye className="h-3.5 w-3.5" />
                        )}
                      </button>
                    </div>
                    <button
                      type="button"
                      onClick={handleStageGeminiKeys}
                      disabled={!geminiKeyInput.trim()}
                      className="h-8 px-2 rounded border border-zinc-800 bg-zinc-900 text-[11px] text-zinc-300 hover:border-zinc-700 hover:text-zinc-100 disabled:opacity-40 cursor-pointer"
                      title="Add key to rotation pool"
                    >
                      <Plus className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </label>
              </div>

              {geminiKeyPool.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                  <span className="text-[10px] text-zinc-500 tabular-mono">Rotation pool:</span>
                  {geminiKeyPool.map((k, idx) => (
                    <span
                      key={`${k}-${idx}`}
                      className={`inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-[10px] tabular-mono ${
                        idx === activeGeminiPoolIndex
                          ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                          : "border-zinc-800 bg-zinc-900 text-zinc-400"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => handleSelectGeminiPoolKey(idx)}
                        className="cursor-pointer hover:text-zinc-100"
                        title="Activate this Gemini key"
                      >
                        #{idx + 1} {showGeminiKey ? k : maskKeyClient(k)}
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setGeminiKeyPool((prev) => prev.filter((_, i) => i !== idx))
                        }
                        className="text-zinc-500 hover:text-rose-400 cursor-pointer"
                        aria-label="Remove key"
                      >
                        <X className="h-2.5 w-2.5" />
                      </button>
                    </span>
                  ))}
                </div>
              )}

              <div className="flex items-center justify-between gap-2 pt-1">
                <div className="flex items-center gap-2">
                  <button
                    type="submit"
                    disabled={geminiSaving}
                    className="h-7 px-2.5 rounded border border-zinc-700 bg-zinc-800 text-[11px] font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50 cursor-pointer transition-colors"
                  >
                    {geminiSaving ? "Saving..." : "Save Gemini"}
                  </button>
                  <button
                    type="button"
                    onClick={handleTestGemini}
                    disabled={geminiTesting}
                    className="h-7 px-2.5 rounded border border-zinc-800 bg-zinc-900 text-[11px] font-medium text-zinc-300 hover:border-zinc-700 hover:text-zinc-100 disabled:opacity-50 cursor-pointer transition-colors inline-flex items-center gap-1"
                  >
                    <Activity className="h-3 w-3" />
                    {geminiTesting ? "Testing..." : "Test"}
                  </button>
                </div>
                {!isActiveGemini && (
                  <button
                    type="button"
                    onClick={() => handleQuickSwitch("gemini")}
                    className="text-[11px] text-zinc-400 hover:text-zinc-100 cursor-pointer"
                  >
                    Set active
                  </button>
                )}
              </div>

              {geminiStatus && (
                <div
                  className={`rounded border px-2 py-1.5 text-[11px] tabular-mono flex items-center justify-between gap-2 ${
                    geminiStatus.ok
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                  }`}
                >
                  <span className="truncate">{geminiStatus.detail}</span>
                  {geminiStatus.latencyMs != null && (
                    <span className="shrink-0 text-[10px] opacity-80">
                      {geminiStatus.latencyMs}ms
                    </span>
                  )}
                </div>
              )}
            </form>

            {/* OpenAI-Compatible Section */}
            <form
              onSubmit={handleSaveOpenAI}
              className="rounded-md border border-zinc-800 bg-zinc-950 p-3 flex flex-col gap-2.5"
            >
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <div className="flex items-center gap-2">
                  <KeyRound className="h-3.5 w-3.5 text-zinc-400" />
                  <h2 className="text-[12px] font-semibold text-zinc-100 tracking-tight">
                    OpenAI-Compatible Profiles
                  </h2>
                </div>

                {/* Profile Selector + New Button */}
                <div className="flex items-center gap-1.5">
                  <select
                    value={isCreatingProfile ? "__new__" : selectedProfile?.id || ""}
                    onChange={(e) => {
                      if (e.target.value === "__new__") {
                        handleStartNewProfile();
                      } else {
                        handleSelectExistingProfile(e.target.value);
                      }
                    }}
                    className="h-7 rounded border border-zinc-800 bg-zinc-900 px-2 text-[11px] text-zinc-200 focus:outline-none focus:border-zinc-600 cursor-pointer"
                  >
                    {profiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label} ({p.key_count} keys)
                      </option>
                    ))}
                    <option value="__new__">+ New Profile</option>
                  </select>
                  <button
                    type="button"
                    onClick={handleStartNewProfile}
                    className="h-7 px-2 rounded border border-zinc-800 bg-zinc-900 text-[11px] text-zinc-300 hover:border-zinc-700 hover:text-zinc-100 cursor-pointer inline-flex items-center gap-1"
                  >
                    <Plus className="h-3 w-3" />
                    New
                  </button>
                </div>
              </div>

              {/* One-click Base URL Presets */}
              <div className="flex flex-wrap items-center gap-1">
                <span className="text-[10px] text-zinc-500 mr-1">Presets:</span>
                {OPENAI_URL_PRESETS.map((preset) => {
                  const isCurrent =
                    preset.base_url &&
                    profileBaseUrl.trim().replace(/\/+$/, "") === preset.base_url;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleApplyPreset(preset)}
                      className={`px-2 py-0.5 rounded-sm border text-[11px] cursor-pointer transition-colors ${
                        isCurrent
                          ? "border-zinc-600 bg-zinc-800 text-zinc-100"
                          : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200 hover:border-zinc-700"
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-zinc-400">Profile Label</span>
                  <input
                    type="text"
                    required
                    value={profileLabel}
                    onChange={(e) => setProfileLabel(e.target.value)}
                    placeholder="xAI Grok"
                    className="h-8 rounded border border-zinc-800 bg-zinc-900 px-2 text-[12px] text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-600"
                  />
                </label>

                <label className="flex flex-col gap-1 sm:col-span-2">
                  <span className="text-[11px] text-zinc-400">Base URL</span>
                  <input
                    type="url"
                    required
                    value={profileBaseUrl}
                    onChange={(e) => setProfileBaseUrl(e.target.value)}
                    placeholder="https://api.x.ai/v1"
                    className="h-8 rounded border border-zinc-800 bg-zinc-900 px-2 text-[12px] tabular-mono text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-600"
                  />
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                <label className="flex flex-col gap-1">
                  <span className="text-[11px] text-zinc-400">Model</span>
                  <input
                    type="text"
                    required
                    value={profileModel}
                    onChange={(e) => setProfileModel(e.target.value)}
                    placeholder="gpt-4o-mini"
                    className="h-8 rounded border border-zinc-800 bg-zinc-900 px-2 text-[12px] tabular-mono text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-600"
                  />
                </label>

                {/* Multi-key failover/rotation input */}
                <div className="sm:col-span-2 flex flex-col gap-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] text-zinc-400">
                      API Keys (one per line or comma-separated for rotation)
                    </span>
                    <button
                      type="button"
                      onClick={() => setShowNewKeys((v) => !v)}
                      className="text-[10px] text-zinc-500 hover:text-zinc-300 cursor-pointer inline-flex items-center gap-1"
                    >
                      {showNewKeys ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}
                      {showNewKeys ? "Mask" : "Reveal"}
                    </button>
                  </div>
                  <div className="flex gap-1">
                    <textarea
                      rows={2}
                      value={newKeysText}
                      onChange={(e) => setNewKeysText(e.target.value)}
                      placeholder="sk-...key1&#10;sk-...key2"
                      style={showNewKeys ? undefined : { WebkitTextSecurity: "disc" }}
                      className="flex-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] tabular-mono text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:border-zinc-600 resize-none"
                    />
                    <button
                      type="button"
                      onClick={handleAddStagedKeys}
                      disabled={!newKeysText.trim()}
                      className="px-2 rounded border border-zinc-800 bg-zinc-900 text-[11px] text-zinc-300 hover:border-zinc-700 hover:text-zinc-100 disabled:opacity-40 cursor-pointer"
                      title="Stage keys as chips"
                    >
                      Stage
                    </button>
                  </div>
                </div>
              </div>

              {/* Saved + Staged Key Chips */}
              {((!isCreatingProfile && selectedProfile?.masked_keys?.length > 0) ||
                stagedKeys.length > 0) && (
                <div className="flex flex-wrap items-center gap-1.5">
                  {!isCreatingProfile &&
                    selectedProfile?.masked_keys?.map((masked, idx) => {
                      const markedForRemoval = removedIndices.includes(idx);
                      return (
                        <span
                          key={`saved-${idx}`}
                          className={`inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-[10px] tabular-mono ${
                            markedForRemoval
                              ? "border-rose-500/30 bg-rose-500/10 text-rose-400 line-through"
                              : "border-zinc-800 bg-zinc-900 text-zinc-300"
                          }`}
                        >
                          <span>#{idx + 1} {masked}</span>
                          <button
                            type="button"
                            onClick={() =>
                              setRemovedIndices((prev) =>
                                prev.includes(idx)
                                  ? prev.filter((i) => i !== idx)
                                  : [...prev, idx]
                              )
                            }
                            className="text-zinc-500 hover:text-rose-400 cursor-pointer"
                            title={markedForRemoval ? "Undo removal" : "Mark key for removal"}
                          >
                            <X className="h-2.5 w-2.5" />
                          </button>
                        </span>
                      );
                    })}
                  {stagedKeys.map((k, idx) => (
                    <span
                      key={`staged-${idx}`}
                      className="inline-flex items-center gap-1 rounded-sm border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 text-[10px] tabular-mono text-sky-300"
                    >
                      <span>+ {showNewKeys ? k : maskKeyClient(k)}</span>
                      <button
                        type="button"
                        onClick={() =>
                          setStagedKeys((prev) => prev.filter((_, i) => i !== idx))
                        }
                        className="text-sky-400 hover:text-rose-300 cursor-pointer"
                        aria-label="Remove staged key"
                      >
                        <X className="h-2.5 w-2.5" />
                      </button>
                    </span>
                  ))}
                </div>
              )}

              <div className="flex items-center justify-between gap-2 pt-1 flex-wrap">
                <div className="flex items-center gap-2">
                  <button
                    type="submit"
                    disabled={openaiSaving}
                    className="h-7 px-2.5 rounded border border-zinc-700 bg-zinc-800 text-[11px] font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-50 cursor-pointer transition-colors inline-flex items-center gap-1"
                  >
                    <Check className="h-3 w-3" />
                    {openaiSaving ? "Saving..." : "Save Profile"}
                  </button>
                  <button
                    type="button"
                    onClick={handleTestOpenAI}
                    disabled={openaiTesting}
                    className="h-7 px-2.5 rounded border border-zinc-800 bg-zinc-900 text-[11px] font-medium text-zinc-300 hover:border-zinc-700 hover:text-zinc-100 disabled:opacity-50 cursor-pointer transition-colors inline-flex items-center gap-1"
                  >
                    <Activity className="h-3 w-3" />
                    {openaiTesting ? "Testing..." : "Test"}
                  </button>
                  {!isCreatingProfile && selectedProfile && (
                    <button
                      type="button"
                      onClick={handleDeleteProfile}
                      disabled={openaiDeleting}
                      className="h-7 px-2 rounded border border-zinc-800 bg-zinc-900 text-[11px] font-medium text-rose-400 hover:border-rose-500/40 hover:bg-rose-500/10 disabled:opacity-50 cursor-pointer transition-colors inline-flex items-center gap-1"
                    >
                      <Trash2 className="h-3 w-3" />
                      Delete
                    </button>
                  )}
                </div>

                {!isCreatingProfile &&
                  selectedProfile &&
                  !(
                    activeTarget.provider_type === "openai_compatible" &&
                    activeTarget.profile_id === selectedProfile.id
                  ) && (
                    <button
                      type="button"
                      onClick={() => handleQuickSwitch("openai_compatible", selectedProfile.id)}
                      className="text-[11px] text-zinc-400 hover:text-zinc-100 cursor-pointer"
                    >
                      Set active
                    </button>
                  )}
              </div>

              {openaiStatus && (
                <div
                  className={`rounded border px-2 py-1.5 text-[11px] tabular-mono flex items-center justify-between gap-2 ${
                    openaiStatus.ok
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                  }`}
                >
                  <span className="truncate">{openaiStatus.detail}</span>
                  {openaiStatus.latencyMs != null && (
                    <span className="shrink-0 text-[10px] opacity-80">
                      {openaiStatus.latencyMs}ms
                    </span>
                  )}
                </div>
              )}
            </form>
          </div>
        </div>
      )}
    </header>
  );
}
