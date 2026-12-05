"""Thread-safe runtime registry for Gemini and multi-key OpenAI-compatible providers."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import threading
from typing import Literal, Optional

from backend.config import settings
from backend.models.schemas import (
    ActiveProviderTarget,
    GeminiSettingsView,
    OpenAIProfileView,
    ProvidersSettingsResponse,
)
from backend.providers.base import ModelProvider
from backend.providers.gemini_provider import GeminiProvider
from backend.providers.openai_provider import (
    DEFAULT_OPENAI_BASE_URL,
    OpenAIProvider,
    _clean_api_keys,
)


def mask_api_key(key: Optional[str]) -> Optional[str]:
    """Return a masked preview (e.g. ``sk-...4a9f``) without exposing the full key."""
    if not key:
        return None
    stripped = key.strip()
    if not stripped:
        return None
    if len(stripped) <= 2:
        return "****"
    if len(stripped) <= 8:
        return f"{'*' * max(len(stripped) - 2, 2)}{stripped[-2:]}"
    prefix_len = 3 if stripped[2] in "-_" else 4
    return f"{stripped[:prefix_len]}...{stripped[-4:]}"


def _slugify_profile_id(label: str) -> str:
    """Derive a clean URL-safe profile ID from a human-readable label."""
    slug = re.sub(r"[^a-z0-9]+", "-", label.strip().lower()).strip("-")
    return slug or "custom-profile"


@dataclass
class GeminiConfig:
    """In-memory Gemini provider configuration."""

    api_key: Optional[str] = None
    model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"


@dataclass
class OpenAIProfile:
    """In-memory OpenAI or OpenAI-compatible provider profile."""

    id: str
    label: str
    base_url: str = DEFAULT_OPENAI_BASE_URL
    model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    api_keys: list[str] = field(default_factory=list)


class ProviderRegistry:
    """Thread-safe registry managing Gemini and multi-profile OpenAI-compatible providers."""

    def __init__(
        self,
        presets_path: Optional[Path] = None,
        gemini_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        active_provider: Optional[str] = None,
        persist: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._persist = persist
        self._presets_path = presets_path or (settings.storage_dir / "provider_presets.json")
        self._cached_provider: Optional[ModelProvider] = None

        resolved_gemini_key = (
            gemini_api_key
            if gemini_api_key is not None
            else (settings.GEMINI_API_KEY or os.getenv("GEMINI_API_KEY"))
        )
        resolved_openai_key = (
            openai_api_key
            if openai_api_key is not None
            else (settings.openai_api_key or os.getenv("OPENAI_API_KEY"))
        )
        resolved_active = (
            active_provider
            if active_provider is not None
            else (settings.ACTIVE_PROVIDER or "gemini")
        ).strip().lower()

        self._gemini = GeminiConfig(
            api_key=(resolved_gemini_key or "").strip() or None,
            model=settings.GEMINI_MODEL,
            embedding_model=settings.GEMINI_EMBEDDING_MODEL,
        )

        initial_openai_keys = _clean_api_keys(api_key=resolved_openai_key)
        self._openai_profiles: list[OpenAIProfile] = [
            OpenAIProfile(
                id="openai",
                label="OpenAI",
                base_url=DEFAULT_OPENAI_BASE_URL,
                model=settings.openai_chat_model,
                embedding_model=settings.openai_embedding_model,
                api_keys=initial_openai_keys,
            )
        ]

        if resolved_active in {"openai", "openai_compatible"}:
            self._active_target = ActiveProviderTarget(
                provider_type="openai_compatible",
                profile_id="openai",
            )
        else:
            self._active_target = ActiveProviderTarget(
                provider_type="gemini",
                profile_id=None,
            )

        self._load_presets(initial_openai_keys=initial_openai_keys)

    def _load_presets(self, initial_openai_keys: list[str]) -> None:
        """Load non-secret provider presets and active selection from disk if available."""
        if not self._persist or not self._presets_path.exists():
            return

        try:
            raw = json.loads(self._presets_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return

        if not isinstance(raw, dict):
            return

        gemini_data = raw.get("gemini")
        if isinstance(gemini_data, dict):
            if isinstance(gemini_data.get("model"), str) and gemini_data["model"].strip():
                self._gemini.model = gemini_data["model"].strip()
            if (
                isinstance(gemini_data.get("embedding_model"), str)
                and gemini_data["embedding_model"].strip()
            ):
                self._gemini.embedding_model = gemini_data["embedding_model"].strip()

        profiles_data = raw.get("openai_profiles")
        if isinstance(profiles_data, list):
            loaded_profiles: list[OpenAIProfile] = []
            seen_ids: set[str] = set()
            for item in profiles_data:
                if not isinstance(item, dict):
                    continue
                profile_id = str(item.get("id") or "").strip()
                label = str(item.get("label") or "").strip()
                if not profile_id or not label or profile_id in seen_ids:
                    continue
                seen_ids.add(profile_id)
                base_url = (
                    str(item.get("base_url") or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
                    or DEFAULT_OPENAI_BASE_URL
                )
                model = str(item.get("model") or settings.openai_chat_model).strip()
                embedding_model = str(
                    item.get("embedding_model") or settings.openai_embedding_model
                ).strip()
                profile_keys = list(initial_openai_keys) if profile_id == "openai" else []
                loaded_profiles.append(
                    OpenAIProfile(
                        id=profile_id,
                        label=label,
                        base_url=base_url,
                        model=model,
                        embedding_model=embedding_model,
                        api_keys=profile_keys,
                    )
                )
            if loaded_profiles:
                self._openai_profiles = loaded_profiles

        target_data = raw.get("active_target")
        if isinstance(target_data, dict):
            provider_type = target_data.get("provider_type")
            profile_id = target_data.get("profile_id")
            if provider_type == "gemini":
                self._active_target = ActiveProviderTarget(
                    provider_type="gemini",
                    profile_id=None,
                )
            elif provider_type == "openai_compatible":
                if any(p.id == profile_id for p in self._openai_profiles):
                    self._active_target = ActiveProviderTarget(
                        provider_type="openai_compatible",
                        profile_id=profile_id,
                    )
                elif self._openai_profiles:
                    self._active_target = ActiveProviderTarget(
                        provider_type="openai_compatible",
                        profile_id=self._openai_profiles[0].id,
                    )
                else:
                    self._active_target = ActiveProviderTarget(
                        provider_type="gemini",
                        profile_id=None,
                    )

    def _save_presets(self) -> None:
        """Persist non-secret presets and active selection cleanly without storing API keys."""
        if not self._persist:
            return

        payload = {
            "gemini": {
                "model": self._gemini.model,
                "embedding_model": self._gemini.embedding_model,
            },
            "openai_profiles": [
                {
                    "id": profile.id,
                    "label": profile.label,
                    "base_url": profile.base_url,
                    "model": profile.model,
                    "embedding_model": profile.embedding_model,
                }
                for profile in self._openai_profiles
            ],
            "active_target": {
                "provider_type": self._active_target.provider_type,
                "profile_id": self._active_target.profile_id,
            },
        }
        self._presets_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._presets_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self._presets_path)

    def _invalidate_cache(self) -> None:
        self._cached_provider = None

    def _find_profile(self, profile_id: str) -> Optional[OpenAIProfile]:
        for profile in self._openai_profiles:
            if profile.id == profile_id:
                return profile
        return None

    def get_snapshot(self) -> ProvidersSettingsResponse:
        """Return a sanitized, secret-safe snapshot of all provider configurations."""
        with self._lock:
            has_gemini = bool(self._gemini.api_key)
            has_openai = any(bool(p.api_keys) for p in self._openai_profiles)
            active_label = (
                "gemini"
                if self._active_target.provider_type == "gemini"
                else (self._active_target.profile_id or "openai")
            )
            return ProvidersSettingsResponse(
                active_target=ActiveProviderTarget(
                    provider_type=self._active_target.provider_type,
                    profile_id=self._active_target.profile_id,
                ),
                active_provider=active_label,
                has_gemini_key=has_gemini,
                has_openai_key=has_openai,
                gemini=GeminiSettingsView(
                    model=self._gemini.model,
                    embedding_model=self._gemini.embedding_model,
                    has_key=has_gemini,
                    masked_key=mask_api_key(self._gemini.api_key),
                ),
                openai_profiles=[
                    OpenAIProfileView(
                        id=p.id,
                        label=p.label,
                        base_url=p.base_url,
                        model=p.model,
                        embedding_model=p.embedding_model,
                        key_count=len(p.api_keys),
                        has_key=bool(p.api_keys),
                        masked_keys=[
                            masked for k in p.api_keys if (masked := mask_api_key(k)) is not None
                        ],
                    )
                    for p in self._openai_profiles
                ],
            )

    def update_gemini(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ) -> None:
        """Update Gemini API key and/or model settings at runtime."""
        with self._lock:
            if api_key is not None:
                stripped = api_key.strip()
                self._gemini.api_key = stripped or None
            if model is not None and model.strip():
                self._gemini.model = model.strip()
            if embedding_model is not None and embedding_model.strip():
                self._gemini.embedding_model = embedding_model.strip()
            self._invalidate_cache()
            self._save_presets()

    def upsert_openai_profile(
        self,
        *,
        label: str,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        model: str = "gpt-4o-mini",
        embedding_model: Optional[str] = None,
        profile_id: Optional[str] = None,
        api_key: Optional[str] = None,
        api_keys: Optional[list[str]] = None,
        add_api_keys: Optional[list[str]] = None,
        remove_key_indices: Optional[list[int]] = None,
    ) -> OpenAIProfile:
        """Create or update an OpenAI-compatible provider profile."""
        normalized_label = label.strip()
        normalized_url = (base_url or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
        if not (normalized_url.startswith("http://") or normalized_url.startswith("https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        normalized_model = model.strip()
        if not normalized_label or not normalized_model:
            raise ValueError("label and model must not be blank.")

        resolved_id = (profile_id or "").strip() or _slugify_profile_id(normalized_label)

        with self._lock:
            existing = self._find_profile(resolved_id)
            if existing is None:
                initial_keys = _clean_api_keys(api_key=api_key, api_keys=api_keys)
                if add_api_keys:
                    initial_keys = _clean_api_keys(api_keys=initial_keys + list(add_api_keys))
                profile = OpenAIProfile(
                    id=resolved_id,
                    label=normalized_label,
                    base_url=normalized_url,
                    model=normalized_model,
                    embedding_model=(embedding_model or settings.openai_embedding_model).strip(),
                    api_keys=initial_keys,
                )
                self._openai_profiles.append(profile)
            else:
                existing.label = normalized_label
                existing.base_url = normalized_url
                existing.model = normalized_model
                if embedding_model is not None and embedding_model.strip():
                    existing.embedding_model = embedding_model.strip()

                if api_keys is not None or api_key is not None:
                    existing.api_keys = _clean_api_keys(api_key=api_key, api_keys=api_keys)
                if remove_key_indices:
                    drop_set = set(remove_key_indices)
                    existing.api_keys = [
                        k for idx, k in enumerate(existing.api_keys) if idx not in drop_set
                    ]
                if add_api_keys:
                    existing.api_keys = _clean_api_keys(
                        api_keys=existing.api_keys + list(add_api_keys)
                    )
                profile = existing

            self._invalidate_cache()
            self._save_presets()
            return OpenAIProfile(
                id=profile.id,
                label=profile.label,
                base_url=profile.base_url,
                model=profile.model,
                embedding_model=profile.embedding_model,
                api_keys=list(profile.api_keys),
            )

    def delete_openai_profile(self, profile_id: str) -> None:
        """Delete an OpenAI-compatible profile by ID, resetting active target if needed."""
        with self._lock:
            target = self._find_profile(profile_id)
            if target is None:
                raise KeyError(f"OpenAI-compatible profile '{profile_id}' not found.")

            self._openai_profiles = [p for p in self._openai_profiles if p.id != profile_id]
            if (
                self._active_target.provider_type == "openai_compatible"
                and self._active_target.profile_id == profile_id
            ):
                self._active_target = ActiveProviderTarget(
                    provider_type="gemini",
                    profile_id=None,
                )
            self._invalidate_cache()
            self._save_presets()

    def set_active_target(
        self,
        provider_type: Literal["gemini", "openai_compatible"],
        profile_id: Optional[str] = None,
    ) -> None:
        """Switch the active runtime provider or OpenAI-compatible profile."""
        with self._lock:
            if provider_type == "gemini":
                self._active_target = ActiveProviderTarget(
                    provider_type="gemini",
                    profile_id=None,
                )
            elif provider_type == "openai_compatible":
                resolved_profile_id = (profile_id or "").strip() or None
                if resolved_profile_id is None:
                    default_profile = self._find_profile("openai") or (
                        self._openai_profiles[0] if self._openai_profiles else None
                    )
                    if default_profile is None:
                        raise ValueError("No OpenAI-compatible profiles are configured.")
                    resolved_profile_id = default_profile.id
                elif self._find_profile(resolved_profile_id) is None:
                    raise KeyError(
                        f"OpenAI-compatible profile '{resolved_profile_id}' not found."
                    )
                self._active_target = ActiveProviderTarget(
                    provider_type="openai_compatible",
                    profile_id=resolved_profile_id,
                )
            else:
                raise ValueError(f"Unsupported provider_type: {provider_type!r}")

            self._invalidate_cache()
            self._save_presets()

    def build_gemini_provider(
        self,
        api_key_override: Optional[str] = None,
        model_override: Optional[str] = None,
    ) -> GeminiProvider:
        """Instantiate a ``GeminiProvider`` from current settings or overrides."""
        with self._lock:
            key = api_key_override.strip() if api_key_override and api_key_override.strip() else self._gemini.api_key
            model = model_override.strip() if model_override and model_override.strip() else self._gemini.model
            return GeminiProvider(
                api_key=key,
                model=model,
                embedding_model=self._gemini.embedding_model,
            )

    def build_provider(
        self,
        provider_type: Optional[Literal["gemini", "openai_compatible"]] = None,
        profile_id: Optional[str] = None,
        api_key_override: Optional[str] = None,
        base_url_override: Optional[str] = None,
        model_override: Optional[str] = None,
    ) -> ModelProvider:
        """Build a ``ModelProvider`` for the requested (or active) target."""
        with self._lock:
            target_type = provider_type or self._active_target.provider_type
            if target_type == "gemini":
                return self.build_gemini_provider(
                    api_key_override=api_key_override,
                    model_override=model_override,
                )

            target_profile_id = (profile_id or "").strip() or self._active_target.profile_id
            profile: Optional[OpenAIProfile] = (
                self._find_profile(target_profile_id) if target_profile_id else None
            )
            if profile is None and profile_id:
                if not (api_key_override and base_url_override):
                    raise KeyError(f"OpenAI-compatible profile '{profile_id}' not found.")

            if profile is None and self._openai_profiles and not (api_key_override and base_url_override):
                profile = self._openai_profiles[0]

            keys = (
                _clean_api_keys(api_key=api_key_override)
                if (api_key_override and api_key_override.strip())
                else (list(profile.api_keys) if profile else [])
            )
            base_url = (
                base_url_override.strip().rstrip("/")
                if (base_url_override and base_url_override.strip())
                else (profile.base_url if profile else DEFAULT_OPENAI_BASE_URL)
            )
            model = (
                model_override.strip()
                if (model_override and model_override.strip())
                else (profile.model if profile else settings.openai_chat_model)
            )
            embedding_model = (
                profile.embedding_model if profile else settings.openai_embedding_model
            )

            embedding_fallback: Optional[ModelProvider] = None
            if self._gemini.api_key:
                embedding_fallback = self.build_gemini_provider()

            return OpenAIProvider(
                api_keys=keys,
                base_url=base_url,
                model=model,
                embedding_model=embedding_model,
                embedding_provider=embedding_fallback,
            )

    def get_active_provider(self) -> ModelProvider:
        """Return the cached active ``ModelProvider``, rebuilding if config changed."""
        with self._lock:
            if self._cached_provider is None:
                self._cached_provider = self.build_provider()
            return self._cached_provider
