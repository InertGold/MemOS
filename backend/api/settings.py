"""Runtime provider and multi-key settings API router."""

import time
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, status

from backend.api.deps import get_provider_registry
from backend.models.schemas import (
    ProviderSettingsUpdateRequest,
    ProvidersSettingsResponse,
    ProviderTestRequest,
    ProviderTestResponse,
)
from backend.providers.gemini_provider import GeminiProvider
from backend.providers.registry import ProviderRegistry

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("/providers", response_model=ProvidersSettingsResponse)
def get_provider_settings(
    registry: ProviderRegistry = Depends(get_provider_registry),
) -> ProvidersSettingsResponse:
    """Return active provider target, saved profiles, and masked API key previews."""
    return registry.get_snapshot()


@router.post("/providers", response_model=ProvidersSettingsResponse)
def update_provider_settings(
    payload: ProviderSettingsUpdateRequest,
    registry: ProviderRegistry = Depends(get_provider_registry),
) -> ProvidersSettingsResponse:
    """Update Gemini key/model, manage OpenAI-compatible profiles, or switch active provider."""
    gemini_api_key = (
        payload.gemini.api_key if payload.gemini and payload.gemini.api_key is not None else payload.gemini_api_key
    )
    gemini_model = (
        payload.gemini.model if payload.gemini and payload.gemini.model is not None else payload.gemini_model
    )
    gemini_embedding_model = (
        payload.gemini.embedding_model
        if payload.gemini and payload.gemini.embedding_model is not None
        else payload.gemini_embedding_model
    )
    if (
        gemini_api_key is not None
        or gemini_model is not None
        or gemini_embedding_model is not None
    ):
        registry.update_gemini(
            api_key=gemini_api_key,
            model=gemini_model,
            embedding_model=gemini_embedding_model,
        )

    if payload.delete_profile_id:
        try:
            registry.delete_openai_profile(payload.delete_profile_id.strip())
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    if payload.upsert_profile is not None:
        up = payload.upsert_profile
        try:
            registry.upsert_openai_profile(
                profile_id=up.id,
                label=up.label,
                base_url=up.base_url,
                model=up.model,
                embedding_model=up.embedding_model,
                api_key=up.api_key,
                api_keys=up.api_keys,
                add_api_keys=up.add_api_keys,
                remove_key_indices=up.remove_key_indices,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    if payload.active_target is not None:
        try:
            registry.set_active_target(
                provider_type=payload.active_target.provider_type,
                profile_id=payload.active_target.profile_id,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
    elif payload.active_provider_type is not None or payload.active_profile_id is not None:
        target_type = payload.active_provider_type or "openai_compatible"
        try:
            registry.set_active_target(
                provider_type=target_type,
                profile_id=payload.active_profile_id,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    return registry.get_snapshot()


@router.post("/providers/test", response_model=ProviderTestResponse)
def test_provider_connection(
    payload: Optional[ProviderTestRequest] = Body(default=None),
    registry: ProviderRegistry = Depends(get_provider_registry),
) -> ProviderTestResponse:
    """Run a lightweight connectivity and key verification check on the selected provider."""
    snapshot = registry.get_snapshot()
    req = payload or ProviderTestRequest()
    target_type = req.provider_type or snapshot.active_target.provider_type
    target_profile_id = (
        req.profile_id
        if req.profile_id is not None
        else (snapshot.active_target.profile_id if target_type == "openai_compatible" else None)
    )

    try:
        provider = registry.build_provider(
            provider_type=target_type,
            profile_id=target_profile_id,
            api_key_override=req.api_key,
            base_url_override=req.base_url,
            model_override=req.model,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    started = time.perf_counter()
    if isinstance(provider, GeminiProvider):
        try:
            token_result = provider.client.models.count_tokens(
                model=provider.model,
                contents="MemOS provider ping",
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return ProviderTestResponse(
                ok=True,
                provider_type="gemini",
                profile_id=None,
                model=provider.model,
                detail="Gemini API key verified via token-count check.",
                token_count=int(token_result.total_tokens or 0),
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return ProviderTestResponse(
                ok=False,
                provider_type="gemini",
                profile_id=None,
                model=provider.model,
                detail=str(exc),
                latency_ms=elapsed_ms,
            )

    try:
        provider.generate(
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5,
            temperature=0.0,
        )
        token_count = provider.count_tokens("MemOS provider ping")
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ProviderTestResponse(
            ok=True,
            provider_type="openai_compatible",
            profile_id=target_profile_id,
            model=provider.chat_model_name,
            detail="OpenAI-compatible endpoint verified.",
            token_count=token_count,
            latency_ms=elapsed_ms,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ProviderTestResponse(
            ok=False,
            provider_type="openai_compatible",
            profile_id=target_profile_id,
            model=provider.chat_model_name,
            detail=str(exc),
            latency_ms=elapsed_ms,
        )
