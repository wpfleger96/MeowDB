from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from meowdb.api.auth import require_auth
from meowdb.api.limits import RateLimit
from meowdb.api.models import FeedbackRequest, SoundListResponse, SoundResponse, UpdateSoundRequest
from meowdb.api.streaming import safe_path
from meowdb.api.visitor import visitor_id
from meowdb.config import MP3_DIR, WAV_DIR
from meowdb.similarity import update_library_uniqueness
from meowdb.storage import delete_from_s3, is_s3_enabled, is_s3_key, mp3_key, wav_key

router = APIRouter()

# Per client address: generous for someone mashing the MEOW button, tight for a script.
_play_limit = RateLimit(limit=60, window=60)
_vote_limit = RateLimit(limit=30, window=60)


def _sound_to_response(sound: dict) -> SoundResponse:  # type: ignore[type-arg]
    mp3_path = sound.get("mp3_path", "")
    wav_path = sound.get("wav_path", "")
    mp3_url = f"/api/audio/{sound['id']}" if mp3_path else None
    wav_url = f"/api/audio/{sound['id']}/wav" if wav_path else None
    return SoundResponse(
        id=sound["id"],
        timestamp=sound.get("timestamp") or "",
        duration_ms=sound["duration_ms"],
        labels=sound.get("labels") or [],
        play_count=sound.get("play_count") or 0,
        upvote_count=sound.get("upvote_count") or 0,
        downvote_count=sound.get("downvote_count") or 0,
        created_at=sound.get("created_at") or "",
        wav_url=wav_url,
        mp3_url=mp3_url,
        waveform_data=sound.get("waveform_data") or [],
        recorded_at=sound.get("recorded_at"),
        title=sound.get("title"),
        animal_uniqueness_score=sound.get("animal_uniqueness_score"),
        species_uniqueness_score=sound.get("species_uniqueness_score"),
        animal_id=sound["animal_id"],
        animal_name=sound.get("animal_name"),
        animal_species=sound.get("animal_species"),
        photo=None,
    )


# /sounds/random MUST be registered before /{id} — see Gotcha 2 in PLAN
@router.get("/sounds/random", response_model=SoundResponse)
async def get_random_sound(
    request: Request,
    exclude: str | None = None,
    exclude_photo: str | None = None,
) -> SoundResponse:
    db = request.app.state.db
    sound = db.get_random_sound(exclude_id=exclude)
    if sound is None:
        raise HTTPException(status_code=404, detail="No sounds in library")
    response = _sound_to_response(sound)
    photo_row = db.get_random_photo_for_animal(sound["animal_id"], exclude_id=exclude_photo)
    if photo_row is not None:
        from meowdb.api.converters import photo_to_response

        response = response.model_copy(update={"photo": photo_to_response(photo_row)})
    return response


@router.get("/sounds", response_model=SoundListResponse)
async def list_sounds(
    request: Request,
    sort: str = "newest",
    label: list[str] | None = None,
    animal_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> SoundListResponse:
    db = request.app.state.db
    limit = max(1, min(limit, 500))
    offset = max(0, offset)
    label_filter = label[0] if label else None
    try:
        rows = db.get_all(
            sort=sort, label_filter=label_filter, animal_id=animal_id, limit=limit, offset=offset
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    total = db.get_count(label_filter=label_filter, animal_id=animal_id)
    items = [_sound_to_response(s) for s in rows]
    return SoundListResponse(items=items, total=total, limit=limit, offset=offset)


@router.patch("/sounds/{sound_id}", response_model=SoundResponse)
async def update_sound(
    sound_id: str,
    body: UpdateSoundRequest,
    request: Request,
    _: None = Depends(require_auth),
) -> SoundResponse:
    db = request.app.state.db
    if body.labels is not None:
        if not db.update_labels(sound_id, body.labels):
            raise HTTPException(status_code=404, detail="Sound not found")
    update_fields = {}
    if body.title is not None:
        update_fields["title"] = body.title
    if body.recorded_at is not None:
        update_fields["recorded_at"] = body.recorded_at
    if update_fields:
        if not db.update_sound(sound_id, update_fields):
            raise HTTPException(status_code=404, detail="Sound not found")
    sound = db.get_by_id(sound_id)
    if sound is None:
        raise HTTPException(status_code=404, detail="Sound not found")
    return _sound_to_response(sound)


@router.delete("/sounds/{sound_id}", status_code=204)
async def delete_sound(
    sound_id: str, request: Request, _: None = Depends(require_auth)
) -> Response:
    db = request.app.state.db
    sound = db.get_by_id(sound_id)
    if sound is None:
        raise HTTPException(status_code=404, detail="Sound not found")

    wav_path_str = sound.get("wav_path", "")
    mp3_path_str = sound.get("mp3_path", "")
    if wav_path_str:
        if is_s3_enabled() and is_s3_key(wav_path_str):
            await delete_from_s3(wav_key(sound_id))
        else:
            try:
                Path(safe_path(Path(wav_path_str), WAV_DIR)).unlink(missing_ok=True)
            except ValueError:
                pass
    if mp3_path_str:
        if is_s3_enabled() and is_s3_key(mp3_path_str):
            await delete_from_s3(mp3_key(sound_id))
        else:
            try:
                Path(safe_path(Path(mp3_path_str), MP3_DIR)).unlink(missing_ok=True)
            except ValueError:
                pass

    db.delete(sound_id)
    await run_in_threadpool(update_library_uniqueness, db, [])
    return Response(status_code=204)


@router.post("/sounds/{sound_id}/play", status_code=204, dependencies=[Depends(_play_limit)])
async def play_sound(sound_id: str, request: Request) -> Response:
    db = request.app.state.db
    if not db.increment_play_count(sound_id):
        raise HTTPException(status_code=404, detail="Sound not found")
    return Response(status_code=204)


# Returns None rather than a Response so FastAPI keeps visitor_id's Set-Cookie header.
@router.post("/sounds/{sound_id}/feedback", status_code=204, dependencies=[Depends(_vote_limit)])
async def feedback_sound(
    sound_id: str,
    body: FeedbackRequest,
    request: Request,
    visitor: str = Depends(visitor_id),
) -> None:
    if not request.app.state.db.cast_vote(sound_id, visitor, is_upvote=body.vote == "up"):
        raise HTTPException(status_code=404, detail="Sound not found")
