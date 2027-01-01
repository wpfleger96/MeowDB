from __future__ import annotations

import logging
import os
import tempfile
import uuid

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from meowdb.api.auth import require_auth
from meowdb.api.converters import photo_to_response
from meowdb.api.models import (
    AnimalListResponse,
    AnimalResponse,
    CreateAnimalRequest,
    PhotoEditRequest,
    PhotoListResponse,
    PhotoResponse,
)
from meowdb.api.request_limits import MAX_PHOTO_BYTES
from meowdb.api.streaming import safe_path, save_upload
from meowdb.config import MP3_DIR, PHOTOS_DIR, WAV_DIR
from meowdb.photos import optimize_photo
from meowdb.similarity import update_library_uniqueness
from meowdb.species import SPECIES_REGISTRY
from meowdb.storage import (
    S3NotFoundError,
    delete_from_s3,
    download_from_s3,
    is_s3_enabled,
    is_s3_key,
    photo_key,
    upload_to_s3,
)

_logger = logging.getLogger(__name__)

router = APIRouter(prefix="/animals", tags=["animals"])

_ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".heif"}


def _animal_to_response(animal: dict) -> AnimalResponse:  # type: ignore[type-arg]
    return AnimalResponse(
        id=animal["id"],
        name=animal["name"],
        species=animal["species"],
        created_at=animal["created_at"],
        sound_count=animal.get("sound_count", 0),
        photo_count=animal.get("photo_count", 0),
    )


@router.get("", response_model=AnimalListResponse)
async def list_animals(request: Request) -> AnimalListResponse:
    db = request.app.state.db
    animals = db.get_animals()
    return AnimalListResponse(items=[_animal_to_response(a) for a in animals])


@router.post("", response_model=AnimalResponse, status_code=201)
async def create_animal(
    body: CreateAnimalRequest,
    request: Request,
    _: None = Depends(require_auth),
) -> AnimalResponse:
    if not body.name or not body.name.strip():
        raise HTTPException(status_code=400, detail="name must not be empty")
    if not body.species or not body.species.strip():
        raise HTTPException(status_code=400, detail="species must not be empty")

    species = body.species.strip().lower()
    if species not in SPECIES_REGISTRY:
        valid = ", ".join(sorted(SPECIES_REGISTRY))
        raise HTTPException(
            status_code=400,
            detail=f"Unknown species {species!r}; valid: {valid}",
        )

    db = request.app.state.db
    animal_id = db.add_animal(body.name.strip(), species)
    animal = db.get_animal(animal_id)
    return _animal_to_response(animal)


@router.delete("/{animal_id}", status_code=204)
async def delete_animal(
    animal_id: str,
    request: Request,
    _: None = Depends(require_auth),
) -> None:
    db = request.app.state.db
    result = db.delete_animal(animal_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Animal not found")

    for audio_path in result.get("audio_paths", []):
        if is_s3_enabled() and is_s3_key(audio_path):
            try:
                await delete_from_s3(audio_path)
            except Exception:
                _logger.warning("Failed to remove S3 audio object %s", audio_path)
            continue
        p = Path(audio_path)
        base = MP3_DIR if p.suffix.lower() == ".mp3" else WAV_DIR
        try:
            safe_path(p, base).unlink(missing_ok=True)
        except ValueError:
            _logger.warning("Skipping out-of-bounds audio file %s", audio_path)
        except OSError:
            _logger.warning("Failed to remove audio file %s", audio_path)

    for photo_filename in result.get("photo_filenames", []):
        try:
            safe_path(PHOTOS_DIR / photo_filename, PHOTOS_DIR).unlink(missing_ok=True)
        except ValueError:
            _logger.warning("Skipping out-of-bounds photo file %s", photo_filename)
        except OSError:
            _logger.warning("Failed to remove photo file %s", photo_filename)
        if is_s3_enabled():
            try:
                await delete_from_s3(photo_key(photo_filename))
            except Exception:
                _logger.warning("Failed to remove S3 photo object %s", photo_filename)

    await run_in_threadpool(update_library_uniqueness, db, [])


@router.get("/{animal_id}/photos", response_model=PhotoListResponse)
async def list_animal_photos(animal_id: str, request: Request) -> PhotoListResponse:
    db = request.app.state.db
    if not db.animal_exists(animal_id):
        raise HTTPException(status_code=404, detail="Animal not found")
    photos = db.get_photos(animal_id=animal_id)
    return PhotoListResponse(items=[photo_to_response(p) for p in photos])


@router.post(
    "/{animal_id}/photos",
    response_model=PhotoResponse,
    status_code=201,
    max_body_size=MAX_PHOTO_BYTES,
)
async def upload_animal_photo(
    animal_id: str,
    request: Request,
    file: UploadFile,
    _: None = Depends(require_auth),
) -> PhotoResponse:
    db = request.app.state.db
    if not db.animal_exists(animal_id):
        raise HTTPException(status_code=404, detail="Animal not found")

    source_filename = file.filename or "photo"
    suffix = Path(source_filename).suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {suffix!r}")

    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    photo_id = str(uuid.uuid4())
    dest_filename = f"{photo_id}{suffix}"
    dest_path = PHOTOS_DIR / dest_filename

    try:
        await save_upload(file, dest_path, MAX_PHOTO_BYTES, "Photo exceeds 20 MB limit")
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except OSError as err:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Failed to store upload") from err

    # Publishing the original on failure would skip the metadata strip and serve
    # arbitrary bytes as an image, so an unreadable photo is refused.
    optimized_path = dest_path.with_suffix(".webp")
    try:
        await run_in_threadpool(optimize_photo, dest_path)
    except Exception as exc:
        optimized_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Could not read image") from exc
    finally:
        if dest_path != optimized_path:
            dest_path.unlink(missing_ok=True)
    dest_filename = optimized_path.name

    if is_s3_enabled():
        final_path = PHOTOS_DIR / dest_filename
        key = photo_key(dest_filename)
        try:
            await upload_to_s3(final_path, key)
        except Exception:
            final_path.unlink(missing_ok=True)
            raise
        try:
            db.add_photo(dest_filename, animal_id, photo_id=photo_id)
        except Exception:
            try:
                await delete_from_s3(key)
            except Exception:
                pass
            final_path.unlink(missing_ok=True)
            raise
        final_path.unlink(missing_ok=True)
    else:
        db.add_photo(dest_filename, animal_id, photo_id=photo_id)

    photo = db.get_photo(photo_id)
    return photo_to_response(photo)


@router.get("/{animal_id}/photos/random", response_model=PhotoResponse)
async def get_random_animal_photo(
    animal_id: str,
    request: Request,
    exclude: str | None = None,
) -> PhotoResponse:
    db = request.app.state.db
    if not db.animal_exists(animal_id):
        raise HTTPException(status_code=404, detail="Animal not found")
    photo = db.get_random_photo_for_animal(animal_id, exclude_id=exclude)
    if photo is None:
        raise HTTPException(status_code=404, detail="No photos available for this animal")
    return photo_to_response(photo)


@router.delete("/{animal_id}/photos/{photo_id}", status_code=204)
async def delete_animal_photo(
    animal_id: str,
    photo_id: str,
    request: Request,
    _: None = Depends(require_auth),
) -> None:
    db = request.app.state.db
    photo = db.get_photo(photo_id)
    if photo is None or photo.get("animal_id") != animal_id:
        raise HTTPException(status_code=404, detail="Photo not found")

    filename = photo["filename"]
    path = PHOTOS_DIR / filename
    if path.exists():
        try:
            safe_path(path, PHOTOS_DIR)
            path.unlink(missing_ok=True)
        except ValueError:
            pass
    if is_s3_enabled():
        await delete_from_s3(photo_key(filename))

    db.delete_photo(photo_id)


def _apply_edit(path: Path, body: PhotoEditRequest) -> tuple[Path, str | None]:
    """Returns (final_path, new_filename_if_changed)."""
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw)
        if body.action == "rotate":
            method = (
                Image.Transpose.ROTATE_270 if body.direction == "cw" else Image.Transpose.ROTATE_90
            )
            result = img.transpose(method)
        elif body.action == "flip":
            method = (
                Image.Transpose.FLIP_LEFT_RIGHT
                if body.axis == "horizontal"
                else Image.Transpose.FLIP_TOP_BOTTOM
            )
            result = img.transpose(method)
        else:  # crop
            w, h = img.size
            left = round(body.x * w)  # type: ignore[operator]
            upper = round(body.y * h)  # type: ignore[operator]
            right = round((body.x + body.width) * w)  # type: ignore[operator]
            lower = round((body.y + body.height) * h)  # type: ignore[operator]
            result = img.crop((left, upper, right, lower))

    if path.suffix.lower() != ".webp":
        new_path = path.with_suffix(".webp")
        result.save(new_path, format="WEBP", quality=85)
        path.unlink(missing_ok=True)
        return new_path, new_path.name
    else:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".webp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        result.save(tmp_path, format="WEBP", quality=85)
        os.replace(tmp_path, path)
        return path, None


@router.post("/{animal_id}/photos/{photo_id}/edit", response_model=PhotoResponse)
async def edit_animal_photo(
    animal_id: str,
    photo_id: str,
    body: PhotoEditRequest,
    request: Request,
    _: None = Depends(require_auth),
) -> PhotoResponse:
    db = request.app.state.db
    photo = db.get_photo(photo_id)
    if photo is None or photo.get("animal_id") != animal_id:
        raise HTTPException(status_code=404, detail="Photo not found")

    new_filename: str | None = None

    if is_s3_enabled():
        orig_suffix = Path(photo["filename"]).suffix.lower()
        if orig_suffix not in _ALLOWED_SUFFIXES:
            orig_suffix = ".webp"
        PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=PHOTOS_DIR, prefix="_edit_", suffix=orig_suffix, delete=False
        ) as _f:
            tmp_path = Path(_f.name)
        edited_path: Path | None = None
        try:
            try:
                await download_from_s3(photo_key(photo["filename"]), tmp_path)
            except S3NotFoundError:
                raise HTTPException(status_code=404, detail="Photo file not found") from None
            try:
                edit_result, tmp_new_filename = await run_in_threadpool(_apply_edit, tmp_path, body)
            except (OSError, ValueError) as exc:
                _logger.warning("Photo edit failed for %s: %s", photo_id, exc)
                raise HTTPException(status_code=500, detail="Failed to edit photo") from exc
            edited_path = edit_result
            if tmp_new_filename is not None:
                new_filename = f"{Path(photo['filename']).stem}.webp"
            target_filename = new_filename or photo["filename"]
            await upload_to_s3(edit_result, photo_key(target_filename))
            if new_filename is not None:
                await delete_from_s3(photo_key(photo["filename"]))
        finally:
            tmp_path.unlink(missing_ok=True)
            if edited_path is not None and edited_path != tmp_path:
                edited_path.unlink(missing_ok=True)
    else:
        path = PHOTOS_DIR / photo["filename"]
        if not path.exists():
            raise HTTPException(status_code=404, detail="Photo file not found on disk")

        try:
            path = safe_path(path, PHOTOS_DIR)
        except ValueError:
            raise HTTPException(status_code=403, detail="Access denied") from None

        try:
            _final_path, new_filename = await run_in_threadpool(_apply_edit, path, body)
        except (OSError, ValueError) as exc:
            _logger.warning("Photo edit failed for %s: %s", photo_id, exc)
            raise HTTPException(status_code=500, detail="Failed to edit photo") from exc

    if new_filename is not None:
        db.update_photo_filename(photo_id, new_filename)
    else:
        db.touch_photo(photo_id)
    return photo_to_response(db.get_photo(photo_id))
