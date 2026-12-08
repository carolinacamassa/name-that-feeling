"""JSON files on the vectors Volume, read and written from a local launcher.

A launcher that hands work to a Modal container through the Volume (a file saying what was
asked, a file the container writes) needs three things from the local side: put a JSON
file there, read one back whether or not it exists yet, and remove one before a launch so
the container starts from nothing.
"""

import io
import json

import modal

from name_that_feeling.infra import vectors_volume


def missing_on_volume(exc: Exception) -> bool:
    """Whether a Volume call failed because the file is not there; Modal reports that as
    one of several exception types depending on the call."""
    if isinstance(exc, (FileNotFoundError, modal.exception.NotFoundError)):
        return True
    return isinstance(exc, modal.exception.InvalidError) and "No such file" in str(exc)


def read_volume_json(path: str):
    """A JSON file of the vectors Volume, or None when it is not there."""
    try:
        return json.loads(b"".join(vectors_volume.read_file(path)).decode("utf-8"))
    except Exception as exc:
        if missing_on_volume(exc):
            return None
        raise


def remove_from_volume(path: str) -> None:
    """Remove a file of the vectors Volume; a file that is not there is left alone."""
    try:
        vectors_volume.remove_file(path)
    except Exception as exc:
        if not missing_on_volume(exc):
            raise


def write_volume_json(files: dict) -> None:
    """Write ``{Volume path: payload}`` as JSON files in one upload, replacing any there."""
    with vectors_volume.batch_upload(force=True) as batch:
        for path, payload in files.items():
            batch.put_file(io.BytesIO(json.dumps(payload, ensure_ascii=False).encode("utf-8")), path)
