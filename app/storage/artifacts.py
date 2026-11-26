"""Save and load Pydantic models as JSON or YAML files.

All paths are resolved inside a root directory (``artifacts`` by default).
A path that would escape that directory is rejected.
"""

import json
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from app.logging_config import get_logger, log_event

T = TypeVar("T", bound=BaseModel)

_JSON_SUFFIXES = {".json"}
_YAML_SUFFIXES = {".yaml", ".yml"}
_TEXT_SUFFIXES = {".txt", ".md"}
logger = get_logger("storage")


def _to_plain(data: BaseModel | dict[str, Any]) -> dict[str, Any]:
    if isinstance(data, BaseModel):
        dumped = data.model_dump(mode="json")
        if not isinstance(dumped, dict):
            raise TypeError("Only object models can be stored as artifacts.")
        return dumped
    return dict(data)


class ArtifactStore:
    """Read and write JSON and YAML artifacts under one root folder."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def save_json(self, relative_path: str, data: BaseModel | dict[str, Any]) -> Path:
        """Write ``data`` to a ``.json`` file and return the full path."""

        path = self._resolve(relative_path, _JSON_SUFFIXES)
        return self._write_text(path, json.dumps(_to_plain(data), indent=2, ensure_ascii=False) + "\n")

    def load_json(self, relative_path: str, model_type: type[T]) -> T:
        """Read a ``.json`` file and validate it as ``model_type``."""

        path = self._resolve(relative_path, _JSON_SUFFIXES)
        payload = json.loads(self._read_text(path))
        return model_type.model_validate(payload)

    def save_yaml(self, relative_path: str, data: BaseModel | dict[str, Any]) -> Path:
        """Write ``data`` to a ``.yaml`` or ``.yml`` file and return the full path."""

        path = self._resolve(relative_path, _YAML_SUFFIXES)
        text = yaml.safe_dump(
            _to_plain(data),
            sort_keys=False,
            allow_unicode=True,
        )
        return self._write_text(path, text)

    def load_yaml(self, relative_path: str, model_type: type[T]) -> T:
        """Read a YAML file and validate it as ``model_type``."""

        path = self._resolve(relative_path, _YAML_SUFFIXES)
        payload = yaml.safe_load(self._read_text(path))
        return model_type.model_validate(payload)

    def save_text(self, relative_path: str, text: str) -> Path:
        """Write exact UTF-8 text to a ``.txt`` or ``.md`` artifact under the root."""

        path = self._resolve(relative_path, _TEXT_SUFFIXES)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as artifact:
            artifact.write(text)
        log_event(logger, "Saved artifact", path=path.name, directory=str(path.parent))
        return path

    def load_text(self, relative_path: str) -> str:
        """Read a UTF-8 ``.txt`` or ``.md`` artifact."""

        path = self._resolve(relative_path, _TEXT_SUFFIXES)
        if not path.is_file():
            raise FileNotFoundError(f"Artifact not found: {path}")
        with path.open("r", encoding="utf-8", newline="") as artifact:
            return artifact.read()

    def list_artifacts(self, subdirectory: str = "") -> list[str]:
        """Return relative paths of JSON and YAML files under ``subdirectory``."""

        folder = self._resolve_directory(subdirectory)
        if not folder.exists():
            return []
        suffixes = _JSON_SUFFIXES | _YAML_SUFFIXES | _TEXT_SUFFIXES
        found: list[str] = []
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in suffixes:
                found.append(path.relative_to(self.root.resolve()).as_posix())
        return sorted(found)

    def _write_text(self, path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        log_event(logger, "Saved artifact", path=path.name, directory=str(path.parent))
        return path

    def _read_text(self, path: Path) -> str:
        if not path.is_file():
            raise FileNotFoundError(f"Artifact not found: {path}")
        return path.read_text(encoding="utf-8")

    def _resolve(self, relative_path: str, suffixes: set[str]) -> Path:
        if not relative_path or not relative_path.strip():
            raise ValueError("Artifact path is required.")
        suffix = Path(relative_path).suffix.lower()
        if suffix not in suffixes:
            expected = ", ".join(sorted(suffixes))
            raise ValueError(f"Path '{relative_path}' must end with: {expected}.")
        return self._inside_root(relative_path)

    def _resolve_directory(self, relative_path: str) -> Path:
        if relative_path.strip() in {"", "."}:
            return self.root.resolve()
        return self._inside_root(relative_path)

    def _inside_root(self, relative_path: str) -> Path:
        root = self.root.resolve()
        candidate = (root / relative_path).resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError(f"Artifact path must stay inside {root}.")
        return candidate
