"""Shared test setup.

Clears ForgeAI environment variables so a developer's shell or .env file does
not change the defaults these tests expect. Individual tests opt into values
with monkeypatch.
"""

import os

import pytest

from app.config import clear_settings_cache


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    for key in list(os.environ):
        if key.upper().startswith("FORGEAI_"):
            monkeypatch.delenv(key, raising=False)
    # Run each test from an empty folder so a real .env in the project is ignored.
    monkeypatch.chdir(tmp_path)
    clear_settings_cache()
    yield
    clear_settings_cache()
