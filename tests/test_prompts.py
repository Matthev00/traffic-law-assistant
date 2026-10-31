"""Tests of prompt versioning."""

import json

import pytest

from traffic_law_assistant.prompts import registry


@pytest.fixture
def prompts_dir(tmp_path, monkeypatch: pytest.MonkeyPatch):
    directory = tmp_path / "prompts"
    (directory / "bare").mkdir(parents=True)
    (directory / "bare" / "v1.md").write_text("pierwsza", encoding="utf-8")
    manifest = directory / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(registry, "PROMPTS_DIR", directory)
    monkeypatch.setattr(registry, "MANIFEST_PATH", manifest)
    registry.register_new_prompts()
    return directory


def test_repository_prompts_match_manifest() -> None:
    assert registry.verify_all_prompts() == []


def test_load_returns_latest_version(prompts_dir) -> None:
    (prompts_dir / "bare" / "v2.md").write_text("druga", encoding="utf-8")
    (prompts_dir / "bare" / "v10.md").write_text("dziesiąta", encoding="utf-8")
    registry.register_new_prompts()

    assert registry.load_prompt("bare").ref.version == "v10"
    assert registry.load_prompt("bare", "v1").text == "pierwsza"


def test_editing_a_registered_prompt_fails(prompts_dir) -> None:
    (prompts_dir / "bare" / "v1.md").write_text("zmieniona", encoding="utf-8")

    with pytest.raises(registry.PromptIntegrityError):
        registry.load_prompt("bare")
    assert registry.verify_all_prompts() == ["bare/v1.md changed after registration"]


def test_registering_never_overwrites_a_hash(prompts_dir) -> None:
    original = json.loads((prompts_dir / "manifest.json").read_text(encoding="utf-8"))
    (prompts_dir / "bare" / "v1.md").write_text("zmieniona", encoding="utf-8")

    assert registry.register_new_prompts() == []
    assert json.loads((prompts_dir / "manifest.json").read_text(encoding="utf-8")) == original


def test_unregistered_prompt_is_reported(prompts_dir) -> None:
    (prompts_dir / "bare" / "v2.md").write_text("druga", encoding="utf-8")

    assert registry.verify_all_prompts() == ["bare/v2.md is not registered"]
