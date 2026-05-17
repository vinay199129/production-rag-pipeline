"""Unit tests for migration discovery + parsing (no DB required)."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.storage.migrations import MIGRATIONS_DIR, Migration, discover


def test_001_init_migration_is_discovered() -> None:
    discovered = discover(MIGRATIONS_DIR)
    versions = [m.version for m in discovered]
    assert "001" in versions
    init = next(m for m in discovered if m.version == "001")
    assert init.name == "001_init"
    assert "CREATE EXTENSION IF NOT EXISTS vector" in init.sql
    assert "CREATE TABLE documents" in init.sql
    assert "CREATE TABLE chunks" in init.sql
    assert "vector(1024)" in init.sql


def test_migrations_are_lexicographically_ordered() -> None:
    versions = [m.version for m in discover(MIGRATIONS_DIR)]
    assert versions == sorted(versions)


def test_checksums_are_stable_for_unchanged_content(tmp_path: Path) -> None:
    sql_file = tmp_path / "001_foo.sql"
    sql_file.write_text("SELECT 1;\n", encoding="utf-8")
    m1 = Migration.from_path(sql_file)
    m2 = Migration.from_path(sql_file)
    assert m1 is not None and m2 is not None
    assert m1.checksum == m2.checksum
    assert len(m1.checksum) == 64  # sha256 hex


def test_invalid_filenames_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "001_foo.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "no_version.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "readme.md").write_text("ignored", encoding="utf-8")
    discovered = discover(tmp_path)
    assert [m.name for m in discovered] == ["001_foo"]


def test_missing_directory_returns_empty() -> None:
    assert discover(Path("/definitely/does/not/exist/__")) == []


@pytest.mark.parametrize(
    "filename",
    ["001_init.sql", "002_add_chunks.sql", "010_rename.sql"],
)
def test_version_regex_accepts_valid_names(tmp_path: Path, filename: str) -> None:
    p = tmp_path / filename
    p.write_text("-- noop", encoding="utf-8")
    m = Migration.from_path(p)
    assert m is not None
    assert m.version == filename.split("_", 1)[0]


@pytest.mark.parametrize(
    "filename",
    ["init.sql", "1_init.sql", "001.sql", "001-init.sql", "abc_init.sql"],
)
def test_version_regex_rejects_invalid_names(tmp_path: Path, filename: str) -> None:
    p = tmp_path / filename
    p.write_text("-- noop", encoding="utf-8")
    assert Migration.from_path(p) is None
