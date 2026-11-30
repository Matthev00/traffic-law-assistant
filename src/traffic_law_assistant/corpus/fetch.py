"""Download legal acts from the Sejm ELI API and record them in a manifest."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import httpx

ELI_API = "https://api.sejm.gov.pl/eli/acts"
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class ActSource:
    """A legal act: its short id, ELI address, title and parsing options.

    `text_url` points to a unified text (all amendments applied by the Chancellery of the Sejm);
    without it the official text from the ELI API is used.
    """

    act_id: str
    eli: str
    title: str = ""
    prefer_html: bool = True
    with_signs: bool = False
    uses_sections: bool = False
    text_url: str = ""
    min_font_size: float = 11.0


ACTS: tuple[ActSource, ...] = (
    ActSource(
        "zsd",
        "DU/2019/2310",
        "Rozporządzenie w sprawie znaków i sygnałów drogowych",
        with_signs=True,
        uses_sections=True,
    ),
    ActSource(
        "prd",
        "DU/1997/602",
        "Prawo o ruchu drogowym",
        text_url="https://eli.gov.pl/api/acts/DU/1997/602/text/U/D19970602Lj.pdf",
    ),
    ActSource(
        "ukp",
        "DU/2025/1226",
        "Ustawa o kierujących pojazdami",
        text_url="https://eli.gov.pl/api/acts/DU/2025/1226/text/U/D20251226Lj.pdf",
    ),
    ActSource(
        "kw",
        "DU/1971/114",
        "Kodeks wykroczeń",
        text_url="https://eli.gov.pl/api/acts/DU/1971/114/text/U/D19710114Lj.pdf",
    ),
    ActSource(
        "ewid",
        "DU/2026/724",
        "Rozporządzenie w sprawie ewidencji kierujących",
        prefer_html=False,
        uses_sections=True,
        min_font_size=9.5,
    ),
)


class SyncStatus(StrEnum):
    """What happened to one act during a sync."""

    DOWNLOADED = "downloaded"
    UNCHANGED = "unchanged"
    MODIFIED = "modified"


def sha256_hex(data: bytes) -> str:
    """Return the SHA-256 hash of the bytes as hex."""
    return hashlib.sha256(data).hexdigest()


def load_manifest(corpus_dir: Path) -> dict[str, dict[str, str]]:
    """Read the manifest, or return an empty one."""
    path = corpus_dir / MANIFEST_NAME
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(corpus_dir: Path, manifest: dict[str, dict[str, str]]) -> None:
    """Write the manifest with stable key order."""
    path = corpus_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def local_status(corpus_dir: Path, entry: dict[str, str] | None, source: ActSource) -> SyncStatus | None:
    """Compare a saved file with its manifest entry; None means it must be downloaded."""
    if entry is None or entry.get("eli") != source.eli or entry.get("text_kind") != text_kind(source):
        return None
    path = corpus_dir / entry["file"]
    if not path.exists():
        return None
    if sha256_hex(path.read_bytes()) != entry["sha256"]:
        return SyncStatus.MODIFIED
    return SyncStatus.UNCHANGED


def text_kind(source: ActSource) -> str:
    """Return `unified` for a Chancellery unified text, `official` otherwise."""
    return "unified" if source.text_url else "official"


def download_act(client: httpx.Client, source: ActSource) -> tuple[bytes, str, str, dict]:
    """Fetch metadata and text of one act; return content, file extension, URL and metadata."""
    metadata = client.get(f"{ELI_API}/{source.eli}").raise_for_status().json()
    if source.text_url:
        url = source.text_url
        extension = url.rsplit(".", 1)[-1].lower()
    else:
        extension = "html" if source.prefer_html and metadata.get("textHTML") else "pdf"
        url = f"{ELI_API}/{source.eli}/text.{extension}"
    response = client.get(url).raise_for_status()
    return response.content, extension, url, metadata


def sync_corpus(
    client: httpx.Client,
    corpus_dir: Path,
    acts: tuple[ActSource, ...] = ACTS,
    force: bool = False,
) -> dict[str, SyncStatus]:
    """Download missing acts, keep unchanged ones and report files edited by hand."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(corpus_dir)
    result: dict[str, SyncStatus] = {}
    for source in acts:
        status = local_status(corpus_dir, manifest.get(source.act_id), source)
        if status is not None and not force:
            result[source.act_id] = status
            continue
        content, extension, url, metadata = download_act(client, source)
        file_name = f"{source.act_id}.{extension}"
        (corpus_dir / file_name).write_bytes(content)
        manifest[source.act_id] = {
            "act_id": source.act_id,
            "eli": source.eli,
            "title": str(metadata.get("title", "")),
            "status": str(metadata.get("status", "")),
            "url": url,
            "text_kind": text_kind(source),
            "file": file_name,
            "sha256": sha256_hex(content),
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        result[source.act_id] = SyncStatus.DOWNLOADED
    save_manifest(corpus_dir, manifest)
    return result
