"""Tests for downloading the corpus, without network."""

from pathlib import Path

import httpx

from traffic_law_assistant.corpus.fetch import ActSource, SyncStatus, load_manifest, sha256_hex, sync_corpus

ACTS = (ActSource("zsd", "DU/2019/2310"), ActSource("ewid", "DU/2026/724", prefer_html=False))


def make_client(calls: list[str], has_html: bool = True) -> httpx.Client:
    """Return a client that answers like the ELI API and records requested paths."""

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("/text.html"):
            return httpx.Response(200, content=b"<html>B-25</html>")
        if request.url.path.endswith("/text.pdf"):
            return httpx.Response(200, content=b"%PDF-1.7")
        return httpx.Response(200, json={"title": "Act title", "status": "obowiazujacy", "textHTML": has_html})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_first_sync_downloads_and_writes_manifest(tmp_path: Path) -> None:
    result = sync_corpus(make_client([]), tmp_path, ACTS)

    manifest = load_manifest(tmp_path)
    assert result == {"zsd": SyncStatus.DOWNLOADED, "ewid": SyncStatus.DOWNLOADED}
    assert manifest["zsd"]["file"] == "zsd.html"
    assert manifest["ewid"]["file"] == "ewid.pdf"
    assert manifest["zsd"]["sha256"] == sha256_hex(b"<html>B-25</html>")


def test_second_sync_changes_nothing(tmp_path: Path) -> None:
    sync_corpus(make_client([]), tmp_path, ACTS)
    before = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    calls: list[str] = []

    result = sync_corpus(make_client(calls), tmp_path, ACTS)

    assert calls == []
    assert set(result.values()) == {SyncStatus.UNCHANGED}
    assert (tmp_path / "manifest.json").read_text(encoding="utf-8") == before


def test_edited_file_is_detected_by_hash(tmp_path: Path) -> None:
    sync_corpus(make_client([]), tmp_path, ACTS)
    (tmp_path / "zsd.html").write_bytes(b"<html>edited</html>")

    result = sync_corpus(make_client([]), tmp_path, ACTS)

    assert result["zsd"] is SyncStatus.MODIFIED
    assert result["ewid"] is SyncStatus.UNCHANGED


def test_falls_back_to_pdf_when_html_is_missing(tmp_path: Path) -> None:
    calls: list[str] = []

    sync_corpus(make_client(calls, has_html=False), tmp_path, ACTS[:1])

    assert load_manifest(tmp_path)["zsd"]["file"] == "zsd.pdf"
    assert not any(path.endswith("/text.html") for path in calls)


def test_force_downloads_again(tmp_path: Path) -> None:
    sync_corpus(make_client([]), tmp_path, ACTS)

    result = sync_corpus(make_client([]), tmp_path, ACTS, force=True)

    assert set(result.values()) == {SyncStatus.DOWNLOADED}


def test_unified_text_comes_from_its_own_url(tmp_path: Path) -> None:
    calls: list[str] = []
    act = ActSource("prd", "DU/1997/602", text_url="https://eli.gov.pl/api/acts/DU/1997/602/text/U/D19970602Lj.pdf")

    sync_corpus(make_client(calls), tmp_path, (act,))

    entry = load_manifest(tmp_path)["prd"]
    assert entry["file"] == "prd.pdf"
    assert entry["text_kind"] == "unified"
    assert calls[-1] == "/api/acts/DU/1997/602/text/U/D19970602Lj.pdf"


def test_changed_source_is_downloaded_again(tmp_path: Path) -> None:
    sync_corpus(make_client([]), tmp_path, (ActSource("prd", "DU/2024/1251"),))
    act = ActSource("prd", "DU/1997/602", text_url="https://eli.gov.pl/api/acts/DU/1997/602/text/U/D19970602Lj.pdf")

    result = sync_corpus(make_client([]), tmp_path, (act,))

    assert result["prd"] is SyncStatus.DOWNLOADED
    assert load_manifest(tmp_path)["prd"]["eli"] == "DU/1997/602"
