"""Tests of the tariff chunks used by the control run."""

from traffic_law_assistant.tariff.chunks import CHUNKING, tariff_chunks


def test_one_chunk_per_code_with_points_and_fine_addresses() -> None:
    chunks = tariff_chunks()
    by_code = {chunk["source_ids"][0]: chunk for chunk in chunks}

    assert len(chunks) == 133
    assert by_code["ewid#zal1.H09"]["source_ids"] == ["ewid#zal1.H09", "grz#lp67"]
    assert "Punkty karne: 12." in by_code["ewid#zal1.H09"]["text"]
    assert "Mandat: 500 zł." in by_code["ewid#zal1.H09"]["text"]
    assert "od 100 do 300 zł" in by_code["ewid#zal1.H18"]["text"]
    assert all(chunk["chunking"] == CHUNKING for chunk in chunks)
