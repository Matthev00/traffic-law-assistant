"""Tests for parsing act text extracted from PDF."""

from traffic_law_assistant.corpus.chunking import structural_chunks
from traffic_law_assistant.corpus.text_parser import parse_act_text
from traffic_law_assistant.corpus.units import UnitType

PRD_TEXT = """Dz. U. 1997 Nr 98 poz. 602
U S T AWA
z dnia 20 czerwca 1997 r.
DZIAŁ II
Ruch drogowy
Rozdział 3
Ruch pojazdów
Oddział 11
Przepisy dodatkowe o ruchu rowerów, hulajnóg elektrycznych, urządzeń
transportu osobistego
Art. 33. 1. Kierujący rowerem jest obowiązany korzystać z drogi dla
rowerów.
1a. Kierujący rowerem może zatrzymać się w śluzie.
1b. Kierujący rowerem, który nie ukończył 16 roku życia, jest obowiązany
używać kasku ochro nnego. Kask ochronnego wzoru.
2. (uchylony)
Art. 34\u201344. (uchylone)
Art. 45. 1. Zabrania się:
1) kierowania pojazdem w stanie nietrzeźwości;
2) wjeżdżania na przejazd, gdy:
a) zapory są opuszczone,
b) sygnał świetlny nakazuje stać.
2. Kierowca jest obowiązany zatrzymać się w odległości 1. metra.
Art. 100a. Krótki artykuł po uchylonym rozdziale.
Załączniki do ustawy
Załącznik nr 1
Art. 200. Tego nie powinno być.
"""

ZSD_TEXT = """Rozdział 2
Znaki zakazu
§ 23. 1. Znak B-25 „zakaz wyprzedzania” zabrania wyprzedzania.
2. Umieszczona pod znakiem B-25 tabliczka:
1) T-23a - motocykl,
2) T-23f- autobus,
"""


def test_text_parser_builds_ids_and_skips_repealed_units() -> None:
    ids = [unit.source_id for unit in parse_act_text(PRD_TEXT, "prd", "Prawo o ruchu drogowym")]

    assert ids == [
        "prd#art33.ust1",
        "prd#art33.ust1a",
        "prd#art33.ust1b",
        "prd#art45.ust1",
        "prd#art45.ust1.pkt1",
        "prd#art45.ust1.pkt2",
        "prd#art45.ust1.pkt2.lita",
        "prd#art45.ust1.pkt2.litb",
        "prd#art45.ust2",
        "prd#art100a",
    ]


def test_wrapped_lines_and_split_words_are_joined() -> None:
    units = {unit.source_id: unit for unit in parse_act_text(PRD_TEXT, "prd", "Prawo o ruchu drogowym")}

    assert (
        units["prd#art33.ust1"].text == "Art. 33. 1. Kierujący rowerem jest obowiązany korzystać z drogi dla rowerów."
    )
    assert "kasku ochronnego." in units["prd#art33.ust1b"].text
    assert units["prd#art45.ust2"].text.endswith("w odległości 1. metra.")


def test_chapter_titles_spanning_lines_go_to_the_path() -> None:
    units = {unit.source_id: unit for unit in parse_act_text(PRD_TEXT, "prd", "Prawo o ruchu drogowym")}

    assert units["prd#art33.ust1b"].legal_path == (
        "Prawo o ruchu drogowym > Dział II Ruch drogowy > Rozdział 3 Ruch pojazdów > "
        "Oddział 11 Przepisy dodatkowe o ruchu rowerów, hulajnóg elektrycznych, urządzeń transportu osobistego"
        " > Art. 33 ust. 1b"
    )


def test_points_and_letters_belong_to_paragraph_block() -> None:
    units = {unit.source_id: unit for unit in parse_act_text(PRD_TEXT, "prd", "Prawo o ruchu drogowym")}

    assert units["prd#art45.ust1.pkt2.lita"].block_id == "prd#art45.ust1"
    assert units["prd#art45.ust1.pkt2.lita"].unit_type is UnitType.LETTER
    assert units["prd#art100a"].block_id == "prd#art100a"


def test_text_after_attachments_marker_is_ignored() -> None:
    texts = " ".join(unit.text for unit in parse_act_text(PRD_TEXT, "prd", "Prawo o ruchu drogowym"))

    assert "Tego nie powinno być" not in texts


def test_sections_and_signs_in_regulation_text() -> None:
    units = parse_act_text(ZSD_TEXT, "zsd", "Znaki", with_signs=True, top_kind=UnitType.SECTION)

    assert [(unit.source_id, unit.sign_ids) for unit in units] == [
        ("zsd#par23.ust1", ("zsd#B-25",)),
        ("zsd#par23.ust2", ()),
        ("zsd#par23.ust2.pkt1", ("zsd#T-23a",)),
        ("zsd#par23.ust2.pkt2", ("zsd#T-23f",)),
    ]
    assert units[0].text.startswith("§ 23. 1. Znak B-25")


def test_text_units_work_with_structural_chunking() -> None:
    chunks = structural_chunks(parse_act_text(PRD_TEXT, "prd", "Prawo o ruchu drogowym"))

    assert chunks[3].source_ids == (
        "prd#art45.ust1",
        "prd#art45.ust1.pkt1",
        "prd#art45.ust1.pkt2",
        "prd#art45.ust1.pkt2.lita",
        "prd#art45.ust1.pkt2.litb",
    )


EWID_TEXT = """Na podstawie art. 17 ust. 7 ustawy zarządza się, co następuje:
§ 3. 1. Liczba punktów jest określona w załączniku nr 1 do rozporządzenia.
Dziennik Ustaw \u2013 2 \u2013  Poz. 724
2. Jeżeli kierujący dopuścił się jednym czynem dwóch naruszeń, wpisuje się wszystkie.
§ 12. Rozporządzenie wchodzi w życie z dniem 3 czerwca 2026 r.Minister Spraw Wewnętrznych i Administracji: wz. C. Mroczek
Dziennik Ustaw \u2013 7 \u2013  Poz. 724
LICZBA PUNKTÓW ODPOWIADAJĄCYCH NARUSZENIU
1) tego nie powinno być
"""


def test_page_headers_and_text_after_signature_are_dropped() -> None:
    units = parse_act_text(EWID_TEXT, "ewid", "Ewidencja", top_kind=UnitType.SECTION)

    assert [unit.source_id for unit in units] == ["ewid#par3.ust1", "ewid#par3.ust2", "ewid#par12"]
    assert units[-1].text == "§ 12. Rozporządzenie wchodzi w życie z dniem 3 czerwca 2026 r."
    assert "Dziennik Ustaw" not in " ".join(unit.text for unit in units)
