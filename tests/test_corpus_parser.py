"""Tests for the act parser and both chunkings, on small HTML samples."""

from traffic_law_assistant.corpus.chunking import recursive_chunks, structural_chunks
from traffic_law_assistant.corpus.parser import defined_signs, parse_act_html
from traffic_law_assistant.corpus.units import UnitType


def unit(css: str, data_id: str, header: str, text: str = "", children: str = "", tail: str = "") -> str:
    """Return HTML of one unit in the shape used by the ELI API."""
    own = f'<div data-template="xText" CLASS="pro-text">{text}</div>' if text else ""
    after = f'<div data-template="xText" CLASS="pro-text">{tail}</div>' if tail else ""
    return (
        f'<div class="unit {css} pro-text false" data-id="{data_id}"><h3>{header}</h3>'
        f'<div class="unit-inner">{own}{children}{after}</div></div>'
    )


def act(body: str) -> str:
    """Wrap units in the sections of an act page; only part_2 is the act itself."""
    notice = unit("unit_pass", "pass_1", "1.", "Obwieszczenie, nie przepis.")
    return f'<html><body><section id="part_1">{notice}</section><section id="part_2">{body}</section></body></html>'


PRD = act(
    unit(
        "unit_chpt with-title",
        "chpt_3",
        "Rozdział 3 Ruch pojazdów",
        children=unit(
            "unit_arti",
            "arti_45",
            "Art. 45.",
            children=unit("unit_pass", "pass_1", "1.", "Zabrania się jazdy po pijanemu.")
            + unit(
                "unit_pass",
                "pass_2",
                "2.",
                "Kierującemu pojazdem zabrania się:",
                children=unit("unit_pint", "pint_1", "1)", "wjeżdżania na przejazd kolejowy,")
                + unit("unit_pint", "pint_2", "2)", 'zawracania<span class="xHidden">(Dz. U. 1)</span>,'),
            )
            + unit("unit_pass", "pass_3", "3.", "(uchylony)"),
        )
        + unit("unit_arti", "arti_45a", "Art. 45a.", "Krótki artykuł bez ustępów."),
    )
)

ZSD = act(
    unit(
        "unit_para",
        "para_23",
        "§ 23.",
        children=unit("unit_pass", "pass_1", "1.", "Znak B-25 „zakaz wyprzedzania” zabrania wyprzedzania.")
        + unit(
            "unit_pass",
            "pass_2",
            "2.",
            "Umieszczona pod znakiem B-25 tabliczka:",
            children=unit("unit_pint", "pint_1", "1)", "T-23a - motocykl,")
            + unit("unit_pint", "pint_2", "2)", "T-23f- autobus,"),
            tail="wskazuje, że zakaz dotyczy tego pojazdu.",
        ),
    )
)


def test_parser_builds_source_ids_from_structure() -> None:
    ids = [item.source_id for item in parse_act_html(PRD, "prd", "Prawo o ruchu drogowym")]

    assert ids == ["prd#art45.ust1", "prd#art45.ust2", "prd#art45.ust2.pkt1", "prd#art45.ust2.pkt2", "prd#art45a"]


def test_parser_skips_notice_hidden_text_and_repealed_units() -> None:
    units = parse_act_html(PRD, "prd", "Prawo o ruchu drogowym")
    text = " ".join(item.text for item in units)

    assert "Obwieszczenie" not in text
    assert "Dz. U." not in text
    assert "uchylony" not in text


def test_first_unit_of_article_carries_article_header() -> None:
    units = parse_act_html(PRD, "prd", "Prawo o ruchu drogowym")

    assert units[0].text == "Art. 45. 1. Zabrania się jazdy po pijanemu."
    assert units[1].text == "2. Kierującemu pojazdem zabrania się:"


def test_points_belong_to_their_paragraph_block() -> None:
    units = {item.source_id: item for item in parse_act_html(PRD, "prd", "Prawo o ruchu drogowym")}

    assert units["prd#art45.ust2.pkt1"].block_id == "prd#art45.ust2"
    assert units["prd#art45a"].block_id == "prd#art45a"
    assert (
        units["prd#art45.ust2.pkt1"].legal_path == "Prawo o ruchu drogowym > Rozdział 3 Ruch pojazdów > Art. 45 ust. 2"
    )
    assert units["prd#art45.ust2.pkt1"].unit_type is UnitType.POINT


def test_signs_are_attached_to_the_unit_that_defines_them() -> None:
    units = parse_act_html(ZSD, "zsd", "Znaki", with_signs=True)
    by_id = {item.source_id: item.sign_ids for item in units}

    assert by_id["zsd#par23.ust1"] == ("zsd#B-25",)
    assert by_id["zsd#par23.ust2"] == ()
    assert by_id["zsd#par23.ust2.pkt1"] == ("zsd#T-23a",)
    assert by_id["zsd#par23.ust2.pkt2"] == ("zsd#T-23f",)


def test_text_after_points_is_kept_after_them() -> None:
    units = parse_act_html(ZSD, "zsd", "Znaki", with_signs=True)

    assert units[-1].source_id == "zsd#par23.ust2"
    assert units[-1].text == "wskazuje, że zakaz dotyczy tego pojazdu."


def test_defined_signs_ignores_plain_mentions() -> None:
    assert defined_signs("Znaki B-35, B-36 lub B-38 wraz z tabliczką T-26 oznaczają") == ["B-35", "B-36", "B-38"]
    assert defined_signs("Umieszczona pod znakiem B-33 tabliczka wskazuje") == []


def test_structural_chunk_is_one_paragraph_with_its_points() -> None:
    chunks = structural_chunks(parse_act_html(PRD, "prd", "Prawo o ruchu drogowym"))

    assert [chunk.source_ids for chunk in chunks] == [
        ("prd#art45.ust1",),
        ("prd#art45.ust2", "prd#art45.ust2.pkt1", "prd#art45.ust2.pkt2"),
        ("prd#art45a",),
    ]
    assert chunks[1].embedding_text.startswith("Prawo o ruchu drogowym > Rozdział 3 Ruch pojazdów > Art. 45 ust. 2\n")


def test_long_block_is_split_without_losing_ids() -> None:
    units = parse_act_html(ZSD, "zsd", "Znaki", with_signs=True)

    chunks = structural_chunks(units, max_size=60, overlap=10)

    assert all(len(chunk.text) <= 60 for chunk in chunks)
    assert {source_id for chunk in chunks for source_id in chunk.source_ids} == {
        source_id for item in units for source_id in item.source_ids
    }


def test_recursive_chunks_respect_size_and_keep_all_text() -> None:
    units = parse_act_html(PRD, "prd", "Prawo o ruchu drogowym")

    chunks = recursive_chunks(units, size=50, overlap=10)

    assert all(len(chunk.text) <= 50 for chunk in chunks)
    assert all(chunk.source_ids for chunk in chunks)
    words = {word for item in units for word in item.text.split()}
    assert words <= {word for chunk in chunks for word in chunk.text.split()}


def test_defined_signs_read_the_letter_l_as_the_digit_one() -> None:
    assert defined_signs("Znak D-l „droga z pierwszeństwem” oznacza początek drogi.") == ["D-1"]
    assert defined_signs("Znaki B-l, D-l2 lub T-lb oznaczają") == ["B-1", "D-12", "T-1b"]
