"""Parse act HTML from the Sejm ELI API into legal units with source ids."""

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from traffic_law_assistant.corpus.units import LegalUnit, UnitType, fix_misread_one, sign_source_id, unit_source_id

ACT_SECTION = "part_2"
VOID_TAGS = frozenset({"br", "img", "hr", "meta", "link", "input", "wbr"})
UNIT_KINDS: dict[str, UnitType | None] = {
    "unit_arti": UnitType.ARTICLE,
    "unit_para": UnitType.SECTION,
    "unit_pass": UnitType.PARAGRAPH,
    "unit_pint": UnitType.POINT,
    "unit_lett": UnitType.LETTER,
    "unit_bran": None,
    "unit_chpt": None,
    "unit_schp": None,
}
LEAF_KINDS = (UnitType.POINT, UnitType.LETTER)
REPEALED = ("(uchylony)", "(uchylona)", "(uchylone)", "(pominięty)", "(pominięta)", "(pominięte)")
SIGN_CODE = r"[A-Z]{1,2}-[\dl]+[a-z]?(?![a-ząćęłńóśźż])"
SIGN_LIST = rf"{SIGN_CODE}(?:(?:,\s*|\s+(?:lub|i|oraz)\s+){SIGN_CODE})*"
SIGN_AT_START = re.compile(rf"^(?:Znaki?|Tabliczki?)\s+({SIGN_LIST})")
SIGN_NAMED = re.compile(rf"Znak\s+({SIGN_CODE})\s+„")
SIGN_LIST_ITEM = re.compile(rf"^({SIGN_CODE})\s*[-\u2013]\s")
CODE = re.compile(SIGN_CODE)


@dataclass
class Node:
    """A unit element found in the HTML, before it becomes a LegalUnit."""

    css_kind: str
    data_id: str
    parent: Node | None
    header: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    tail: list[str] = field(default_factory=list)
    children: list[Node] = field(default_factory=list)

    @property
    def kind(self) -> UnitType | None:
        """Return the legal kind, or None for chapters and other groupings."""
        return UNIT_KINDS.get(self.css_kind)

    @property
    def number(self) -> str:
        """Return the unit number from `data-id`, e.g. `27a` from `arti_27a`."""
        return self.data_id.partition("_")[2]


def clean(parts: list[str]) -> str:
    """Join text fragments and collapse whitespace."""
    return re.sub(r"\s+", " ", "".join(parts)).strip()


class ActHTMLParser(HTMLParser):
    """Build a tree of unit nodes from the main act section of the HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("root", "", None)
        self.stack: list[tuple[str, str, Node | None]] = []
        self.in_act = False

    def current_node(self) -> Node:
        """Return the innermost open unit node."""
        for _, _, node in reversed(self.stack):
            if node is not None:
                return node
        return self.root

    def roles(self) -> set[str]:
        """Return the roles of all open elements."""
        return {role for _, role, _ in self.stack}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        if tag == "section":
            self.in_act = values.get("id") == ACT_SECTION
        if tag in VOID_TAGS or not self.in_act:
            return
        classes = values.get("class", "").split()
        css_kind = next((name for name in classes if name in UNIT_KINDS), None)
        if "skip" in self.roles() or (tag == "div" and css_kind is not None and "pro-cite-text" in classes):
            self.stack.append((tag, "skip", None))
        elif tag == "div" and css_kind is not None:
            parent = self.current_node()
            node = Node(css_kind, values.get("data-id", ""), parent)
            parent.children.append(node)
            self.stack.append((tag, "unit", node))
        elif "xHidden" in classes or "gloss-link" in classes or tag == "sup":
            self.stack.append((tag, "skip", None))
        elif tag == "div" and values.get("data-template") == "xText":
            node = self.current_node()
            role = "tail" if node.children else "text"
            getattr(node, role).append(" ")
            self.stack.append((tag, role, None))
        elif tag == "h3":
            self.stack.append((tag, "header", None))
        else:
            self.stack.append((tag, "other", None))

    def handle_endtag(self, tag: str) -> None:
        if tag == "section":
            self.in_act = False
            self.stack.clear()
            return
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                return

    def handle_data(self, data: str) -> None:
        roles = self.roles()
        if not self.in_act or "skip" in roles:
            return
        if "tail" in roles:
            self.current_node().tail.append(data)
        elif "text" in roles:
            self.current_node().text.append(data)
        elif "header" in roles:
            self.current_node().header.append(data)


def defined_signs(text: str) -> list[str]:
    """Return codes of signs that the text defines, not just mentions.

    The published text sometimes has the letter l instead of the digit 1 (`D-l2`); such codes come back as `D-12`.
    """
    codes: list[str] = []
    for pattern in (SIGN_AT_START, SIGN_LIST_ITEM):
        match = pattern.match(text)
        if match:
            codes.extend(CODE.findall(match.group(1)))
    codes.extend(SIGN_NAMED.findall(text))
    return list(dict.fromkeys(fix_misread_one(code) for code in codes))


def is_block_root(node: Node) -> bool:
    """Tell whether a node starts a structural block: a paragraph, or an article/section without paragraphs."""
    if node.kind is UnitType.PARAGRAPH:
        return True
    if node.kind in (UnitType.ARTICLE, UnitType.SECTION):
        return not any(child.kind is UnitType.PARAGRAPH for child in node.children)
    return False


def place_label(path: list[tuple[UnitType, str]]) -> str:
    """Return a readable place such as `Art. 27 ust. 1a` for a block path."""
    labels = {
        UnitType.ARTICLE: "Art.",
        UnitType.SECTION: "§",
        UnitType.PARAGRAPH: "ust.",
        UnitType.POINT: "pkt",
        UnitType.LETTER: "lit.",
    }
    return " ".join(f"{labels[kind]} {number}" for kind, number in path)


@dataclass
class Walk:
    """State carried while turning the node tree into units."""

    act_id: str
    act_title: str
    with_signs: bool
    units: list[LegalUnit] = field(default_factory=list)
    pending_headers: list[str] = field(default_factory=list)


def walk(
    node: Node,
    state: Walk,
    path: list[tuple[UnitType, str]],
    groups: list[str],
    block: tuple[str, str] | None,
) -> None:
    """Visit nodes in document order and emit one unit per non-empty element."""
    kind = node.kind
    header = clean(node.header)
    if kind is None and node.css_kind != "root":
        groups = [*groups, header]
    if kind is not None:
        path = [*path, (kind, node.number)]
        source_id = unit_source_id(state.act_id, path)
        if block is None and is_block_root(node):
            block = (source_id, " > ".join([state.act_title, *groups, place_label(path)]))
        if kind in (UnitType.ARTICLE, UnitType.SECTION) and header:
            state.pending_headers.append(header)
        text = clean(node.text)
        if text and text not in REPEALED and block is not None:
            prefix = " ".join([
                *state.pending_headers,
                header if kind not in (UnitType.ARTICLE, UnitType.SECTION) else "",
            ])
            state.pending_headers.clear()
            signs = (
                tuple(sign_source_id(state.act_id, code) for code in defined_signs(text)) if state.with_signs else ()
            )
            state.units.append(
                LegalUnit(
                    act_id=state.act_id,
                    source_id=source_id,
                    unit_type=kind,
                    text=f"{prefix.strip()} {text}".strip(),
                    block_id=block[0],
                    legal_path=block[1],
                    sign_ids=signs,
                )
            )
    for child in node.children:
        walk(child, state, path, groups, block)
    tail = clean(node.tail)
    if kind is not None and tail and block is not None:
        state.units.append(
            LegalUnit(
                act_id=state.act_id,
                source_id=unit_source_id(state.act_id, path),
                unit_type=kind,
                text=tail,
                block_id=block[0],
                legal_path=block[1],
            )
        )
    if kind in (UnitType.ARTICLE, UnitType.SECTION):
        state.pending_headers.clear()


def parse_act_html(html: str, act_id: str, act_title: str, with_signs: bool = False) -> list[LegalUnit]:
    """Turn act HTML into legal units in document order."""
    parser = ActHTMLParser()
    parser.feed(html)
    parser.close()
    state = Walk(act_id=act_id, act_title=act_title, with_signs=with_signs)
    walk(parser.root, state, [], [], None)
    return state.units
