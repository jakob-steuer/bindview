"""The three figures of a ligand in its pocket (:meth:`bindview.Diagram.book`, :meth:`~bindview.Diagram.pocket`,
:meth:`~bindview.Diagram.sticks`).

What a page needs of them is what it needs of the open book of an interface (``test_openbook.py``): no ``id`` and no
script, ``data-residue-number`` on the residues, the theme of the page, small pictures. The drawing of each figure of
imatinib in c-Kit, with every picture named by its size, is stored in ``tests/golden/openbook`` and compared byte for
byte where the stored figures were made; elsewhere, what it holds is compared. To store them again, after looking:

    pytest tests/test_ligandbook.py --update-golden
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace

import pytest

import conftest
from conftest import GOLDEN, on_golden_platform
from test_openbook import PICTURE, drawing

from bindview import BindviewError, Diagram
from bindview.theme import DARK, LIGHT

FIGURES = ("book", "pocket", "sticks")


@pytest.fixture(scope="module")
def kit():
    """Imatinib in c-Kit (1T46): hydrogen bonds, a salt bridge, ring stacking, a ring over a charged group, two
    water bridges; the protein is cut along the ligand."""
    return conftest.fresh_diagram("kit_imatinib")


def held(svg: str) -> dict:
    """What a figure holds that does not depend on the last digits of a coordinate."""
    return {"residues": Counter(re.findall(r'data-residue-number="([^"]+)"', svg)),
            "links": svg.count('class="link"'), "pictures": len(PICTURE.findall(svg))}


@pytest.mark.parametrize("what", FIGURES)
def test_the_drawing_is_the_stored_one(kit, what, request):
    stored = GOLDEN / "openbook" / f"kit_imatinib.{what}.light.svg"
    svg = drawing(getattr(kit, what)(surfaces="png").svg)
    if request.config.getoption("--update-golden"):
        stored.parent.mkdir(exist_ok=True)
        stored.write_text(svg, encoding="utf-8")
        return
    expected = stored.read_text(encoding="utf-8")
    if on_golden_platform():
        assert svg == expected, f"the {what} of imatinib drifted from the stored one"
    else:
        assert held(svg) == held(expected)


@pytest.mark.parametrize("what", FIGURES)
def test_a_page_can_hold_many_of_them(kit, what):
    svg = getattr(kit, what)(theme="auto").svg
    assert " id=" not in svg and "<script" not in svg
    assert not re.search(r'="@[a-z_:]+@"', svg), "a colour was left as a token"
    assert 'data-residue-number="' in svg
    assert "prefers-color-scheme:dark" in svg and "[data-theme=dark]" in svg
    assert re.match(r'<svg class="book bindview[^"]*\b(lb|pk|i3)-[0-9a-f]{8}\b', svg), "the pointer's rules are scoped"
    assert not re.search(r"<[^>]*style=[^>]*style=", svg)


@pytest.mark.parametrize("what", ("pocket", "sticks"))
def test_the_diagram_inside_follows_the_page_s_data_theme(kit, what):
    """The diagram over the panels is a figure of its own, whose rules look at its own root: where a page sets
    ``data-theme`` on the outer figure, the outer figure tells the inner one."""
    svg = getattr(kit, what)(theme="auto").svg
    for name, palette in (("light", LIGHT), ("dark", DARK)):
        rule = re.search(rf"svg\.bindview\[data-theme={name}\] svg\.bindview\{{([^}}]*)\}}", svg)
        assert rule and f"--lf-background:{palette.background}" in rule.group(1)


def test_webp_by_default(kit):
    webp, png = kit.book(), kit.book(surfaces="png")
    assert {kind for kind, _ in PICTURE.findall(webp.svg)} == {"webp"}
    assert len(webp.svg) < 0.7 * len(png.svg)
    assert "<image" not in kit.sticks().svg


@pytest.mark.parametrize("what", FIGURES)
def test_the_page_follows_the_theme_and_the_pictures_do_not(kit, what):
    light, dark = getattr(kit, what)(), getattr(kit, what)(theme="dark")
    assert light.theme == "light" and dark.theme == "dark"
    assert f'fill="{DARK.text_muted}"' in dark.svg and f'fill="{DARK.text_muted}"' not in light.svg
    assert f'fill="{DARK.background}"' in dark.svg
    assert PICTURE.findall(light.svg) == PICTURE.findall(dark.svg)


@pytest.mark.parametrize("what", FIGURES)
def test_pictures_for_a_dark_page_only_when_asked(kit, what):
    """``pictures="dark"``: the pictures, the view of the sticks and what lies on them are drawn for a dark page; by
    default they stay light in every theme."""
    dark = getattr(kit, what)(theme="dark")
    assert getattr(kit, what)(theme="dark", pictures="light").svg == dark.svg
    darker = getattr(kit, what)(theme="dark", pictures="dark")
    assert held(darker.svg) == held(dark.svg)
    assert 'stroke="#ffffff"' in dark.svg and 'stroke="#ffffff"' not in darker.svg
    if what == "sticks":                                       # no picture: the view itself is on the page's dark
        assert f'fill="{DARK.background}"' in darker.svg and darker.svg.count('fill="#ffffff"') < dark.svg.count('fill="#ffffff"')
    else:
        assert PICTURE.findall(darker.svg) != PICTURE.findall(dark.svg)
    with pytest.raises(BindviewError, match="auto"):
        getattr(kit, what)(theme="auto", pictures="dark")


def test_a_palette_of_your_own_colours_the_contacts(kit):
    mine = replace(LIGHT, name="mine", hbond="#123456")
    for what in FIGURES:
        r = getattr(kit, what)(theme=mine)
        assert r.theme == "mine" and 'stroke="#123456"' in r.svg, what


@pytest.mark.parametrize("what", FIGURES)
def test_without_the_pointer(kit, what):
    with_, without = getattr(kit, what)(), getattr(kit, what)(interactive=False)
    assert "data-active" in with_.svg and "data-active" not in without.svg
    assert len(without.svg) < len(with_.svg)


def test_what_they_say_of_themselves(kit):
    book, pocket, sticks = kit.book(), kit.pocket(), kit.sticks()
    assert book.data["book"]["cut"] is True and book.data["book"]["kinds"]["hbond"] >= 4
    assert pocket.data["pocket"]["seen_cut"] > pocket.data["pocket"]["seen_across"]
    assert set(sticks.data["sticks"]["camera"]) == {"across", "up", "towards_the_reader", "centre"}
    assert {c["kind"] for c in sticks.data["sticks"]["contacts"]} >= {"hbond", "saltbridge", "pi_stacking"}
    assert book.figure == "book" and pocket.style == "pocket" and sticks.status == "ok"


def test_a_model_s_own_confidence():
    """On the model with a made-up pLDDT: the book draws the piece of the model that holds the ligand, and the
    residues can be coloured by their pLDDT; the sticks show it in AlphaFold's colours."""
    model = conftest.predicted_diagram("kit_imatinib")
    book = model.book("plddt")
    assert book.status == "ok" and book.data["book"]["drawn"] <= book.data["book"]["of"]
    assert model.sticks(plddt_colors=True).data["sticks"]["plddt"] is True


def test_what_another_protein_lacks_is_marked_in_d_and_counted(kit):
    """``absent=`` as for ``render()``: the boxes in d of the residues another protein lacks carry the marker pen, or
    are set back, and the key counts them; nothing else changes."""
    plain = kit.book()
    marked = kit.book(absent=[603, 623, 640], absent_label="isoform 2")
    told = marked.data["book"]["absent"]
    assert told["absent"] == ["A:VAL603", "A:LYS623", "A:GLU640"]
    assert told["contact_residues"] == plain.data["book"]["named"] == 13
    assert told["said"] == ["3 of 13 contact residues are absent from isoform 2."]
    assert marked.svg.count('data-absent-from="isoform 2"') == 3 and "data-absent-from" not in plain.svg
    assert held(marked.svg) == held(plain.svg)
    faint = kit.book(absent=[603, 623, 640], absent_label="isoform 2", absent_style="faint")
    assert faint.svg.count('opacity="0.45" data-absent-from="isoform 2"') == 3
    with pytest.raises(BindviewError, match="absent_style"):
        kit.book(absent=[603], absent_style="loud")
    with pytest.raises(BindviewError, match="absent names residues"):
        kit.book(absent=[True])


def test_the_frame_in_b_says_what_you_ask_or_nothing(kit):
    """``frame_label=``: the words in the corner of the frame in b that marks what c and d show, ``"c, d"`` by default,
    words of your own, or none, the frame staying; nothing else in the figure changes."""
    said = re.compile(r'<text [^>]*>c, d</text>')
    plain = kit.book().svg
    assert len(said.findall(plain)) == 1
    bare, empty, own = (kit.book(frame_label=x).svg for x in (None, "", "G & H"))
    assert bare == empty == said.sub("", plain)
    assert own.count(">G &amp; H</text>") == 1 and said.sub("", own).replace(
        re.search(r'<text [^>]*>G &amp; H</text>', own).group(0), "") == bare
    with pytest.raises(BindviewError, match="frame_label"):
        kit.book(frame_label=3)


LETTER = re.compile(r'<tspan font-weight="700"[^>]*>([a-d])</tspan>')


def test_some_of_the_four_panels(kit):
    """``panels=``: some of the four, in their order, each with its letter (a panel alone without one), the frame in b
    only with c or d and naming those of the two that are drawn, and a key of what the panels hold."""
    full = kit.book()
    assert LETTER.findall(full.svg) == ["a", "b", "c", "d"] and "panels" not in full.data["book"]
    cd, bd, d, b = (kit.book(panels=p) for p in ("dc", "bd", "d", "b"))
    assert LETTER.findall(cd.svg) == ["c", "d"] and cd.data["book"]["panels"] == "cd"
    assert LETTER.findall(bd.svg) == ["b", "d"] and 'paint-order="stroke">d</text>' in bd.svg
    assert LETTER.findall(d.svg) == [] == LETTER.findall(b.svg)
    assert 'paint-order="stroke">c, d</text>' not in b.svg and "hydrogen bond" in d.svg and "hydrogen bond" not in b.svg
    assert len(PICTURE.findall(d.svg)) < len(PICTURE.findall(cd.svg)) < len(PICTURE.findall(full.svg))
    assert held(cd.svg)["residues"] == held(full.svg)["residues"]
    for bad in ("", "e", "cc", 3):
        with pytest.raises(BindviewError, match="panels"):
            kit.book(panels=bad)


def test_a_heading_too_long_for_its_panel_says_less():
    """The heading of b names the ligand twice: for dexamethasone in the glucocorticoid receptor it would run past the
    edge of the panels a and b, which clips it, so it leaves out what fits no longer. (Imatinib's, which fits, is as it
    was: the stored figure.)"""
    from bindview.textmetrics import text_width

    svg = conftest.fresh_diagram("gr_dexamethasone").book().svg
    m = re.search(r'<text x="([0-9.]+)" y="14.0" font-size="11.5"[^>]*><tspan[^>]*>b</tspan><tspan dx="7">([^<]*)<', svg)
    x, words = float(m.group(1)), m.group(2)
    assert words == "cut along the plane of dexamethasone and opened, dexamethasone taken out"
    assert x + text_width("b", 11.5, bold=True) + 7 + text_width(words, 11.5) <= 774


def test_what_is_refused(kit):
    bare = Diagram(kit.ligand, kit.interactions, name=kit.name)
    for what in FIGURES:
        with pytest.raises(BindviewError, match="structure"):
            getattr(bare, what)()
    with pytest.raises(BindviewError, match="colour"):
        kit.book("shiny")
    with pytest.raises(BindviewError, match="style"):
        kit.pocket("sketchy")
    with pytest.raises(BindviewError, match="surfaces"):
        kit.pocket(surfaces="gif")
    with pytest.raises(BindviewError, match="surfaces"):
        kit.book(surfaces=False)
    with pytest.raises(BindviewError, match="kinds"):
        kit.sticks(kinds="hbond")
    with pytest.raises(BindviewError, match="pictures"):
        kit.sticks(pictures="grey")


def test_a_finer_resolution_sharpens_the_protein_behind_the_sticks(kit):
    """``resolution=2`` on the view of the sticks: the protein behind them has twice the pixels each way (it is shown
    at a size of its own, so to a pixel), and the rest of the figure is unchanged. (The pictures of the books, which
    are laid out on their pixels, are looked at in ``test_openbook``.)"""
    from test_openbook import pictures

    plain, fine = kit.sticks(backdrop=True).svg, kit.sticks(backdrop=True, resolution=2).svg
    ((a,), (b,)) = pictures(plain), pictures(fine)
    assert abs(b.size[0] / a.size[0] - 2) < 0.01 and abs(b.size[1] / a.size[1] - 2) < 0.01
    assert PICTURE.sub("", fine) == PICTURE.sub("", plain)
    with pytest.raises(BindviewError, match="resolution"):
        kit.book(resolution=5)
