"""The open book of an interface (:meth:`bindview.Interface.book`): four panels, three of them pictures of surfaces.

What a page needs of the figure: no ``id`` and no script, ``data-residue-number`` on the residues of the first
participant, the theme of the page, and pictures that are small. The drawing of one figure, with each picture named
by its size, is stored in ``tests/golden/openbook`` and compared byte for byte where the stored figures were made;
elsewhere, what it holds is compared: its residues and its lines by kind. To store it again, after looking at it:

    pytest tests/test_openbook.py --update-golden
"""

from __future__ import annotations

import base64
import html
import io
import re
from collections import Counter

import numpy as np
import pytest

import conftest
from conftest import GOLDEN, on_golden_platform

from bindview import BindviewError, InterfaceContact
from bindview.distance_table import interface_contacts
from bindview.interface import Interface
from bindview.openbook.figure import KIND
from bindview.theme import DARK, LIGHT

STORED = GOLDEN / "openbook" / "fab_lysozyme.light.svg"
PICTURE = re.compile(r'href="data:image/(png|webp);base64,([^"]+)"')


@pytest.fixture(scope="module")
def fab():
    """The antibody on lysozyme, with the contacts of the plain distance table: one object for the module, so that
    its book is made once."""
    return conftest.chains_interface("fab_lysozyme", ["H", "L"], "C")


def pictures(svg: str) -> list:
    from PIL import Image

    return [Image.open(io.BytesIO(base64.b64decode(data))).convert("RGBA") for _, data in PICTURE.findall(svg)]


def drawing(svg: str) -> str:
    """The figure with every picture named by its kind and size in place of its bytes."""
    from PIL import Image

    def one(m: "re.Match[str]") -> str:
        im = Image.open(io.BytesIO(base64.b64decode(m.group(2))))
        return f'href="{m.group(1)} {im.width}x{im.height}"'

    return PICTURE.sub(one, svg)


def held(svg: str) -> dict:
    """What a figure holds that does not depend on the last digits of a coordinate."""
    lines = Counter(kind for title in re.findall(r"<title>[^<]*: ([^,<]+), [\d.]+ Å</title>", svg)
                    for kind in [title] if kind in KIND.values())
    return {"residues": Counter(re.findall(r'data-residue-number="([^"]+)"', svg)), "lines": lines,
            "pictures": len(PICTURE.findall(svg))}


def test_the_drawing_is_the_stored_one(fab, request):
    svg = drawing(fab.book(surfaces="png").svg)
    if request.config.getoption("--update-golden"):
        STORED.parent.mkdir(exist_ok=True)
        STORED.write_text(svg, encoding="utf-8")
        return
    expected = STORED.read_text(encoding="utf-8")
    if on_golden_platform():
        assert svg == expected, "the open book drifted from the stored one"
    else:
        assert held(svg) == held(expected)


def test_webp_is_a_quarter_of_the_size_and_reads_as_the_png(fab):
    png, webp = fab.book(surfaces="png"), fab.book()
    assert webp.data["book"]["surfaces"] == "webp"
    assert len(webp.svg) < len(png.svg) / 3
    a, b = pictures(png.svg), pictures(webp.svg)
    assert [im.size for im in a] == [im.size for im in b]
    for x, y in zip(a, b):
        # Of 255, on white. Measured on this figure: a mean of 0.8 to 2.6 and a 95th percentile of 3 to 9 per picture,
        # where the eye sees no difference (a sheet of crops at twice the size, 2026-11-28).
        off = np.abs(seen(x) - seen(y))
        assert off.mean() < 4.0 and np.percentile(off, 95) < 16.0
        assert np.abs(np.asarray(x, float) - np.asarray(y, float))[..., 3].max() <= 1.0   # what is surface: the same


def seen(im) -> np.ndarray:
    """A picture as it is seen on white (the colour of a pixel that is not there is no colour)."""
    rgba = np.asarray(im, dtype=float)
    alpha = rgba[..., 3:] / 255.0
    return rgba[..., :3] * alpha + 255.0 * (1.0 - alpha)


def test_a_page_can_hold_many_of_them(fab):
    svg = fab.book(theme="auto").svg
    assert " id=" not in svg and "<script" not in svg
    assert not re.search(r'="@[a-z_:]+@"', svg), "a colour was left as a token"
    assert 'data-residue-number="' in svg
    assert "prefers-color-scheme:dark" in svg and "[data-theme=dark]" in svg
    assert re.search(r'<svg class="book bk-[0-9a-f]{8} bindview"', svg), "the pointer's rules are of this figure only"
    assert not re.search(r"<[^>]*style=[^>]*style=", svg)


def test_the_page_follows_the_theme_and_the_pictures_do_not(fab):
    light, dark = fab.book(), fab.book(theme="dark")
    assert light.theme == "light" and dark.theme == "dark"
    assert f'fill="{DARK.text_muted}"' in dark.svg and f'fill="{DARK.text_muted}"' not in light.svg
    assert f'fill="{DARK.background}"' in dark.svg and f'fill="{LIGHT.background}"' in light.svg
    assert PICTURE.findall(light.svg) == PICTURE.findall(dark.svg)


def mean_of_pictures(svg: str) -> float:
    """How light the pictures of a figure are, 0 to 1: the mean of all their pixels, each weighted by how opaque."""
    total = weight = 0.0
    for im in pictures(svg):
        a = np.asarray(im, dtype=float) / 255.0
        total += float((a[..., :3].mean(axis=2) * a[..., 3]).sum())
        weight += float(a[..., 3].sum())
    return total / weight


def test_pictures_for_a_dark_page_only_when_asked(fab):
    """``pictures="dark"`` draws the pictures, and what lies on them, for a dark page: the light ones stay the
    default in every theme."""
    dark = fab.book(theme="dark")
    assert fab.book(theme="dark", pictures="light").svg == dark.svg
    darker = fab.book(theme="dark", pictures="dark")
    assert darker.theme == "dark" and held(darker.svg) == held(dark.svg)
    assert mean_of_pictures(darker.svg) < 0.75 * mean_of_pictures(dark.svg)      # (the residues keep their colours)
    assert 'stroke="#ffffff"' in dark.svg and 'stroke="#ffffff"' not in darker.svg       # the halos on the pictures
    assert f'stroke="{DARK.background}"' in darker.svg
    flat = fab.book(theme="dark", pictures="dark", surfaces=False)
    assert "<image" not in flat.svg and 'stroke="#ffffff"' not in flat.svg


def test_without_surfaces_the_flat_map_alone(fab):
    flat = fab.book(surfaces=False)
    assert "<image" not in flat.svg and 'class="link"' in flat.svg
    assert flat.data["book"]["surfaces"] is False
    assert len(flat.svg) < len(fab.book().svg) / 3


def test_the_contacts_are_the_interface_s_of_every_kind_and_length():
    """A table of PLIP's has kinds the distance table has not, and contacts longer than the 4.5 Å the book takes
    for the interface: both are drawn, and their residues have a place."""
    st = conftest.structure_of("fab_lysozyme")
    contacts = interface_contacts(st, ["H", "L"], ["C"])
    touched = {(c.chain_a, c.number_a) for c in contacts} | {(c.chain_b, c.number_b) for c in contacts}
    heavy = [(a, key) for chains in (["H", "L"], ["C"]) for chain in chains for key in st.polymer_residues(chain)
             for a in st.residue_atoms(key) if a.element.upper() != "H"]
    mine = [(a, k) for a, k in heavy if k.chain in ("H", "L") and (k.chain, k.number) not in touched]
    theirs = [(a, k) for a, k in heavy if k.chain == "C" and (k.chain, k.number) not in touched]
    xyz_a, xyz_b = np.array([a.xyz for a, _ in mine]), np.array([a.xyz for a, _ in theirs])
    gap = np.linalg.norm(xyz_a[:, None, :] - xyz_b[None, :, :], axis=2)
    i, j = np.argwhere((gap > 5.0) & (gap < 5.8))[0]
    (atom_a, key_a), (atom_b, key_b) = mine[i], theirs[j]
    far = InterfaceContact("saltbridge", key_a.chain, key_a.number, atom_a.resname, (atom_a.name,),
                           key_b.chain, key_b.number, atom_b.resname, (atom_b.name,), distance=float(gap[i, j]))
    first = next(c for c in contacts if c.type.value == "hbond")
    pi = InterfaceContact("pi_cation", first.chain_a, first.number_a, first.resname_a, first.atoms_a,
                          first.chain_b, first.number_b, first.resname_b, first.atoms_b, distance=first.distance)
    given = [c for c in contacts if c is not first] + [pi, far]
    book = Interface(st, ["H+L", "C"], given).book()
    assert f'data-residue-number="{key_a.number}"' in book.svg
    assert KIND["pi_cation"] in book.svg and KIND["saltbridge"] in book.svg
    assert book.data["book"]["kinds"]["pi_cation"] == 1


def test_a_model_s_own_confidence_colours_it():
    itf = conftest.pae_case("afdb_tectb", fresh=True)
    for colour in ("plddt", "pae"):
        assert itf.book(colour).status == "ok"


def test_a_book_names_no_colour_it_cannot_take():
    """A model with its PAE has every colour the book knows, and what it does not know is refused with the list."""
    from bindview.openbook.figure import COLOURS, MODEL_COLOURS

    itf = conftest.pae_case("afdb_tectb", fresh=True)
    assert itf.book().data["book"]["colours"] == [*COLOURS, *MODEL_COLOURS]
    with pytest.raises(BindviewError, match="colour='ensemble' is not one of 'area'"):
        itf.book("ensemble")


def names_under_the_pictures(svg: str) -> "tuple[float, list[tuple[float, str]]]":
    """The panels a and b of a book, which it holds as a figure of their own: their width, and the names under
    their pictures, each with its middle."""
    inner = re.search(r'<svg x="[^"]+" y="[^"]+" width="([\d.]+)"[^>]*>(.*?)</svg>', svg, re.S)
    assert inner
    names = re.findall(r'<text x="([-\d.]+)"[^>]*font-size="11"[^>]*text-anchor="middle" font-weight="600"[^>]*>'
                       r'([^<]+)</text>', inner.group(2))
    return float(inner.group(1)), [(float(x), html.unescape(n)) for x, n in names]


def test_the_names_under_the_pictures_stay_whole():
    """A long name under the pictures of a and b is moved in from the edge of the figure, which would cut it."""
    from bindview.openbook.figure import NAME_HALF

    itf = conftest.pae_case("afdb_fah", fresh=True)                # "the N-terminal domain", under the left edge
    width, names = names_under_the_pictures(itf.book().svg)
    assert sorted(n for _, n in names) == sorted(2 * [p.name for p in itf.participants])
    for x, name in names:
        assert NAME_HALF * len(name) <= x <= width - NAME_HALF * len(name), name


def test_show_chain_names_the_chain_of_a_lone_chain_on_request(fab):
    # The second partner is the single chain C: it is named only when asked.
    chain_c = re.compile(r'<tspan [^>]*dx="2">C</tspan>')
    default = fab.book(surfaces=False)
    auto = fab.book(surfaces=False, show_chain="auto")
    always = fab.book(surfaces=False, show_chain="always")
    assert auto.svg == default.svg
    assert not chain_c.search(default.svg)
    assert chain_c.search(always.svg)
    # It is a setting of the drawing and does not stay on the object.
    assert fab.book(surfaces=False).svg == default.svg


def test_show_chain_never_names_no_chain_and_other_words_are_refused(fab):
    """The three words of ``render()``: with ``"never"`` not even H and L, the two chains of the first partner,
    are told apart."""
    chain = re.compile(r'<tspan [^>]*dx="2">[HLC]</tspan>')
    assert chain.search(fab.book(surfaces=False).svg)
    assert not chain.search(fab.book(surfaces=False, show_chain="never").svg)
    with pytest.raises(BindviewError, match="show_chain"):
        fab.book(surfaces=False, show_chain="sometimes")


def test_what_is_refused():
    st = conftest.structure_of("fab_lysozyme")
    three = Interface(st, ["H", "L", "C"], interface_contacts(st, ["H"], ["L"]) + interface_contacts(st, ["L"], ["C"]))
    with pytest.raises(BindviewError, match="two participants"):
        three.book()
    two = conftest.chains_interface("fab_lysozyme", ["H", "L"], "C")
    with pytest.raises(BindviewError, match="surfaces"):
        two.book(surfaces="jpeg")
    with pytest.raises(BindviewError, match="lines"):
        two.book(lines="some")
    with pytest.raises(BindviewError, match="pictures"):
        two.book(pictures="grey")
    with pytest.raises(BindviewError, match="auto"):                 # a picture cannot follow the reader
        two.book(theme="auto", pictures="dark")


def test_kinds_of_one_s_own_colour_it_and_are_not_kept(fab):
    """A colouring residue by residue, such as the residues an isoform keeps and loses: each kind in its colour,
    named in the key and on the mark, and counted in the data. It is an argument of the one figure and is not kept,
    so that one Interface draws it for many isoforms, and the figures it draws otherwise stay what they were."""
    st = conftest.structure_of("fab_lysozyme")
    ours = sorted({(c.chain_a, c.number_a) for c in interface_contacts(st, ["H", "L"], ["C"])})
    one = {f"{chain}:{n}": ("lost" if k % 3 == 0 else "kept") for k, (chain, n) in enumerate(ours)}
    other = {f"{chain}:{n}": ("lost" if k % 2 == 0 else "kept") for k, (chain, n) in enumerate(ours)}
    colours = {"kept": "#8fb9d9", "lost": "#D44"}
    plain = fab.book(surfaces=False).svg
    first = fab.book(colour=one, categories=colours, colour_label="in isoform X", surfaces=False)
    second = fab.book(colour=other, categories=colours, surfaces=False)
    assert fab.book(colour=one, categories=colours, colour_label="in isoform X", surfaces=False).svg == first.svg
    assert second.svg != first.svg and fab.book(surfaces=False).svg == plain
    assert first.warnings == [] and "in isoform X" in first.svg and 'fill="#dd4444"' in first.svg
    assert re.search(r"<title>[A-Z][a-z]{2}\d+ \(chain [HL]\), lost: ", first.svg)
    counts = first.data["book"]["categories"]
    assert list(counts) == ["kept", "lost"] and counts["kept"][1] == counts["lost"][1] == 0
    assert counts["lost"][0] == sum(1 for kind in one.values() if kind == "lost")
    assert "categories" not in fab.book(surfaces=False).data["book"]


def test_what_another_protein_lacks_is_marked_in_d_and_counted_for_its_participant(fab):
    """``absent=`` as for ``render()``: the marks in d of the residues another protein lacks carry the marker pen, or
    are set back, and the key counts them for the participant they are of; nothing else changes."""
    lost = ["C:615", "C:621", "C:662", "C:663", "C:675"]
    plain = fab.book(surfaces=False)
    marked = fab.book(surfaces=False, absent=lost, absent_label="the variant")
    told = marked.data["book"]["absent"]
    assert told["said"] == [f"5 of {told['contact_residues']} contact residues of chain C are absent from the variant."]
    assert len(told["absent"]) == 5 and all(r.startswith("C:") for r in told["absent"] + told["present"])
    assert marked.svg.count('data-absent-from="the variant"') == 5 and "data-absent-from" not in plain.svg
    assert held(marked.svg) == held(plain.svg)
    faint = fab.book(surfaces=False, absent=lost, absent_label="the variant", absent_style="faint")
    assert faint.svg.count('opacity="0.45" data-absent-from="the variant"') == 5
    none = fab.book(surfaces=False, absent=[])
    assert none.data["book"]["absent"]["said"] == ["None of the 26 contact residues is absent from the other protein."]


def test_a_name_of_both_participants_is_refused_in_absent_too():
    pep = conftest.chains_interface("mhc_peptide", "A", "P")
    with pytest.raises(BindviewError, match="name the one that is meant with its chain, as 'A:3'"):
        pep.book(absent=[3], surfaces=False)
    assert pep.book(absent=["P:3"], surfaces=False).data["book"]["absent"]["absent"][0].startswith("P:")
    with pytest.raises(BindviewError, match="absent_style"):
        pep.book(absent=["P:3"], absent_style="loud", surfaces=False)


def test_kinds_name_residues_as_residues_does_and_a_guess_is_refused():
    """A name that is a residue of both participants is refused, a name of none is said, and a kind without its
    colour, a colour that is not one, or a kind that is not a name are refused."""
    pep = conftest.chains_interface("mhc_peptide", "A", "P")
    with pytest.raises(BindviewError, match="name the one that is meant with its chain, as 'A:3'"):
        pep.book(colour={3: "lost"}, surfaces=False)
    said = pep.book(colour={"P:3": "lost", "A:9999": "kept"}, surfaces=False)
    assert said.warnings == ["colour names A:9999, which neither participant has"]
    assert said.data["book"]["categories"] == {"lost": [0, 1]}         # a kind of no residue here has no colour
    with pytest.raises(BindviewError, match="no colour for 'kept'"):
        pep.book(colour={"P:3": "kept"}, categories={"lost": "#d64545"}, surfaces=False)
    with pytest.raises(BindviewError, match="'#rrggbb'"):
        pep.book(colour={"P:3": "lost"}, categories={"lost": "red"}, surfaces=False)
    with pytest.raises(BindviewError, match="a name, not 1"):
        pep.book(colour={"P:3": 1}, surfaces=False)
    with pytest.raises(BindviewError, match="residue by residue"):
        pep.book("area", categories={"lost": "#d64545"}, surfaces=False)
    with pytest.raises(BindviewError, match="give each kind its colour"):
        pep.book(colour={f"P:{n}": f"kind {n}" for n in range(1, 8)}, surfaces=False)


def sizes_shown(svg: str) -> list:
    """The width and height every picture is shown at, in units of the figure, in the order of the figure."""
    return [tuple(float(re.search(rf'\b{a}="([\d.]+)"', tag).group(1)) for a in ("width", "height"))
            for tag in re.findall(r"<image\b[^>]*>", svg)]


def test_a_finer_resolution_sharpens_the_pictures_and_moves_nothing():
    """``resolution=2``: every picture has two by two pixels where it had one, the borders of the regions on the
    flat map among them, and everything else in the figure is what it is at 1."""
    pep = conftest.chains_interface("mhc_peptide", "A", "P")
    plain, fine = pep.book().svg, pep.book(resolution=2).svg
    shown = sizes_shown(fine)
    assert len(shown) == len(pictures(fine)) == len(pictures(plain)) >= 4
    for (w, h), picture in zip(shown, pictures(fine)):
        assert picture.size == (round(2 * w), round(2 * h))
    assert PICTURE.sub("", fine) == PICTURE.sub("", plain)
    for wrong in (0, 4, 1.5, True, "2"):
        with pytest.raises(BindviewError, match="resolution"):
            pep.book(resolution=wrong, surfaces=False)


def test_some_of_the_four_panels_of_an_interface(fab):
    """``panels=`` on an interface's book: those panels with their letters (one alone without), a figure as wide as
    they and their key are, the key of the atoms of c only with c; without pictures, d alone."""
    letter = re.compile(r'<tspan font-weight="700"[^>]*>([a-d])</tspan>')
    full, cd, d = fab.book(), fab.book(panels="cd"), fab.book(panels="d")
    assert letter.findall(full.svg) == ["a", "b", "c", "d"] and letter.findall(cd.svg) == ["c", "d"]
    assert letter.findall(d.svg) == [] and d.data["book"]["panels"] == "d" and "panels" not in full.data["book"]
    width = re.compile(r'viewBox="0 0 ([0-9.]+) ')
    assert float(width.search(d.svg).group(1)) < float(width.search(full.svg).group(1))
    assert "next residue in the chain" in d.svg and "(carbon; nitrogen blue" in cd.svg
    assert "(carbon; nitrogen blue" not in d.svg
    assert fab.book(panels="d", surfaces=False).status == "ok"
    with pytest.raises(BindviewError, match="surfaces=False"):
        fab.book(panels="cd", surfaces=False)


def test_long_names_do_not_run_off_panel_c():
    """The heading of c names both participants: where long names would run past the panel, which clips it, it says
    less, the name of the first kept as long as it fits."""
    from bindview.textmetrics import text_width

    model = conftest.structure_of("fab_lysozyme")
    svg = Interface(model, ["antibody HyHEL-10 Fab fragment=H+L", "hen egg-white lysozyme=C"],
                    interface_contacts(model, ["H", "L"], ["C"])).book().svg
    width = float(re.findall(r'<svg x="[^"]+" y="[^"]+" width="([0-9.]+)"', svg)[1])
    words = re.search(r'<tspan[^>]*>c</tspan><tspan dx="7">([^<]*)<', svg).group(1)
    assert words == "the face of antibody HyHEL-10 Fab fragment, with its partner's atoms"
    assert text_width("c", 11.5, bold=True) + 7 + text_width(words, 11.5) <= width


def test_a_groove_as_thick_from_the_sides_as_from_below_opens_towards_its_peptide():
    """Across its long axis an interface is mostly thinnest from one partner to the other, and the book opens on the
    plane that leaves that direction out. The KRAS G12D peptide in the groove of HLA-A*11:01 (7OW6) is held about as
    far from both sides as from below (3.1 and 3.2 Å of spread), so the thinnest direction can as well run across
    the groove, and the reader would see the groove from the side, the peptide behind a helix. The plane faces the
    peptide instead: from where the book has the reader stand, most of what the peptide covers on the HLA is in
    sight, as in 3MRE, whose groove is clearly thinnest from below."""
    from bindview.openbook import model, sight

    for slug, peptide in (("mhc_kras_g12d", "C"), ("mhc_peptide", "P")):
        cx = model.load(conftest.structure_of(slug), ["A", "B"], [peptide], ("HLA", "peptide"))
        assert sight.page(cx, 0).seen > 0.35, slug
