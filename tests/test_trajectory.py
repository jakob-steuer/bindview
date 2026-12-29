"""Many frames of one complex: the tables of a trajectory, the states of its frames, and the figures drawn from them.

The frames are the twenty sampled conformations of adenylate kinase with AP5A that the ensemble is tested on
(``testdata/ensemble_bioemu2``, committed). They are samples and not a trajectory: what is tested on them is the
arithmetic, which is the same for both, and an order is made up where a figure needs one. Nothing is concluded from
them about the complex.

Three things are held:

- the tables are those of an :class:`~bindview.Ensemble` of the same models (one rule for what a contact is), and
  do not depend on how the frames are handed over or where the complex lies in space;
- states come from outside, by label or by file, and a frame that is given no state is in none;
- every figure is one SVG that is the same when drawn twice, takes its own options and refuses the others, and
  for print holds no style sheet.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache

import numpy as np
import pytest

from conftest import AP5A, BIOEMU, bioemu_samples
from bindview import Diagram, EnsembleError, States, Trajectory, TrajectoryContact, read_models
from bindview.scene import Group
from bindview.trajectory import SHOWN, VIEWS, lasting_changes
from bindview.trajectory_views import FAINT, OPTIONS, apart, strength

SVG = "{http://www.w3.org/2000/svg}"


@lru_cache(maxsize=None)
def models():
    return read_models(BIOEMU)


@lru_cache(maxsize=None)
def trajectory() -> Trajectory:
    """The samples as frames, 1 ns apart; built once: do not change it."""
    return Trajectory(models()[0], models(), "AP5", AP5A, step_ns=1.0, name="Adenylate kinase with AP5A")


@lru_cache(maxsize=None)
def coordinates() -> np.ndarray:
    return np.array([[(a.x, a.y, a.z) for a in m.atoms] for m in models()], dtype=np.float32)


def words(svg: str) -> list[str]:
    """What is written in a figure, its titles among it."""
    return ["".join(el.itertext()) for el in ET.fromstring(svg).iter() if el.tag.rsplit("}", 1)[-1] in ("text", "title", "desc")]


def two_states() -> States:
    return States.from_labels(["closed"] * 7 + ["open"] * 9 + [None] * 4)


def groups(scene, name: str) -> list[Group]:
    out: list[Group] = []

    def walk(items) -> None:
        for it in items:
            if isinstance(it, Group):
                if name in it.cls.split():
                    out.append(it)
                walk(it.items)

    walk(scene.items)
    return out


def style_of(svg: str) -> str:
    return "".join(s.text or "" for s in ET.fromstring(svg).iter(f"{SVG}style"))


# ---------------------------------------------------------------------------
# States: from outside
# ---------------------------------------------------------------------------

def test_states_are_a_label_for_every_frame():
    st = States.from_labels([2, 2, 0, 0, 5, -1, None, 5])
    assert st.names == ["state 0", "state 2", "state 5"] and st.of_frame.tolist() == [1, 1, 0, 0, 2, -1, -1, 2]
    assert st.n == 3 and st.share == [0.25, 0.25, 0.25] and st.unassigned == 0.25
    assert st.mask("state 2").tolist() == [True, True] + [False] * 6 and st.mask(2).sum() == 2
    named = States.from_labels(np.array([0, 1, 1]), names={0: "bound", 1: "free"})
    assert named.names == ["bound", "free"]


def test_words_are_the_names_and_a_frame_without_one_is_in_no_state():
    st = States.from_labels(["pose 10", "pose 2", "", "other", "pose 2", "-", float("nan")])
    assert st.names == ["pose 2", "pose 10"]                                     # 2 before 10
    assert st.of_frame.tolist() == [1, 0, -1, -1, 0, -1, -1]


def test_states_are_read_from_a_file_and_written_as_one(tmp_path):
    (tmp_path / "one.txt").write_text("# from a clustering\n1\n1\n0\n\n2\n", encoding="utf-8")
    assert States.read(tmp_path / "one.txt").of_frame.tolist() == [1, 1, 0, 2]
    (tmp_path / "two.csv").write_text("frame,state\n3,bound\n0,free\n1,free\n", encoding="utf-8")
    st = States.read(tmp_path / "two.csv", frames=5)
    assert st.names == ["bound", "free"] and st.of_frame.tolist() == [1, 1, -1, 0, -1]
    (tmp_path / "blanks.txt").write_text("0 a\n1 b\n", encoding="utf-8")
    assert States.read(tmp_path / "blanks.txt").names == ["a", "b"]
    np.save(tmp_path / "labels.npy", np.array([0, 0, 3, -1]))
    assert States.read(tmp_path / "labels.npy").of_frame.tolist() == [0, 0, 1, -1]
    back = States(np.array([0, -1, 1, 1]), ["pose 1", "pose 2"])
    back.write(tmp_path / "back.csv")
    again = States.read(tmp_path / "back.csv")
    assert again.names == back.names and again.of_frame.tolist() == back.of_frame.tolist()


def test_states_that_do_not_fit_are_refused(tmp_path):
    with pytest.raises(ValueError, match="index into them"):
        States(np.array([0, 3]), ["a", "b"])
    (tmp_path / "far.csv").write_text("frame,state\n9,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="names frame 9"):
        States.read(tmp_path / "far.csv", frames=5)
    (tmp_path / "empty.txt").write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="names no state"):
        States.read(tmp_path / "empty.txt")
    with pytest.raises(ValueError, match="states for 3 frames"):
        trajectory().states([0, 1, 1])
    with pytest.raises(ValueError, match="no state 'shut'"):
        two_states().mask("shut")


def test_a_change_counts_where_the_new_state_lasts():
    state = np.array([0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert lasting_changes(state, 3) == [(6, 7, 0, 1), (9, 10, 1, 2)]            # the one frame of 1 is no change
    assert lasting_changes(state, 1) == [(2, 3, 0, 1), (3, 4, 1, 0), (6, 7, 0, 1), (9, 10, 1, 2)]
    runs = np.array([0] * 7 + [1] * 6)                                           # two trajectories: none across the seam
    assert lasting_changes(state, 3, runs) == [(9, 10, 1, 2)]


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------

def test_the_contacts_are_those_of_an_ensemble_of_the_same_models():
    traj, ens = trajectory(), bioemu_samples()
    assert traj.n == 20 and traj.n_runs == 1 and traj.made.shape == (20, len(traj.contacts))
    mine = Counter((c.kind, c.chain, c.number, int(round(c.share * traj.n))) for c in traj.contacts)
    theirs = Counter((c.type.value, c.chain, c.residue_number, c.n_models) for c in ens.contacts)
    assert mine == theirs and len(traj.contacts) == 125
    assert all(isinstance(c, TrajectoryContact) and c.share == traj.made[:, k].mean() for k, c in enumerate(traj.contacts))
    assert traj.times is not None and traj.times.tolist() == list(range(20)) and traj.step_ns == 1.0


def test_a_contact_has_a_length_in_every_frame_and_a_short_one_where_it_is_made():
    traj = trajectory()
    shown = traj.shown()
    assert shown and all(traj.contacts[k].share >= SHOWN for k in shown)
    assert np.isfinite(traj.distance[:, shown]).all()
    for k in shown:
        made = traj.made[:, k]
        if traj.contacts[k].kind == "hbond" and made.any() and (~made).any():
            assert traj.distance[made, k].max() < 4.2
            assert traj.distance[made, k].mean() < traj.distance[~made, k].mean()


def test_the_tables_do_not_depend_on_how_the_frames_are_given(tmp_path):
    traj, xyz = trajectory(), coordinates()
    np.save(tmp_path / "frames.npy", xyz)
    for frames in (xyz, [xyz[:8], xyz[8:]], tmp_path / "frames.npy"):
        other = Trajectory(models()[0], frames, "AP5", AP5A)
        assert [c.key for c in other.contacts] == [c.key for c in traj.contacts]
        assert (other.made == traj.made).all() and np.allclose(other.ligand_xyz, traj.ligand_xyz, atol=1e-3)
    two = Trajectory(models()[0], [xyz[:8], xyz[8:]], "AP5", AP5A, step_ns=0.5)
    assert two.n_runs == 2 and two.runs.tolist() == [0] * 8 + [1] * 12
    assert two.times is not None and two.times[7] == 3.5 and two.times[8] == 0.0          # each begins at 0
    every_other = Trajectory(models()[0], xyz, "AP5", AP5A, stride=2, step_ns=1.0)
    assert every_other.n == 10 and every_other.step_ns == 2.0
    assert (every_other.made.any(axis=0).sum(), every_other.made.sum()) == (traj.made[::2].any(axis=0).sum(), traj.made[::2].sum())


class Reader:
    """As the reader of a library: a length and a frame for a number, bare or as ``.positions``; it counts what is
    asked of it and refuses to be read through."""

    class Step:
        def __init__(self, positions):
            self.positions = positions

    def __init__(self, frames, wrap=False):
        self.frames, self.wrap, self.asked = frames, wrap, 0

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        self.asked += 1
        return Reader.Step(self.frames[i]) if self.wrap else self.frames[i]

    def __iter__(self):
        raise AssertionError("the reader was read through")


def test_a_reader_is_asked_for_a_frame_when_one_is_needed():
    traj, xyz = trajectory(), coordinates()
    for frames in (Reader(xyz), Reader(xyz, wrap=True), [x for x in xyz], [Reader(xyz[:8]), Reader(xyz[8:], wrap=True)],
                   [Reader(xyz[:8]), xyz[8:]]):
        other = Trajectory(models()[0], frames, "AP5", AP5A)
        assert [c.key for c in other.contacts] == [c.key for c in traj.contacts] and (other.made == traj.made).all()
        assert np.allclose(other.ligand_xyz, traj.ligand_xyz, atol=1e-3)
        readers = [f for f in (frames if isinstance(frames, list) else [frames]) if isinstance(f, Reader)]
        assert other.n_runs == (2 if len(readers) == 2 or isinstance(frames[-1], np.ndarray) and len(frames) == 2 else 1)
        assert all(r.asked <= 2 * len(r) + 3 for r in readers)                   # twice through, and a look at the first
        if readers:
            before = sum(r.asked for r in readers)
            assert other.structure(3).atoms[0].x == pytest.approx(float(xyz[3, 0, 0]))
            assert sum(r.asked for r in readers) == before + 1                   # read again when a frame is drawn
    for bad in (xyz[0], xyz[:2].tolist(), {0: xyz[0]}, [Reader(xyz[:8]), "run.xtc"]):
        with pytest.raises(ValueError, match="frames are an array"):
            Trajectory(models()[0], bad, "AP5", AP5A)


def test_states_may_be_those_of_every_frame_before_the_stride(tmp_path):
    thinned = Trajectory(models()[0], coordinates(), "AP5", AP5A, stride=2)
    labels = ["a", "b"] * 5 + ["b", "a"] * 5                                     # one for each of the 20 frames given
    assert thinned.n == 10 and thinned.states(labels).of_frame.tolist() == [0] * 5 + [1] * 5
    assert thinned.states(["a"] * 4 + ["b"] * 6).of_frame.tolist() == [0] * 4 + [1] * 6             # or for the 10 left
    (tmp_path / "some.csv").write_text("frame,state\n0,open\n1,shut\n18,open\n", encoding="utf-8")
    assert thinned.states(tmp_path / "some.csv").of_frame.tolist() == [0] + [-1] * 8 + [0]         # frames as given
    with pytest.raises(ValueError, match=r"has 10 \(20 before the stride\)"):
        thinned.states(["a"] * 7)


def test_samples_without_an_order_are_called_models():
    """As an ensemble calls them, by the number their file gives them; and their spread is not called an energy."""
    ms, states = models(), ["a"] * 12 + ["b"] * 8
    samples, bare = (Trajectory(ms[0], x, "AP5", AP5A, ordered=False) for x in (ms, coordinates()))
    for traj in (samples, bare):
        for view in ("movement", "states", "surface"):
            for interactive in (True, False):
                res = traj.render(view, states=states, interactive=interactive, **({"few": 1} if view == "surface" else {}))
                assert "frame" not in "".join(words(res.svg)) and "kT" not in "".join(words(res.svg)), view
                assert any("models" in w for w in words(res.svg)), view
                assert not any("frame" in note for note in res.notes), view
    k = samples.render("states", states=states).data["frame"]
    assert f"Structure: model {ms[k].model}." in "".join(words(samples.render("states", states=states).svg))
    assert f"Structure: model {k + 1}." in "".join(words(bare.render("states", states=states).svg))
    assert samples.diagram().ensemble == "20 models" and trajectory().diagram().ensemble == "20 frames"
    in_time = trajectory().render("surface", states=states, few=1)
    assert "kT" in words(in_time.svg) and any("share of the frames, in kT" in w for w in words(in_time.svg))


def test_the_key_says_how_many_frames_a_share_is_of():
    states = ["a"] * 12 + ["b"] * 8
    for frames, says in ((None, "share of 20 frames"), ("b", "share of 8 frames of b"), ([0, 1, 2], "share of 3 frames")):
        res = trajectory().render("movement", frames=frames, states=states)
        assert any(says + "," in w for w in words(res.svg)), says


def test_where_the_complex_lies_in_space_changes_nothing():
    traj, xyz = trajectory(), coordinates().astype(float)
    turn, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
    turn *= np.sign(np.linalg.det(turn))
    moved = xyz.copy()
    moved[1:] = moved[1:] @ turn.T + np.array([30.0, -12.0, 5.0])                # every frame but the first, as one body
    other = Trajectory(models()[0], moved.astype(np.float32), "AP5", AP5A)
    assert (other.made == traj.made).all()
    assert np.allclose(other.rmsf(), traj.rmsf(), atol=0.02)                     # the frames are put on their pocket first
    assert len(traj.rmsf()) == len(traj.ligand_names) == 57 and traj.rmsf().min() > 0


def test_frames_that_are_not_the_topologys_are_refused(tmp_path):
    xyz = coordinates()
    with pytest.raises(ValueError, match="nanometres"):
        Trajectory(models()[0], xyz / 10.0, "AP5", AP5A)
    with pytest.raises(EnsembleError, match="not those of this topology"):
        Trajectory(models()[0], xyz[:, :-3], "AP5", AP5A)
    with pytest.raises(ValueError, match="no trajectory format is read"):
        Trajectory(models()[0], tmp_path / "run.xtc", "AP5", AP5A)
    with pytest.raises(ValueError, match="at least two frames"):
        Trajectory(models()[0], xyz[:1], "AP5", AP5A)


def test_poses_are_the_places_the_ligand_comes_back_to():
    xyz = coordinates()
    back = Trajectory(models()[0], np.concatenate([xyz[:1]] * 6 + [xyz[1:2]] * 4), "AP5", AP5A)
    st = back.poses()
    assert st.names == ["pose 1", "pose 2"] and st.of_frame.tolist() == [0] * 6 + [1] * 4
    alone = trajectory().poses()                                                 # twenty samples, each elsewhere
    assert alone.unassigned >= 0.5 and all(share >= 0.1 for share in alone.share)


def test_the_diagram_of_some_frames_is_a_diagram_of_the_library():
    traj, st = trajectory(), two_states()
    dia = traj.diagram()
    assert isinstance(dia, Diagram) and dia.render().status == "ok"
    of_open = traj.diagram("open", states=st)
    assert of_open.render().status == "ok"
    assert st.mask("open")[traj.typical(st.mask("open"))]                        # drawn on a frame of that state
    with pytest.raises(ValueError, match="names a state"):
        traj.diagram("open")


# ---------------------------------------------------------------------------
# The figures
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("view", VIEWS)
def test_every_view_is_one_figure_that_is_the_same_twice(view):
    traj = trajectory()
    res = traj.render(view, states=two_states(), least=0.4)
    assert res.status == "ok" and res.figure == view and res.svg and res.scene is not None
    root = ET.fromstring(res.svg)
    assert root.get("class", "").split()[0] == "bindview" and "<script" not in res.svg
    assert len(groups(res.scene, "diagram")) == 1 and res.atoms
    assert traj.render(view, states=two_states(), least=0.4).svg == res.svg
    assert "#" not in "".join(g.cls for g in groups(res.scene, "tv"))
    if view != "movement":                                                       # it answers the pointer, by its own class
        scope = next(c for c in groups(res.scene, "tv")[0].cls.split() if re.fullmatch(r"tv-[0-9a-f]{8}", c))
        assert f".{scope}" in style_of(res.svg) and ".tv-scope" not in res.svg and ":hover" in style_of(res.svg)


@pytest.mark.parametrize("view", VIEWS)
def test_for_print_a_view_holds_no_style_sheet_of_its_own(view):
    res = trajectory().render(view, states=two_states(), least=0.4, interactive=False)
    assert res.status == "ok" and ":hover" not in res.svg and "animation" not in res.svg and "lf-live" not in res.svg
    assert 'display="none"' not in res.svg
    if view in ("states", "played"):                                             # a diagram for each state, or stills
        assert len(groups(res.scene, "diagram")) == (2 if view == "states" else OPTIONS["played"]["stills"])


def test_a_view_takes_its_own_options_and_refuses_the_others():
    traj = trajectory()
    assert set(OPTIONS) == {"", *VIEWS} and traj.VIEWS == VIEWS
    with pytest.raises(TypeError, match="takes no cells"):
        traj.render("rows", cells=3)
    with pytest.raises(ValueError, match="unknown view 'film'"):
        traj.render("film")
    with pytest.raises(ValueError, match="x and y hold 3 and 3"):
        traj.render("surface", states=two_states(), x=[1, 2, 3], y=[1, 2, 3])
    with pytest.raises(ValueError, match="give x and y, or neither"):
        traj.render("surface", states=two_states(), x=np.arange(20.0))
    samples = Trajectory(models()[0], coordinates(), "AP5", AP5A, ordered=False)
    for view in ("rows", "played", "network"):
        with pytest.raises(ValueError, match="follow each other in time"):
            samples.render(view, states=two_states())
    assert samples.render("states", states=two_states(), least=0.4).status == "ok"


def test_without_states_a_view_that_needs_them_takes_the_poses_and_says_so():
    res = trajectory().render("states", least=0.4)
    assert any("no states were given" in w for w in res.warnings)
    assert not trajectory().render("movement").warnings


def test_frames_that_are_all_in_no_state_are_no_states_to_draw():
    nowhere = States(np.full(20, -1), [])
    for view in ("states", "network", "surface"):
        with pytest.raises(ValueError, match="every frame is in no state"):
            trajectory().render(view, states=nowhere, interactive=False)
    plain = trajectory().render("rows", least=0.5)
    assert trajectory().render("rows", states=nowhere, least=0.5).svg == plain.svg            # as if none were given


def test_a_line_is_as_strong_as_the_share_of_the_frames_that_make_its_contact():
    traj, st = trajectory(), two_states()
    res = traj.render("states", states=st, least=0.4)
    share = traj.made.mean(axis=0)
    drawn = {int(c[4:]): g for g in groups(res.scene, "tv-k") for c in g.cls.split() if re.fullmatch(r"tv-k\d+", c)}
    assert drawn and all(k in traj.shown(0.4, st) for k in drawn)
    assert all(g.opacity == pytest.approx(float(strength(share[k]))) for k, g in drawn.items())
    css = style_of(res.svg)
    of_open = traj.made[st.mask("open")].mean(axis=0)
    k = max(drawn, key=lambda j: abs(of_open[j] - share[j]))                     # the contact the state changes most
    rules = [rule.split("{", 1) for rule in css.split("}") if "{" in rule]
    pointed = [body for selector, body in rules if ".tv-pick.tv-s1:hover" in selector and re.search(rf"\.tv-k{k}\b", selector)]
    assert pointed == [f"opacity:{float(strength(of_open[k])):g}"]             # the state pointed at: its own share
    assert res.data["states"]["open"][traj.label(k)] == round(float(of_open[k]), 3)
    assert len(groups(res.scene, "tv-chip")) == 4                                # all frames, two states, other


def test_what_is_clicked_gives_way_to_what_is_pointed_at():
    css = style_of(trajectory().render("states", states=two_states(), least=0.4).svg)
    assert ":not(:has(.tv-pick:hover)):has(.tv-pick.tv-s0:focus)" in css


def test_the_rows_say_when_each_contact_is_made():
    traj = trajectory()
    res = traj.render("rows", states=two_states(), least=0.5, bins=20, width=200)
    shown = traj.shown(0.5, two_states())
    assert len(groups(res.scene, "tv-row")) == len(shown) == len(res.data["contacts"])
    assert res.data["bins"] == 20 and f"opacity:{FAINT:g}" in style_of(res.svg)
    wide = traj.render("rows", states=two_states(), least=0.5, bins=20, width=400)
    assert wide.scene.width == pytest.approx(res.scene.width + 200)


def test_the_network_counts_the_changes_that_last():
    traj, st = trajectory(), two_states()
    res = traj.render("network", states=st, lasting=2)
    assert res.data["changes"] == {"closed → open": 1, "open → other": 1} and res.data["lasting_frames"] == 2
    assert len(groups(res.scene, "tv-node")) == 3 and len(groups(res.scene, "tv-edge")) == 2
    assert res.notes[0].startswith("2 changes into a state that then lasts 2 ns")


def test_the_surface_takes_axes_from_outside_or_makes_its_own():
    traj, st = trajectory(), two_states()
    own = traj.render("surface", states=st, least=0.4, cells=8)
    parts = own.data["components"]
    assert len(parts) == 2 and parts[0]["variance"] >= parts[1]["variance"] > 0
    assert set(parts[0]["weights"]) <= {traj.label(k) for k in traj.shown(0.4, st)}
    assert "Component 1" in own.svg and own.data["cells"] == 8
    x = np.where(st.of_frame == 0, 0.0, 5.0) + np.linspace(0, 0.5, 20)
    given = traj.render("surface", states=st, least=0.4, cells=8, x=x, y=traj.rmsf().mean() * np.ones(20), labels=("opening", "nothing"))
    assert "opening" in given.svg and "Component 1" not in given.svg and "components" not in given.data


def test_both_axes_of_a_surface_are_named_beside_themselves():
    res = trajectory().render("surface", states=two_states())
    names = [el for el in ET.fromstring(res.svg).iter() if el.tag.endswith("text") and "Component" in "".join(el.itertext())]
    assert ["".join(el.itertext()) for el in names] == res.data["axes"] and all("% of the variance" in n for n in res.data["axes"])
    across, up = names
    assert across.get("transform") is None and up.get("transform", "").startswith("rotate(-90 ")
    assert not any(re.fullmatch(r"-[\d.]+", w) for w in words(res.svg))                     # a minus is a minus, not a hyphen


def many(runs: "list[list[int]]", each: int = 10) -> Trajectory:
    """Runs made of some of the samples, each held for a while: enough frames in a cell to speak of one."""
    return Trajectory(models()[0], [np.repeat(coordinates()[r], each, axis=0) for r in runs], "AP5", AP5A)


def test_a_surface_says_where_it_says_little():
    """Too few frames for its cells, states in the same cells, and depths that no trajectory ties to each other."""
    few = trajectory().render("surface", states=two_states())
    assert any(w.startswith("Too few frames for a surface: ") for w in few.warnings)
    assert any(w.startswith("Too few frames") for w in words(few.svg)) and "kT" not in "".join(words(few.svg))
    bare = trajectory().render("surface", states=two_states(), caption=False)
    assert any(w.startswith("Too few") for w in bare.warnings) and not any("Too few" in w for w in words(bare.svg))

    two = many([list(range(8)), list(range(8, 16))])
    apart_runs = two.render("surface", states=["a"] * 80 + ["b"] * 80).warnings
    assert apart_runs == ["No trajectory links a and b: their depths do not compare."]
    mixed = two.render("surface", states=["a", "b"] * 80).warnings                        # both in every cell of both runs
    assert len(mixed) == 1 and mixed[0].startswith("These axes do not tell ")
    linked = many([list(range(16)), [*range(8, 16), *range(8)]])                           # each run goes through both
    assert linked.render("surface", states=["a"] * 80 + ["b"] * 160 + ["a"] * 80).warnings == []             # nothing to say


def test_marks_of_states_do_not_cover_each_other():
    from bindview.trajectory_views import _beside, _groups, in_common

    far = [(50.0, 50.0), (200.0, 80.0)]
    assert _beside(far, 18.0, (0.0, 0.0, 300.0, 300.0)) == far                              # what is apart stays where it is
    for at in ([(5.0, 50.0), (5.0, 50.0)], [(10.0, 10.0), (12.0, 10.0), (11.0, 13.0)]):
        out = _beside(at, 18.0, (0.0, 0.0, 300.0, 300.0))
        assert min(np.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(out) for b in out[i + 1:]) > 17.0
        assert all(0.0 <= x <= 300.0 and 0.0 <= y <= 300.0 for x, y in out)
    a, b = np.zeros((9, 9)), np.zeros((9, 9))
    a[2, 2], b[7, 7] = 5, 5
    assert in_common(a, 3 * a) == pytest.approx(1.0) and in_common(a, b) == 0.0
    assert _groups(4, [(1, 3)]) == [[0], [1, 3], [2]] and _groups(3, [(0, 1), (1, 2)]) == [[0, 1, 2]]


def test_an_axis_has_the_marks_to_read_a_scale_from():
    from bindview.trajectory_views import _ticks

    assert _ticks(-4.9, 4.4, 4) == [-4.0, -2.0, 0.0, 2.0, 4.0]                          # steps of 5 would leave the 0 alone
    assert _ticks(-4.2, 3.1, 4) == [-4.0, -2.0, 0.0, 2.0] and _ticks(0.0, 1.0, 4) == [0.0, 0.5, 1.0]
    rng = np.random.default_rng(3)
    for lo, span in zip(rng.uniform(-50, 50, 2000), 10.0 ** rng.uniform(-2, 4, 2000)):
        for most in (4, 5):
            marks = _ticks(lo, lo + span, most)
            assert 3 <= len(marks) <= 8 and lo - 1e-6 <= marks[0] and marks[-1] <= lo + span + 1e-6, (lo, span)


def test_apart_says_how_well_the_cells_tell_the_states():
    of_frame = np.array(([0] * 5 + [1] * 5) * 8)
    assert apart(of_frame, of_frame.copy(), 2) == 1.0                            # a cell for each state
    assert apart(of_frame, np.zeros(80, dtype=int), 2) == 0.5                    # one cell for both
    assert apart(of_frame[:10], of_frame[:10], 2) is None                        # too few frames to say


@pytest.mark.parametrize("theme", ["dark", "auto"])
def test_the_figures_follow_the_theme_and_the_colours(theme):
    res = trajectory().render("surface", theme, states=two_states(), least=0.4, cells=8, colors="contrast", title="AK")
    assert res.status == "ok" and res.theme == theme and ">AK<" in re.sub(r"\s+", "", res.svg)
    light = trajectory().render("surface", states=two_states(), least=0.4, cells=8, colors="contrast", title="AK")
    assert res.svg != light.svg and res.scene.width == light.scene.width


def test_a_figure_is_written_where_it_is_asked_for(tmp_path):
    res = trajectory().render_svg(tmp_path / "movement.svg", "movement", caption=False, scale=2.0)
    assert res.path == tmp_path / "movement.svg" and res.path.read_text(encoding="utf-8") == res.svg
    plain = trajectory().render("movement")
    width = lambda svg: float(ET.fromstring(svg).get("width", "0").rstrip("px"))  # noqa: E731
    assert width(res.svg) == pytest.approx(2 * width(plain.svg))
    assert set(res.data["rmsf"]) == set(trajectory().ligand_names) and res.data["scale"]["angstrom"] > 0
