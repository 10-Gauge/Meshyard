"""Fins, wings and the walls of nozzles get thick enough to print."""
import numpy as np
import pytest
import trimesh

from scsandbox import printprep, thicken


def box(size, at=(0, 0, 0)):
    m = trimesh.creation.box(size)
    m.apply_translation(at)
    return m


def solid(outline, depth, axis=1, at=0.0):
    """An outline drawn in the plane across this axis, as thick as `depth`."""
    m = trimesh.creation.extrude_triangulation(np.array(outline, float), [[0, i, i + 1] for i in range(1, len(outline) - 1)], depth)
    m.vertices = np.insert(m.vertices[:, :2], axis, m.vertices[:, 2] - depth / 2 + at, axis=1)
    m.fix_normals()
    return m


def printed(*parts, least=1.6):
    """The surface of these parts (in mm) as it is printed, and its grid."""
    parts = [(str(i), m) for i, m in enumerate(parts)]
    g = printprep.voxelize(parts, printprep.PrintOptions(voxel_mm=0.2), extra_mm=0.8, log=lambda *_: None)
    m = g.to_mesh(True, parts, lambda *_: None, None, thicken.Least(least, 0.4) if least else None)
    assert m.is_watertight and m.is_winding_consistent
    return m, g


def through(m, axis, *at):
    """Where a line along this axis enters and leaves the print. at: its other two coordinates."""
    t = m.triangles
    a, b, c = np.moveaxis(np.delete(t, axis, axis=2) - np.add(at, [2e-4, 3e-4]), 1, 0)
    w = np.stack([p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] for p, q in ((b, c), (c, a), (a, b))], axis=1)
    hit = (w > 0).all(axis=1) | (w < 0).all(axis=1)
    return np.sort((w[hit] / w[hit].sum(axis=1, keepdims=True) * t[hit][:, :, axis]).sum(axis=1))


HULL = box([30, 12, 8])


def test_a_fin_grows_evenly_on_both_sides_and_around_its_rim():
    fin = box([12, 0.5, 14], (0, 0, 7))       # 10 mm of it stick out
    thin, thick = printed(HULL, fin, least=0)[0], printed(HULL, fin)[0]
    for x, z in ((0, 7), (0, 12), (4, 9), (-4, 12)):
        a, b = through(thin, 1, x, z)
        assert b - a < 0.9
        a, b = through(thick, 1, x, z)
        assert 1.5 < b - a < 1.75 and abs(a + b) < 0.06
    # the rim moves out as far as the sides do, the hull stays
    assert 0.35 < thick.bounds[1, 2] - thin.bounds[1, 2] < 0.65
    assert np.allclose(through(thick, 1, 12, 0), through(thin, 1, 12, 0), atol=0.02)
    assert np.allclose(thick.bounds[:, :2], thin.bounds[:, :2], atol=0.03)


def test_a_wing_that_lies_flat_counts_too_and_gets_no_step():
    # 3 mm thick at the hull, 0.4 mm at the tip
    wing = solid([[4, -1.5], [30, -0.2], [30, 0.2], [4, 1.5]], 14, axis=0)
    thin, thick = printed(HULL, wing, least=0)[0], printed(HULL, wing)[0]
    out = np.arange(8, 28.5, 0.5)
    before, now = (np.array([np.ptp(through(m, 2, 0, y)) for y in out]) for m in (thin, thick))
    assert before[-1] < 1.0 and now.min() > 1.5
    assert np.abs(now - before)[before > 2.0].max() < 0.1
    assert np.abs(np.diff(now)).max() < 0.12, "smooth from the thick part to the thin one"


def test_low_ribs_and_steps_stay_as_they_are():
    rib, step = box([20, 0.5, 1.6], (0, 3, 4.8)), box([10, 4, 1.0], (0, -3, 4.5))
    m, g = printed(HULL, rib, step)
    assert g.thickened == 0
    assert np.ptp(through(m, 1, 0, 5.2)) < 7.0


def test_a_stub_whose_growth_evens_out_to_nothing_stays_as_it_is():
    stub = box([3, 0.8, 11.4])      # sticks out 1.7 mm, and stopped the whole export
    m, g = printed(HULL, stub)
    assert not g.thickened and g.old is None
    assert abs(m.bounds[1, 2] - printed(HULL, stub, least=0)[0].bounds[1, 2]) < 0.02


def test_a_gap_between_two_fins_stays_open():
    fins = [box([12, 0.5, 14], (0, y, 7)) for y in (-1.3, 1.3)]
    a, b, c, d = through(printed(HULL, *fins)[0], 1, 0, 9)
    assert c - b > 1.2 and b - a > 1.1 and d - c > 1.1


def test_a_skin_over_a_hollow_grows_inside():
    """A deep bay that is open at the front, right under the top of a block."""
    block = [box([30, 26, 4], (0, 0, -4)), box([30, 26, 0.6], (0, 0, 5.7)), box([10, 26, 8], (10, 0, 2)),
             box([10, 26, 8], (-10, 0, 2)), box([10, 6, 8], (0, 10, 2))]
    thin, thick = printed(*block, least=0)[0], printed(*block)[0]
    for x, y in ((0, 0), (2, -5), (-2, 3)):
        before, now = through(thin, 2, x, y)[-2:], through(thick, 2, x, y)[-2:]
        assert np.ptp(before) < 1.0 and np.ptp(now) > 1.35
        assert abs(now[1] - before[1]) < 0.04, "nothing shows on top"
    assert len(through(thick, 2, 0, 0)) == 4, "the bay stays open"


@pytest.mark.parametrize("least, much", [(1.6, 1.5), (1.2, 1.1), (0.8, 0.0)])
def test_how_thick_is_up_to_the_settings(least, much):
    m, g = printed(HULL, box([12, 0.6, 14], (0, 0, 7)), least=least)
    assert np.ptp(through(m, 1, 0, 9)) > max(much, 0.6)
    assert bool(g.thickened) == bool(much)
    # where the surface went from is known, for the details that were found on it
    assert (g.old is None) == (not much) and g.grown < least / 2 + 0.01


def rack(apart, kind="rack"):
    """Three missiles side by side under a hull, each with four fins, on one rack."""
    out = [box([30, 12, 4], (0, 0, 4))]
    for y in (-apart, 0, apart):
        body = trimesh.creation.cylinder(0.63, 16, sections=24, transform=trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        body.apply_translation((0, y, 0))
        out += [body, box([2, 2.3, 0.18], (-6, y, 0)), box([2, 0.18, 2.3], (-6, y, 0))]
    out += [box([1.5, 2 * apart, 1.4], (0, 0, 1.3))]
    for m in out[1:]:
        m.metadata["item"] = ("port", "Rack", kind, np.eye(3))
    return out


def test_missiles_on_a_rack_stay_apart():
    """Gaps in a hull are sealed, and the gaps between missiles were too."""
    m, _ = printed(*rack(2.0))
    assert len(through(m, 1, 4, 0)) == 6, "three bodies with two gaps"
    m, _ = printed(*rack(2.0, kind="gun"))
    assert len(through(m, 1, 4, 0)) == 2, "anything else is sealed as before"
