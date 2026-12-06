"""Tests for ``scripts/make_maze.py``, the generator of the committed maze fixture."""

import importlib.util
from collections import deque
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

import pypft
from pypft.dft import harmonics
from pypft.grid import AdequacyWarning

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "make_maze.py"
_SAMPLES_DIR = _REPO_ROOT / "tests" / "samples"


def _load_script() -> ModuleType:
    """Import ``scripts/make_maze.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location(
        name="make_maze", location=_SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec=spec)
    spec.loader.exec_module(module)
    return module


make_maze = _load_script()


def _carve(
    *, rings: int = 4, inner_sectors: int = 8, max_sectors: int = 32, seed: int = 0
):
    """Carve a maze with small, fast defaults."""
    return make_maze.carve_maze(
        rings=rings, inner_sectors=inner_sectors, max_sectors=max_sectors, seed=seed
    )


# ========================================================================================
# Ring layout
# ========================================================================================


def test_default_ring_layout() -> None:
    sectors = make_maze.ring_sectors(
        rings=make_maze.DEFAULT_RINGS,
        inner_sectors=make_maze.DEFAULT_INNER_SECTORS,
        max_sectors=make_maze.DEFAULT_N_ANGULAR // make_maze.SAMPLES_PER_SECTOR,
    )
    assert sectors == (8,) + (16,) * 7
    assert make_maze.DEFAULT_N_ANGULAR % sectors[-1] == 0


@pytest.mark.parametrize("rings", [1, 3, 8])
@pytest.mark.parametrize("max_sectors", [8, 24, 64])
def test_rings_sets_the_ring_count_and_sectors_double_outward(
    rings: int, max_sectors: int
) -> None:
    sectors = make_maze.ring_sectors(
        rings=rings, inner_sectors=8, max_sectors=max_sectors
    )
    assert len(sectors) == rings
    assert sectors[0] == 8
    for inner, outer in zip(sectors, sectors[1:]):
        assert outer in (inner, 2 * inner)
    assert max(sectors) <= max_sectors


# ========================================================================================
# Maze generation
# ========================================================================================


def test_same_seed_gives_identical_maze() -> None:
    assert _carve(seed=7) == _carve(seed=7)


def test_different_seed_gives_different_maze() -> None:
    assert _carve(seed=0).passages != _carve(seed=1).passages


@pytest.mark.parametrize("rings", [1, 2, 4, 7])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_maze_is_perfect(rings: int, seed: int) -> None:
    maze = _carve(rings=rings, seed=seed)
    cells = [make_maze.COURTYARD] + [
        (ring, sector)
        for ring, count in enumerate(maze.sectors, start=1)
        for sector in range(count)
    ]

    # A spanning tree: one passage fewer than cells, and every cell reachable.
    assert len(maze.passages) == len(cells) - 1
    neighbors: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for passage in maze.passages:
        a, b = sorted(passage)
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    reached = {make_maze.COURTYARD}
    queue = deque([make_maze.COURTYARD])
    while queue:
        for neighbor in neighbors.get(queue.popleft(), []):
            if neighbor not in reached:
                reached.add(neighbor)
                queue.append(neighbor)
    assert reached == set(cells)

    # The courtyard has exactly one doorway, into the innermost ring.
    (doorway,) = neighbors[make_maze.COURTYARD]
    assert doorway[0] == 1


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"rings": 0}, ValueError),
        ({"rings": 2.0}, TypeError),
        ({"inner_sectors": 2}, ValueError),
        ({"max_sectors": 4}, ValueError),
        ({"seed": -1}, ValueError),
    ],
)
def test_carve_maze_rejects_invalid_input(kwargs: dict, error: type) -> None:
    with pytest.raises(error):
        _carve(**kwargs)


# ========================================================================================
# Drawing
# ========================================================================================


def test_outer_wall_is_closed_except_at_the_entrance() -> None:
    maze = _carve()
    count = maze.sectors[-1]
    # One point in the middle of every outer-wall arc, exactly on the wall.
    theta = (np.arange(count) + 0.5) * 2 * np.pi / count
    values = make_maze.draw_maze(
        maze, r=np.ones(count), theta=theta, maze_radius=1.0, wall_thickness=0.25
    )
    expected = np.full(count, make_maze.WALL_VALUE)
    expected[maze.entrance] = make_maze.CORRIDOR_VALUE
    np.testing.assert_array_equal(values, expected)


def test_courtyard_center_and_outside_are_open() -> None:
    maze = _carve()
    values = make_maze.draw_maze(
        maze,
        r=np.array([0.0, 0.1, 1.2]),
        theta=np.zeros(3),
        maze_radius=1.0,
        wall_thickness=0.25,
    )
    np.testing.assert_array_equal(values, make_maze.CORRIDOR_VALUE)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_wall_between_neighbors_is_open_exactly_at_a_passage(seed: int) -> None:
    maze = _carve(seed=seed)
    rings = len(maze.sectors)
    depth = 1.0 / (rings + 1)
    r, theta, expected = [], [], []
    for ring, count in enumerate(maze.sectors, start=1):
        width = 2 * np.pi / count
        inner_count = maze.sectors[ring - 2] if ring > 1 else 1
        for sector in range(count):
            # The radial wall at the start of the sector, halfway through the ring.
            r.append((ring + 0.5) * depth)
            theta.append(sector * width)
            expected.append(maze.is_open((ring, (sector - 1) % count), (ring, sector)))
            # The circular wall on the sector's inner side, at the arc's middle.
            r.append(ring * depth)
            theta.append((sector + 0.5) * width)
            inner = (ring - 1, sector * inner_count // count)
            expected.append(maze.is_open(inner, (ring, sector)))
    values = make_maze.draw_maze(
        maze,
        r=np.array(r),
        theta=np.array(theta),
        maze_radius=1.0,
        wall_thickness=0.25,
    )
    np.testing.assert_array_equal(
        values,
        np.where(expected, make_maze.CORRIDOR_VALUE, make_maze.WALL_VALUE),
    )


def test_draw_maze_rejects_wall_thickness_of_a_full_ring() -> None:
    with pytest.raises(ValueError):
        make_maze.draw_maze(
            _carve(),
            r=np.ones(1),
            theta=np.zeros(1),
            maze_radius=1.0,
            wall_thickness=1.0,
        )


def test_sample_maze_on_grid_rejects_n_angular_not_a_sector_multiple() -> None:
    maze = _carve(max_sectors=16)
    grid = pypft.PolarGrid(n_radial=8, n_angular=40, R=1.0)
    with pytest.raises(ValueError):
        make_maze.sample_maze_on_grid(
            maze, grid=grid, maze_fraction=0.95, wall_thickness=0.25
        )


@pytest.mark.parametrize("maze_fraction", [0.0, 1.5])
def test_sample_maze_on_grid_rejects_maze_fraction_outside_unit_interval(
    maze_fraction: float,
) -> None:
    grid = pypft.PolarGrid(n_radial=8, n_angular=48, R=1.0)
    with pytest.raises(ValueError):
        make_maze.sample_maze_on_grid(
            _carve(max_sectors=16),
            grid=grid,
            maze_fraction=maze_fraction,
            wall_thickness=0.25,
        )


def _sample_uniform(**kwargs):
    """Sample a small maze on a uniform polar grid, with overridable arguments."""
    arguments = {
        "n_radial": 64,
        "n_angular": 48,
        "radius": 1.0,
        "maze_fraction": 0.95,
        "wall_thickness": 0.25,
    }
    arguments.update(kwargs)
    return make_maze.sample_maze_uniform_polar(_carve(max_sectors=16), **arguments)


def test_sample_maze_uniform_polar_uses_cartesian_to_polar_radii() -> None:
    """Every spoke holds the maze at ``k * radius / n_radial``, the same radii."""
    maze = _carve(max_sectors=16)
    uniform = _sample_uniform()
    assert uniform.shape == (64, 48)
    assert uniform.dtype == np.uint8
    radii = np.arange(64) / 64
    angles = harmonics(n_angular=48) * (2 * np.pi / 48)
    expected = make_maze.draw_maze(
        maze,
        r=radii[:, np.newaxis],
        theta=angles[np.newaxis, :],
        maze_radius=0.95,
        wall_thickness=0.25,
    )
    np.testing.assert_array_equal(uniform, np.round(expected * 255).astype(np.uint8))


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"n_angular": 40}, ValueError),
        ({"maze_fraction": 1.5}, ValueError),
        ({"n_radial": 0}, ValueError),
        ({"n_radial": 64.0}, TypeError),
        ({"radius": 1}, TypeError),
        ({"radius": 0.0}, ValueError),
    ],
)
def test_sample_maze_uniform_polar_rejects_invalid_input(
    kwargs: dict, error: type
) -> None:
    with pytest.raises(error):
        _sample_uniform(**kwargs)


# ========================================================================================
# The committed fixture
# ========================================================================================


def _generate_defaults(output_dir: Path) -> None:
    """Run the script with its defaults, whose grid ``check_adequacy`` warns about."""
    with pytest.warns(AdequacyWarning):
        make_maze.main(argv=["--output-dir", str(output_dir)])


@pytest.mark.slow
def test_defaults_reproduce_committed_fixture(tmp_path: Path) -> None:
    _generate_defaults(output_dir=tmp_path)

    for filename in (
        make_maze.POLAR_FILENAME,
        make_maze.UNIFORM_POLAR_FILENAME,
        make_maze.SOURCE_FILENAME,
    ):
        generated = np.asarray(Image.open(tmp_path / filename))
        committed = np.asarray(Image.open(_SAMPLES_DIR / filename))
        np.testing.assert_array_equal(generated, committed)

    for filename in (make_maze.POLAR_FILENAME, make_maze.UNIFORM_POLAR_FILENAME):
        polar = np.asarray(Image.open(tmp_path / filename))
        assert polar.dtype == np.uint8
        assert polar.shape == (make_maze.DEFAULT_N_RADIAL, make_maze.DEFAULT_N_ANGULAR)
    assert (tmp_path / make_maze.CARTESIAN_FILENAME).is_file()


#: Measured relative L2 difference between ``forward_pft`` of the resampled uniform
#: fixture and ``forward_pft`` of the on-grid fixture: 7.8e-3 (7.0e-2 between the
#: two spatial arrays themselves). The walls are discontinuous, so a cubic spline
#: rings at every wall a spoke crosses; that, not the transform, is the difference.
#: Allowed here with a margin of ~2.6x.
_UNIFORM_FIXTURE_RTOL = 2e-2


def test_resampled_uniform_fixture_transforms_like_the_on_grid_fixture() -> None:
    on_grid = np.asarray(Image.open(_SAMPLES_DIR / make_maze.POLAR_FILENAME))
    uniform = np.asarray(Image.open(_SAMPLES_DIR / make_maze.UNIFORM_POLAR_FILENAME))
    grid = pypft.PolarGrid(
        n_radial=make_maze.DEFAULT_N_RADIAL,
        n_angular=make_maze.DEFAULT_N_ANGULAR,
        R=make_maze.DEFAULT_RADIUS,
    )
    resampled = pypft.resample_uniform_polar(
        values=uniform, grid=grid, radius=make_maze.DEFAULT_RADIUS
    )
    from_uniform = pypft.forward_pft(f=resampled + 0j, grid=grid)
    from_grid = pypft.forward_pft(f=on_grid + 0j, grid=grid)
    difference = np.linalg.norm(from_uniform - from_grid) / np.linalg.norm(from_grid)
    assert difference < _UNIFORM_FIXTURE_RTOL


# ========================================================================================
# The ring-consistent route's input
# ========================================================================================

#: Measured relative L2 difference between ``sample_maze_rings`` (the maze evaluated
#: analytically on true rings) and ``pypft.sample_harmonics_cartesian`` of the same
#: maze drawn on a 512-pixel grid by ``draw_maze_cartesian``: 0.119. The walls are
#: discontinuous and a few pixels thick, so bilinear pixel interpolation, and the
#: half-pixel offset between the drawn grid's center and the sampler's, dominate.
#: Allowed here with a margin of ~1.7x.
_RINGS_CARTESIAN_RTOL = 0.2


def test_sample_maze_rings_agrees_with_the_cartesian_ring_sampler() -> None:
    maze = _carve(rings=4, max_sectors=16)
    n_radial, n_angular, size = 64, 48, 512
    rings = make_maze.sample_maze_rings(
        maze,
        grid=pypft.PolarGrid(n_radial=n_radial, n_angular=n_angular, R=1.0),
        maze_fraction=0.95,
        wall_thickness=0.25,
        n_quadrature=512,
    )
    image = make_maze.draw_maze_cartesian(
        maze, size=size, radius=1.0, maze_fraction=0.95, wall_thickness=0.25
    )
    # The same rings in pixels: draw_maze_cartesian spans [-R, R] over size pixels.
    pixel_grid = pypft.PolarGrid(
        n_radial=n_radial, n_angular=n_angular, R=(size - 1) / 2
    )
    cartesian = pypft.sample_harmonics_cartesian(
        image=image.astype(np.float64), grid=pixel_grid
    )
    assert rings.shape == (n_radial, n_angular)
    assert rings.dtype == complex
    difference = np.linalg.norm(cartesian - rings) / np.linalg.norm(rings)
    assert difference < _RINGS_CARTESIAN_RTOL


def test_sample_maze_rings_of_a_real_maze_is_conjugate_symmetric() -> None:
    grid = pypft.PolarGrid(n_radial=16, n_angular=48, R=1.0)
    rings = make_maze.sample_maze_rings(
        _carve(rings=4, max_sectors=16),
        grid=grid,
        maze_fraction=0.95,
        wall_thickness=0.25,
        n_quadrature=256,
    )
    # A real function's harmonics -n and n are complex conjugates; the even grid's
    # unpaired harmonic -n_angular // 2 is skipped.
    for column, harmonic in enumerate(grid.harmonics[1:], start=1):
        partner = int(np.flatnonzero(grid.harmonics == -harmonic)[0])
        np.testing.assert_allclose(
            rings[:, column], np.conj(rings[:, partner]), rtol=0, atol=1e-9
        )


@pytest.mark.parametrize(("n_quadrature", "error"), [(0, ValueError), (8.0, TypeError)])
def test_sample_maze_rings_rejects_invalid_quadrature(
    n_quadrature: object, error: type
) -> None:
    with pytest.raises(error):
        make_maze.sample_maze_rings(
            _carve(rings=4, max_sectors=16),
            grid=pypft.PolarGrid(n_radial=8, n_angular=48, R=1.0),
            maze_fraction=0.95,
            wall_thickness=0.25,
            n_quadrature=n_quadrature,
        )
