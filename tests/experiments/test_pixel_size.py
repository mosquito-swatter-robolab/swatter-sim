import math

import pixel_size
import pytest


def expected_disc_area_px(fov_deg, height_px, distance_m, sphere_radius_m):
    focal_px = (height_px / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    radius_px = focal_px * math.tan(math.asin(sphere_radius_m / distance_m))
    return math.pi * radius_px * radius_px


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fov_deg", "width_px", "height_px", "distance_m", "sphere_radius_m"),
    [
        (45.0, 1280, 720, 1.0, 0.10),
        (45.0, 1280, 720, 2.0, 0.10),
        (30.0, 1280, 720, 1.5, 0.05),
        (60.0, 640, 360, 1.0, 0.10),
        (45.0, 1920, 1080, 0.5, 0.02),
        (45.0, 640, 360, 1.5, 0.10),
    ],
)
def test_pixel_count_of_a_large_sphere_matches_its_projected_disc(fov_deg, width_px, height_px, distance_m, sphere_radius_m):
    expected = expected_disc_area_px(fov_deg, height_px, distance_m, sphere_radius_m)
    assert expected > 400
    measured = pixel_size.measure(fov_deg, width_px, height_px, distance_m, sphere_radius_m)
    perimeter_px = 2.0 * math.sqrt(math.pi * expected)
    assert abs(measured - expected) <= 1.5 * perimeter_px + 0.01 * expected


@pytest.mark.integration
def test_field_of_view_is_vertical():
    wide = pixel_size.measure(45.0, 1280, 720, 1.0, 0.10)
    tall = pixel_size.measure(45.0, 720, 1280, 1.0, 0.10)
    assert tall == pytest.approx(wide * (1280 / 720) ** 2, rel=0.05)


@pytest.mark.integration
def test_pixel_count_falls_with_distance_and_with_field_of_view():
    counts = [pixel_size.measure(45.0, 1280, 720, distance_m, 0.05) for distance_m in (0.5, 1.0, 1.5, 2.0)]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == pytest.approx(16 * counts[3], rel=0.1)
    by_fov = [pixel_size.measure(fov_deg, 1280, 720, 1.0, 0.05) for fov_deg in (30.0, 45.0, 60.0)]
    assert by_fov == sorted(by_fov, reverse=True)


@pytest.mark.integration
def test_default_radius_is_the_mosquito_and_small_counts_are_plausible():
    close = pixel_size.measure(45.0, 1920, 1080, 0.5)
    assert close == pixel_size.measure(45.0, 1920, 1080, 0.5, 0.0015)
    expected = expected_disc_area_px(45.0, 1080, 0.5, 0.0015)
    assert 0.3 * expected <= close <= 3.0 * expected + 8
    assert type(close) is int


@pytest.mark.integration
def test_measure_is_repeatable():
    assert pixel_size.measure(45.0, 1280, 720, 1.5) == pixel_size.measure(45.0, 1280, 720, 1.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "arguments",
    [
        (0.0, 1280, 720, 1.0),
        (180.0, 1280, 720, 1.0),
        (45.0, 0, 720, 1.0),
        (45.0, 1280, 0, 1.0),
        (45.0, 1280, 720, 0.0),
        (45.0, 1280, 720, -1.0),
        (45.0, 1280, 720, 1.0, 0.0),
        (45.0, 1280, 720, 0.05, 0.10),
    ],
)
def test_measure_rejects_values_that_describe_no_scene(arguments):
    with pytest.raises(ValueError):
        pixel_size.measure(*arguments)


@pytest.mark.unit
def test_importing_the_module_runs_no_measurement(capsys):
    import importlib

    importlib.reload(pixel_size)
    assert capsys.readouterr().out == ""


@pytest.mark.integration
def test_a_large_sphere_covers_the_same_area_wherever_it_sits_within_a_pixel():
    centred = pixel_size.measure(45.0, 1280, 720, 1.0, 0.05)
    shifted = [pixel_size.measure(45.0, 1280, 720, 1.0, 0.05, offset_px=offset) for offset in ((0.5, 0.5), (0.25, 0.0), (0.0, 0.75))]
    perimeter_px = 2.0 * math.sqrt(math.pi * centred)
    assert all(abs(count - centred) <= perimeter_px for count in shifted)


@pytest.mark.integration
def test_an_offset_of_whole_pixels_moves_the_sphere_without_changing_its_count():
    centred = pixel_size.measure(45.0, 1280, 720, 1.5)
    assert pixel_size.measure(45.0, 1280, 720, 1.5, offset_px=(1.0, 0.0)) == centred
    assert pixel_size.measure(45.0, 1280, 720, 1.5, offset_px=(0.0, -3.0)) == centred
    assert pixel_size.measure(45.0, 1280, 720, 1.5, offset_px=(700.0, 0.0)) == 0


@pytest.mark.integration
def test_a_sphere_smaller_than_a_pixel_shows_fewer_pixels_at_a_pixel_centre_than_at_a_corner():
    corner = pixel_size.measure(45.0, 640, 360, 1.5)
    centre = pixel_size.measure(45.0, 640, 360, 1.5, offset_px=(0.5, 0.5))
    assert corner == 4
    assert centre < corner


@pytest.mark.integration
def test_a_higher_threshold_never_counts_more_pixels():
    counts = [pixel_size.measure(45.0, 1280, 720, 1.0, threshold=threshold) for threshold in (8, 64, 128, 254)]
    assert counts == sorted(counts, reverse=True)
    assert pixel_size.measure(45.0, 1280, 720, 1.0, threshold=8) == pixel_size.measure(45.0, 1280, 720, 1.0)
    assert pixel_size.measure(45.0, 1280, 720, 1.0, 0.05, threshold=254) > 0


@pytest.mark.integration
def test_measure_over_offsets_reports_the_spread_over_a_grid_of_positions():
    grid = 4
    counts = [
        pixel_size.measure(45.0, 1280, 720, 1.5, offset_px=(column / grid, row / grid))
        for row in range(grid)
        for column in range(grid)
    ]
    lowest, median, highest = pixel_size.measure_over_offsets(45.0, 1280, 720, 1.5, grid=grid)
    assert (lowest, highest) == (min(counts), max(counts))
    assert median == sorted(counts)[len(counts) // 2 - 1 : len(counts) // 2 + 1][0] / 2 + sorted(counts)[len(counts) // 2] / 2
    assert type(lowest) is int and type(highest) is int and type(median) is float
    assert lowest < highest


@pytest.mark.unit
@pytest.mark.parametrize("threshold", [-1, 255, 300])
def test_measure_rejects_a_threshold_outside_the_pixel_range(threshold):
    with pytest.raises(ValueError):
        pixel_size.measure(45.0, 1280, 720, 1.0, threshold=threshold)


@pytest.mark.unit
def test_measure_over_offsets_rejects_an_empty_grid():
    with pytest.raises(ValueError):
        pixel_size.measure_over_offsets(45.0, 1280, 720, 1.0, grid=0)
