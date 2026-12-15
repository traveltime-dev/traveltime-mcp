import h3

from traveltime_mcp.core.geo import cells_bounds, partition_bands


def test_partition_bands_disjoint_doughnuts():
    cells = {"a": 300, "b": 1200, "c": 1201, "d": 2400}
    bands = partition_bands(cells, [20, 40])
    assert [b.label for b in bands] == ["0–20 min", "20–40 min"]
    assert bands[0].lower_minutes == 0 and bands[0].upper_minutes == 20
    assert set(bands[0].cells) == {"a", "b"}  # <= 1200s
    assert set(bands[1].cells) == {"c", "d"}  # 1200 < s <= 2400
    # every cell lands in exactly one band
    assert sum(len(b.cells) for b in bands) == len(cells)


def test_partition_bands_over_max_goes_to_last_band():
    bands = partition_bands({"x": 9999}, [10])
    assert set(bands[0].cells) == {"x"}


def test_partition_bands_rejects_unsorted():
    import pytest

    with pytest.raises(ValueError):
        partition_bands({"a": 1}, [40, 20])


def test_cells_bounds():
    cell = h3.latlng_to_cell(51.5, -0.1, 9)
    w, s, e, n = cells_bounds([cell])
    assert w <= e and s <= n
    assert -0.2 < w < 0.0 and 51.4 < s < 51.6
    assert cells_bounds([]) is None
