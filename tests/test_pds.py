from pathlib import Path

import pytest

from marsseg.pds import geometry_from_label, index_columns, label_paths, parse_odl

LABEL = (Path(__file__).parent / "data" / "pds_label_excerpt.LBL").read_text()


def test_parses_camera_model_from_real_label():
    g = geometry_from_label(LABEL)
    assert g.model_type == "CAHVOR" and g.model_frame == "ROVER_NAV_FRAME"
    assert g.C == (1.04574, 0.602262, -1.91038)
    assert g.A == (0.316425, 0.917148, 0.242278)
    assert g.H == (-997.134, 864.976, 121.358)
    assert g.V == (60.6617, 180.505, 1310.0)
    assert g.O == (0.316427, 0.917147, 0.242278) and g.R == (0.0, 0.000113963, 0.00639738)
    assert g.rover_quaternion == (0.203292, -0.0599566, 0.0638418, 0.975193)
    assert g.rover_reference_frame == "SITE_FRAME"
    assert (g.lines, g.line_samples, g.first_line, g.first_line_sample) == (1024, 1024, 1, 1)
    assert g.instrument_id == "NAV_LEFT_B"
    assert g.rover_instrument_elevation_deg == pytest.approx(-14.4588)
    assert g.site_instrument_elevation_deg == pytest.approx(-17.0364)


def test_multiline_tuples_and_comments():
    odl = parse_odl("/* c */\nGROUP = G\n  K = (1.0,\n       2.0)\nEND_GROUP = G\nEND\n")
    assert odl["G"]["K"] == "(1.0, 2.0)"


def test_round_trip_dict():
    from marsseg.pds import NavcamGeometry

    g = geometry_from_label(LABEL)
    assert NavcamGeometry.from_dict(g.to_dict()) == g


def test_index_columns_and_paths():
    lbl = (
        "  NAME = PATH_NAME\n  START_BYTE = 2\n  BYTES = 4\n"
        "  NAME = FILE_NAME\n  START_BYTE = 9\n  BYTES = 5\n"
        "  NAME = PRODUCT_ID\n  START_BYTE = 17\n  BYTES = 3\n"
    )
    cols = index_columns(lbl)
    row = '"D/S/","f.LBL","P1"'
    assert label_paths([row], cols) == {"P1": "D/S/f.LBL"}
