"""Read MSL NAVCAM camera models and rover attitude from NASA PDS (PDS3/ODL) labels.

Facts this relies on (MSLNAV_0XXX/DOCUMENT: GEOMETRIC_CM.TXT and MSL_COORDINATE_FRAMES.PDF):
  * GEOMETRIC_CAMERA_MODEL_PARMS holds a CAHVOR model, here in ROVER_NAV_FRAME.
  * ROVER_NAV_FRAME (RNAV): +x forward, +y starboard, +z down (chassis nadir); origin "on the nominal (flat)
    surface of Mars, beneath the rover, centered on the turn-in-place axis".
  * Image coordinates: (0, 0) is the middle of the upper-left pixel, x to the right, y down.
  * ROVER_COORD_SYSTEM_PARMS.ORIGIN_ROTATION_QUATERNION is the RNAV attitude relative to the SITE frame
    (x north, y east, z nadir), scalar first.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

INDEX_URL = "https://planetarydata.jpl.nasa.gov/img/data/msl/MSLNAV_0XXX/INDEX/INDEX.TAB"
INDEX_LBL_URL = "https://planetarydata.jpl.nasa.gov/img/data/msl/MSLNAV_0XXX/INDEX/INDEX.LBL"
DATA_URL = "https://planetarydata.jpl.nasa.gov/img/data/msl/MSLNAV_0XXX/"

_ASSIGN = re.compile(r"^\s*([A-Z0-9_:^]+)\s*=\s*(.*)$")


def parse_odl(text: str) -> dict:
    """Minimal PDS3 ODL reader: returns {"GROUP_OR_OBJECT_NAME": {key: raw_value}, "": {top-level keys}}.

    Values spanning several lines (parenthesised tuples) are joined. Comments are dropped.
    Repeated groups keep the last occurrence. Raw values are strings; see the typed helpers below.
    """
    out: dict[str, dict[str, str]] = {"": {}}
    stack: list[str] = []
    lines = iter(re.sub(r"/\*.*?\*/", "", text, flags=re.S).splitlines())
    for line in lines:
        m = _ASSIGN.match(line)
        if not m:
            if line.strip() == "END":
                break
            continue
        key, value = m.group(1), m.group(2).strip()
        while value.count("(") > value.count(")"):  # multi-line tuple
            value += " " + next(lines).strip()
        if key in ("GROUP", "OBJECT"):
            stack.append(value)
            out.setdefault(value, {})
        elif key in ("END_GROUP", "END_OBJECT"):
            if stack:
                stack.pop()
        else:
            out[stack[-1] if stack else ""][key] = value
    return out


def _floats(v: str) -> tuple[float, ...]:
    return tuple(float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", v))


def _str(v: str) -> str:
    return v.strip().strip('"')


@dataclass(frozen=True)
class NavcamGeometry:
    """Everything M2 needs from one label."""

    product_id: str
    instrument_id: str
    lines: int
    line_samples: int
    first_line: int
    first_line_sample: int
    model_type: str  # CAHVOR (expected), CAHV or CAHVORE
    model_frame: str  # reference frame of the camera model, e.g. ROVER_NAV_FRAME
    C: tuple[float, float, float]
    A: tuple[float, float, float]
    H: tuple[float, float, float]
    V: tuple[float, float, float]
    O: tuple[float, float, float] | None
    R: tuple[float, float, float] | None
    rover_quaternion: tuple[float, float, float, float] | None  # RNAV attitude in SITE, scalar first
    rover_reference_frame: str | None
    rover_instrument_elevation_deg: float | None  # derived pointing, used as a cross-check
    site_instrument_elevation_deg: float | None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> NavcamGeometry:
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})


def geometry_from_label(text: str) -> NavcamGeometry:
    odl = parse_odl(text)
    top, cam, img = odl[""], odl.get("GEOMETRIC_CAMERA_MODEL_PARMS"), odl.get("IMAGE", {})
    if not cam:
        raise ValueError("label has no GEOMETRIC_CAMERA_MODEL_PARMS group")
    model = _str(cam["MODEL_TYPE"])
    comps = [_floats(cam[f"MODEL_COMPONENT_{i}"]) for i in range(1, 7) if f"MODEL_COMPONENT_{i}" in cam]
    rover = odl.get("ROVER_COORD_SYSTEM_PARMS", {})
    rd, sd = odl.get("ROVER_DERIVED_GEOMETRY_PARMS", {}), odl.get("SITE_DERIVED_GEOMETRY_PARMS", {})

    def elev(g: dict) -> float | None:  # may be "UNK" in some labels
        v = _floats(g.get("INSTRUMENT_ELEVATION", ""))
        return v[0] if v else None

    return NavcamGeometry(
        product_id=_str(top.get("PRODUCT_ID", "")),
        instrument_id=_str(top.get("INSTRUMENT_ID", "")),
        lines=int(img.get("LINES", 0)),
        line_samples=int(img.get("LINE_SAMPLES", 0)),
        first_line=int(img.get("FIRST_LINE", 1)),
        first_line_sample=int(img.get("FIRST_LINE_SAMPLE", 1)),
        model_type=model,
        model_frame=_str(cam.get("REFERENCE_COORD_SYSTEM_NAME", "")),
        C=comps[0],
        A=comps[1],
        H=comps[2],
        V=comps[3],
        O=comps[4] if model.startswith("CAHVOR") else None,
        R=comps[5] if model.startswith("CAHVOR") else None,
        rover_quaternion=_floats(rover["ORIGIN_ROTATION_QUATERNION"])
        if "ORIGIN_ROTATION_QUATERNION" in rover
        else None,
        rover_reference_frame=_str(rover["REFERENCE_COORD_SYSTEM_NAME"])
        if "REFERENCE_COORD_SYSTEM_NAME" in rover
        else None,
        rover_instrument_elevation_deg=elev(rd),
        site_instrument_elevation_deg=elev(sd),
    )


def index_columns(index_lbl_text: str) -> dict[str, tuple[int, int]]:
    """Byte ranges (0-based, end-exclusive) of each column of the fixed-width INDEX.TAB."""
    names = re.findall(r"^\s*NAME\s*=\s*(\w+)", index_lbl_text, re.M)
    starts = re.findall(r"^\s*START_BYTE\s*=\s*(\d+)", index_lbl_text, re.M)
    sizes = re.findall(r"^\s*BYTES\s*=\s*(\d+)", index_lbl_text, re.M)
    if not (len(names) == len(starts) == len(sizes)):
        raise ValueError("could not parse INDEX.LBL column definitions")
    return {n: (int(s) - 1, int(s) - 1 + int(b)) for n, s, b in zip(names, starts, sizes, strict=True)}


def label_paths(index_rows: list[str], columns: dict[str, tuple[int, int]]) -> dict[str, str]:
    """{product_id: relative label path} from INDEX.TAB rows."""
    get = lambda r, n: r[columns[n][0] : columns[n][1]].strip().strip('"').strip()
    return {get(r, "PRODUCT_ID"): get(r, "PATH_NAME") + get(r, "FILE_NAME") for r in index_rows}


def load_cameras(path: str | Path) -> dict[str, NavcamGeometry]:
    import json

    return {k: NavcamGeometry.from_dict(v) for k, v in json.loads(Path(path).read_text()).items()}
