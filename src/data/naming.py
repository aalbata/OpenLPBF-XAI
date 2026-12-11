"""Filename conventions of the Zenodo LPBF dataset (record 14996806).

Two modalities, three build jobs. The job identifier is the leading token
(machine serial + job start datetime), e.g. ``SI383820240318120348``.

Powder bed (PB), EOSTATE PowderBed export::

    <job>_<counter5>_<YYYYMMDD>T<HHMMSS>[.ffffff].jpg
    SI383820211201123521_00009_20211201T125928.564000.jpg

``counter`` is a per-job layer/exposure counter. Two files in the corpus
omit the fractional seconds, so the fraction is optional.

Optical tomography (OT), EOSTATE Exposure OT export::

    <job>_<counter>_<zint3>_<zfrac3>_Int_32F.jpg
    SI383820211201123521_1000_039_400_Int_32F.jpg

``z`` is the build height in mm (here 39.400). The same stems are used for
the LabelImg XML annotation files with extension ``.xml``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

PB_RE = re.compile(
    r"^(?P<job>SI\d+)_(?P<counter>\d+)_(?P<ts>\d{8}T\d{6})(?:\.(?P<frac>\d+))?\.(?P<ext>jpg|xml)$"
)
OT_RE = re.compile(
    r"^(?P<job>SI\d+)_(?P<counter>\d+)_(?P<zint>\d{3})_(?P<zfrac>\d{3})_Int_32F\.(?P<ext>jpg|xml)$"
)


@dataclass(frozen=True)
class PBName:
    job: str
    counter: int
    timestamp: float  # POSIX seconds, filename time read as UTC
    stem: str


@dataclass(frozen=True)
class OTName:
    job: str
    counter: int
    z_mm: float
    stem: str


def parse_pb(filename: str) -> Optional[PBName]:
    m = PB_RE.match(filename)
    if not m:
        return None
    # read as UTC so the value does not depend on the local time zone
    t = (datetime.strptime(m.group("ts"), "%Y%m%dT%H%M%S")
         .replace(tzinfo=timezone.utc).timestamp())
    if m.group("frac"):
        t += float("0." + m.group("frac"))
    stem = filename.rsplit(".", 1)[0]
    return PBName(m.group("job"), int(m.group("counter")), t, stem)


def parse_ot(filename: str) -> Optional[OTName]:
    m = OT_RE.match(filename)
    if not m:
        return None
    z = int(m.group("zint")) + int(m.group("zfrac")) / 1000.0
    stem = filename.rsplit(".", 1)[0]
    return OTName(m.group("job"), int(m.group("counter")), z, stem)
