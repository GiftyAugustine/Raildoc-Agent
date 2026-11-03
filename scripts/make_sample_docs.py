"""Generate SYNTHETIC sample railway documents for the demo and the tests.

Real railway standards (EN 13803, Ril 800.0110, ...) are copyrighted and can't
be shipped in a public repo, so this script writes realistic-looking but
FICTIONAL guidelines: two PDFs (with headings, body text and parameter tables)
and one HTML page. The values are plausible for illustration only and must
not be used for real design work.

    python scripts/make_sample_docs.py            # writes into data/samples/
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DISCLAIMER = (
    "SYNTHETIC SAMPLE DOCUMENT generated for a software demo. Values are illustrative only "
    "and are not taken from any real standard."
)

ALIGNMENT = [
    ("h", "1 Scope"),
    ("p", "This guideline defines the geometric design of the horizontal and vertical alignment of main-line "
          "standard-gauge track (1435 mm) for mixed passenger and freight traffic with design speeds up to 230 km/h."),
    ("p", DISCLAIMER),
    ("h", "2 Horizontal Alignment"),
    ("h", "2.1 Curve Radius"),
    ("p", "The horizontal curve radius shall be chosen as large as the terrain and cost allow. Small radii increase "
          "wheel and rail wear, noise and maintenance effort. The minimum radius depends on the design speed and "
          "follows from the permissible applied cant and cant deficiency."),
    ("h", "2.2 Cant and Cant Deficiency"),
    ("p", "Cant (superelevation) is the height difference between the outer and inner rail in a curve. The "
          "equilibrium cant for standard gauge is calculated as E = 11.8 V² / R, with V in km/h and R in m. "
          "Cant deficiency is the difference between equilibrium cant and applied cant. Passenger comfort and "
          "vehicle safety require both values to stay within the limits of Table 1."),
    ("t", [["Parameter", "Value", "Unit", "Condition"],
           ["Maximum applied cant", "160", "mm", "ballasted track"],
           ["Maximum applied cant", "170", "mm", "slab track"],
           ["Maximum cant deficiency", "130", "mm", "conventional passenger trains"],
           ["Maximum cant deficiency", "100", "mm", "freight trains"],
           ["Maximum cant excess", "110", "mm", "slow freight trains"],
           ["Minimum curve radius", "300", "m", "main line"]]),
    ("p", "Table 1 - Limits for cant, cant deficiency and radius."),
    ("pb", None),
    ("h", "2.3 Transition Curves"),
    ("p", "A transition curve (clothoid) shall connect straight track and circular curves whose radius is below "
          "10 000 m. Within the transition, cant is ramped linearly. The rate of change of cant shall not exceed "
          "the value in Table 2, so that the vertical acceleration of the wheel remains acceptable."),
    ("t", [["Parameter", "Value", "Unit", "Condition"],
           ["Maximum rate of change of cant", "55", "mm/s", "normal design"],
           ["Maximum cant gradient", "2.5", "mm/m", "ramp length"],
           ["Minimum transition length", "40", "m", "all speeds"]]),
    ("h", "3 Vertical Alignment"),
    ("h", "3.1 Gradients"),
    ("p", "Gradients govern the tractive effort of freight trains. On new main lines for mixed traffic the "
          "gradient shall be kept as low as possible. Steeper gradients are permitted on lines used only by "
          "passenger trains with distributed traction."),
    ("t", [["Parameter", "Value", "Unit", "Condition"],
           ["Maximum gradient", "12.5", "‰", "mixed traffic main line"],
           ["Maximum gradient", "40", "‰", "passenger-only high-speed line"],
           ["Maximum gradient in stations", "2.5", "‰", "platform tracks"]]),
    ("h", "3.2 Vertical Curves"),
    ("p", "Changes of gradient shall be rounded with a vertical curve. The minimum vertical curve radius is "
          "0.4 V² in metres for crests and sags, but not less than 2000 m."),
]

COMPONENTS = [
    ("h", "1 Introduction"),
    ("p", "This guideline specifies the standard components for ballasted main-line track and the "
          "selection of turnouts. " + DISCLAIMER),
    ("h", "2 Rails and Fastenings"),
    ("p", "The standard rail profile for main lines is 60E1 in steel grade R260. On curves with a radius "
          "below 700 m, head-hardened rails of grade R350HT should be installed to reduce side wear. "
          "Rails are continuously welded (CWR) using flash-butt or aluminothermic welding."),
    ("t", [["Parameter", "Value", "Unit", "Condition"],
           ["Rail profile mass", "60.21", "kg/m", "60E1"],
           ["Rail neutral temperature", "23", "°C", "CWR, central Europe"],
           ["Fastening toe load", "9", "kN", "per rail seat"]]),
    ("h", "3 Sleepers and Ballast"),
    ("p", "Pre-stressed concrete mono-block sleepers are standard. Timber sleepers are only used in turnouts "
          "and on steel bridges without ballast. Ballast shall be crushed hard rock, grading 31.5/63 mm."),
    ("t", [["Parameter", "Value", "Unit", "Condition"],
           ["Sleeper spacing", "600", "mm", "main line"],
           ["Sleeper spacing", "650", "mm", "secondary line"],
           ["Ballast depth under sleeper", "300", "mm", "main line"],
           ["Ballast shoulder width", "400", "mm", "CWR track"]]),
    ("pb", None),
    ("h", "4 Turnouts"),
    ("p", "Turnouts are designated by rail profile, radius of the diverging track and crossing angle, for "
          "example EW 60-500-1:12. The permissible speed on the diverging track depends on the radius."),
    ("t", [["Turnout type", "Diverging radius (m)", "Diverging speed (km/h)", "Crossing angle"],
           ["EW 60-300-1:9", "300", "50", "1:9"],
           ["EW 60-500-1:12", "500", "60", "1:12"],
           ["EW 60-1200-1:18.5", "1200", "100", "1:18.5"],
           ["EW 60-2500-1:26.5", "2500", "130", "1:26.5"]]),
    ("p", "Turnouts shall not be located in transition curves or vertical curves. A turnout with movable "
          "point frog is required for through speeds above 160 km/h."),
]

DRAINAGE_HTML = """<!doctype html>
<html><head><title>RTDG-03 Track Drainage and Earthworks</title>
<style>body{font-family:sans-serif}</style><script>console.log('ignored')</script></head>
<body>
<nav>Home | Guidelines | Contact</nav>
<main>
<h1>RTDG-03 Track Drainage and Earthworks</h1>
<p>""" + DISCLAIMER + """</p>
<h2>1 Purpose of drainage</h2>
<p>Water is the main cause of track geometry deterioration. Saturated subgrade loses bearing capacity,
which leads to mud pumping and rapid settlement. Track drainage shall therefore remove surface and ground
water from the track bed quickly and permanently.</p>
<h2>2 Formation and side ditches</h2>
<p>The formation layer shall have a cross fall towards the side ditch. Side ditches run parallel to the track
and must be inspected after heavy rainfall.</p>
<table>
<tr><th>Parameter</th><th>Value</th><th>Unit</th><th>Condition</th></tr>
<tr><td>Formation cross fall</td><td>5</td><td>%</td><td>all subgrades</td></tr>
<tr><td>Minimum ditch longitudinal gradient</td><td>2</td><td>&#8240;</td><td>open ditch</td></tr>
<tr><td>Minimum drainage pipe diameter</td><td>200</td><td>mm</td><td>track drain</td></tr>
<tr><td>Maximum inspection chamber spacing</td><td>50</td><td>m</td><td>piped drainage</td></tr>
</table>
<h2>3 Earthworks</h2>
<ul>
<li>Embankment slopes shall not be steeper than 1:1.5 without a stability assessment.</li>
<li>Cutting slopes in rock may be steeper if a geotechnical report confirms stability.</li>
<li>The frost protection layer thickness depends on the frost zone of the site.</li>
</ul>
</main>
<footer>(c) Demo railway authority</footer>
</body></html>
"""


def build_pdf(path: Path, title: str, content: list) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for kind, value in content:
        if kind == "h":
            style = styles["Heading2"] if value.count(".") == 0 else styles["Heading3"]
            story.append(Paragraph(value, style))
        elif kind == "p":
            story.append(Paragraph(value, styles["BodyText"]))
            story.append(Spacer(1, 6))
        elif kind == "t":
            table = Table(value, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]))
            story += [table, Spacer(1, 8)]
        elif kind == "pb":
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4, title=title).build(story)


def main(out_dir: str = "data/samples") -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "RTDG-01_Track_Alignment.pdf", out / "RTDG-02_Track_Components.pdf", out / "RTDG-03_Drainage.html"]
    build_pdf(files[0], "RTDG-01 Track Alignment Design Guideline", ALIGNMENT)
    build_pdf(files[1], "RTDG-02 Track Components and Turnouts", COMPONENTS)
    files[2].write_text(DRAINAGE_HTML, encoding="utf-8")
    return files


if __name__ == "__main__":
    for f in main(*sys.argv[1:]):
        print("wrote", f)
