# drawing: associative 2D engineering drawings

A `Drawing` shows a Part Studio, an assembly or a bare shape. Views and annotations *reference* the model, so
`update()` re-projects it and every dimension value, hole table and BOM follows the change.

```python
from drawing import Drawing

d = Drawing(studio, "Bearing plate", "A3", scale=1.0, title={"number": "NC-0001", "material": "6061-T6"})
top = d.view("top", at=(105, 195))                       # front/back/top/bottom/left/right/iso/dimetric/trimetric
front = d.project(top, "down")                           # aligned, third angle (projection="first" for first angle)
sec = d.section(top, "horizontal", label="A")            # or "vertical", or two points for an oblique cut
det = d.detail(top, center=(70, 30, 12), radius=7, scale=3)
iso = d.view("iso", at=(320, 110), scale=0.7)

d.dimension(top, {"face": "face:plate.side.L4"}, {"face": "face:plate.side.L2"}, "horizontal", offset=-10)
d.dimension(front, {"face": "face:plate.start"}, {"face": "face:plate.end"}, "vertical", tolerance="±0.05")
d.diameter(top, {"hole": 2}, tolerance="H7")
d.gdt(top, (150, 232), "position", "⌀0.1 (M)", ["A"], leader_to=(73, 30, 12))
d.datum(front, (60, 0, 0), "A", direction=(0, -1))
d.surface_finish(front, (66, 0, 12), 1.6, "machined")
d.hole_table(top, (250, 285))
d.bom(); d.balloons(iso)

studio.update("plate", {"depth": 20}); d.update()        # the 12 ±0.05 dimension now reads 20
d.save("plate.pdf")                                      # .svg .pdf .dxf .json (.dwg with the ODA File Converter)
```

- **Views**: exact hidden-line removal (OpenCascade HLR), visible / hidden / tangent edges, centre marks,
  projected views kept aligned with their parent, section views with hatching (one angle per cut body), circular
  detail views at their own scale, pictorial views.
- **References**: `{"face": selector}`, `{"edge": selector, "at": "mid" | "start" | "end" | "center"}`,
  `{"hole": n}`, `{"instance": id}`, a 3D point `[x, y, z]` or view coordinates `[u, v]`. Named references follow
  the model; raw 3D points do not. A reference that stops resolving is listed in `d.problems`, the rest of the sheet
  still draws.
- **Annotations**: linear / diameter / radius / angular dimensions with ± tolerances, limits or fit classes; all 14
  geometric characteristics in feature control frames with modifiers and datum references; datum feature symbols;
  ISO 1302 surface texture symbols; notes with leaders; hole tables (through, blind, counterbored, far side) with
  tags on the view; BOM tables and automatic balloons.
- **Output**: SVG, vector PDF, layered DXF. The definition is JSON (`to_dict` / `Drawing.load(path, model)`).

Not in: broken / auxiliary / offset-section views, ordinate and chain dimensions, weld symbols, multi-sheet drawings,
automatic dimension placement (positions are given by the caller).
