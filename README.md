# Prioritising citizen-reported urban problems in Bern (Fuzzy logic + FCM)

Seminar of Urban Computing AS2026.

**Live app:** https://billbch.github.io/urban-problem-fcm-bern/ (runs in your browser; the first load takes ~30–60 s).

**Scientific report (PDF):** [paper/report.pdf](paper/report.pdf) · LaTeX source in `paper/`.

**Final presentation (PDF):** [slides/final_presentation.pdf](slides/final_presentation.pdf)

**Start here:** [REPORT.md](REPORT.md) explains the project, the method, the fixes and likely presentation questions.

| File | What it is |
|---|---|
| `fcm_model.py` | The model: linguistic input terms (triangular fuzzy numbers), weight elicitation (7-word scale, averaged over experts), FCM inference, explanation, sensitivity analysis |
| `context.py` | Spatial context: OpenStreetMap features around a location → suggested *Population exposure* (fuzzy Sugeno rules) |
| `expert_weights.csv` | Linguistic ratings of every causal link. **Add one column per expert**, then re-run |
| `app.py` | Interactive interface (Streamlit) |
| `index.html` | Runs `app.py` in the browser with stlite, so GitHub Pages can host the app |
| `Urban_Problem_Prioritization_FCM_v2.ipynb` | Report notebook: method, fix of v1, ranking, explanation, sensitivity |

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt            # app only
.venv/bin/pip install -r requirements-notebook.txt   # + notebook
.venv/bin/streamlit run app.py
```

Opens at http://localhost:8501.

## Adding experts

In `expert_weights.csv` add a column (e.g. `expert_lecturer`) and fill every row with one of:
`none, very_weak, weak, moderately_weak, medium, moderately_strong, strong, very_strong`.
The sign (+/−) is in the `sign` column. The app (tab ③) also accepts an uploaded CSV. Example with three experts (the team and two hypothetical experts):
[`examples/expert_weights_example.csv`](examples/expert_weights_example.csv).

## Notes

- Example reports are synthetic.
- Clicking the map updates *Population exposure* at once: inside Bern the app reads an offline copy of
  the OpenStreetMap features (`data/bern_osm.npz`, © OpenStreetMap contributors, ODbL). Refresh it with
  `.venv/bin/python tools/build_osm_cache.py`. Outside Bern it queries the public Overpass API, which is
  sometimes overloaded; then set the exposure by hand.
