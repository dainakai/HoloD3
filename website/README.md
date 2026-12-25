# Building the HoloD3 manual

From this directory, use Node 22 and run `npm ci --ignore-scripts` followed by `npm run build`. The output is in `dist/`. The [Pages workflow](../.github/workflows/pages.yml) deploys that directory when documentation changes on main. It does not need Python, trained weights, a GPU or a dataset download.

Edit the [Markdown sources](../docs/index.md) and [interactive report](../docs/benchmarks/particles/index.html) in the repository. Add new chapters to `sections` in `build.mjs`. The builder renders equations with KaTeX, indexes headings and text, checks internal links and copies only the named benchmark assets. The report still works directly from the checkout.

The opening figure uses the first reference hologram, the matching Center + phase minimum intensity projection and the measured detections assigned at 4 px. When replacing the study, copy `holo/reference/center-phase/run/_inputs/minip/0001.png` from the benchmark run into `reference-minip.png`. Keep the raw image and projection on the same pixel grid. The 50 px scale bar assumes 10 µm/px. Check the [reproduction guide](../benchmarks/particles/README.md) for details.

Source Sans 3 and Source Serif 4 are distributed under the SIL Open Font License. The build copies their licenses and the KaTeX license into the published fonts directory.
