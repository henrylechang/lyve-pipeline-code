# LYVE quantification

Uses matched LYVE/brightfield TIFFs and a drawn boundary to measure vessel area,
TEASAR skeleton length and branching. Produces a PDF review and Excel table.

![Example skeleton](assets/example-skeleton.png)

The code is public. The trained model, example images and saved settings are in
the linked **private/** repository; running the supplied example requires access.

## 1. Install

Install **Python 3.12** and [ilastik 1.4.2](https://www.ilastik.org/download.html)
separately. Tested on macOS Apple Silicon.

With access to the private repository, clone both together:

```bash
git clone --recurse-submodules https://github.com/henrylechang/lyve-pipeline-code.git
cd lyve-pipeline-code
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If ilastik is not detected, set its application path:

```bash
export ILASTIK_EXE="/path/to/ilastik.app"
```

## 2. Prepare images

The private example is ready to run. For other data, set `input_dir` in
`config.json` and update `samples` in `private/analysis.json`.
Name pairs `sample_D14_LYVE.tiff` and `sample_D14_Brightfield.tiff` (or D7/D21).
TIFFs need the example's calibration/position metadata;
LYVE must be uint8 at **0.311962890625 µm/pixel**.

## 3. Run

```bash
source .venv/bin/activate
python run_pipeline.py
```

Draw or review each boundary, then click **Save & analyze**.
Open `Review.pdf` and `Measurements.xlsx` in `output_data/<run-name>/`.
