<a href="https://raw.githubusercontent.com/ENHANCE-PET/LION/main/Images/LION.mp4"><img src="Images/LION-cover.jpg" width="100%" alt="DIGITX presents LION. Tumor segmentation for PET. Watch the 42-second film."></a>

**LION finds and outlines tumors in FDG and PSMA PET scans.** It runs on a **CPU**, an **NVIDIA GPU** (CUDA) or an **Apple silicon GPU** (MPS). Both models use PET alone.

[Install](#install-with-python) · [Docker](docs/usage.md#docker) · [Coding agents](docs/usage.md#coding-agents-and-tests) · [Models](docs/usage.md#models) · [Film · 42 s](https://raw.githubusercontent.com/ENHANCE-PET/LION/main/Images/LION.mp4) · [Python API](docs/usage.md#python-api) · [Upgrading](docs/usage.md#upgrading) · [Citations](#citations)

## Install with Python

**One scan is enough to get started.** Use [Python 3.12](https://www.python.org/downloads/) and a working copy of a PET scan. LION 1.1.0 supports Python 3.11–3.13. The first prediction downloads and verifies the selected model. [Check your NVIDIA driver](docs/usage.md#nvidia) before installing on a GPU server.

### macOS and Linux

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "lionz==1.1.0"
lionz --help
```

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "lionz==1.1.0"
.\.venv\Scripts\lionz.exe --help
```

Use `.\.venv\Scripts\lionz.exe` in place of `lionz` in the commands below.

</details>

The help screen confirms the installation. LION checks for CUDA, MPS and CPU in that order. [Usage telemetry is on by default. You can turn it off before your first run.](docs/usage.md#telemetry)

**Using a coding agent?** Follow the [installation and test checklist](docs/usage.md#coding-agents-and-tests) to verify a checkout without patient data.

### Run your first scan

Put one PET volume in its own case folder. Name the file `PT_scan.nii.gz` and choose the row for your tracer. Run the command from the folder containing `data`.

| Tracer | Example file | Command |
| --- | --- | --- |
| ¹⁸F-FDG | `data/fdg/case-20/PT_scan.nii.gz` | `lionz -d ./data/fdg -m fdg` |
| ⁶⁸Ga-PSMA or ¹⁸F-PSMA | `data/psma/case-20/PT_scan.nii.gz` | `lionz -d ./data/psma -m psma` |

For a batch, add one folder per case and keep each tracer in its own directory. [Starting with DICOM?](docs/usage.md#dicom)

### Check your first result

For a single scan, look for `Subjects queued: 1`. Open the new `lionz-<timestamp>` folder inside `case-20`.

- **Mask** · Load `segmentations/PT_scan_tumor_seg.nii.gz` over the original PET scan. An empty prediction is saved as `case-20_no_tumor_seg.nii.gz`.
- **Measurements** · Open `stats/case-20_metrics.csv` for predicted tumor volume in cm³ and mean PET intensity. Check the [intensity units](docs/usage.md#measurements) before interpreting the values.

Add `-g` to save a rotating preview alongside the mask. LION is for research use. Review predictions against the source images.

## Compare FDG and PSMA predictions

**One person. Two tracers.** The coral masks show where LION predicted tumor on each PET scan. The difference in predicted volume between FDG and PSMA does not measure progression.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="Images/paired.jpg">
  <img src="Images/paired.webp" width="100%" alt="Two PET projections of the same participant. Predicted volumes are 174.2 mL on FDG and 252.0 mL on PSMA.">
</picture>

[Still image](Images/paired.jpg) · [Scan credits and rendering notes](docs/film.md)

## Explore LION

| I want to… | Start here |
| --- | --- |
| Pick a tracer and prepare a batch | [Models and inputs](docs/usage.md#models) · [DICOM](docs/usage.md#dicom) |
| Use LION in a pipeline | [Python API](docs/usage.md#python-api) · [Command options](docs/usage.md#command-options) |
| Deploy or upgrade | [Docker](docs/usage.md#docker) · [Cache verified models](docs/usage.md#upgrading) · [Release notes](RELEASE_NOTES_1.1.0.md) |
| Organize scans with an agent | [LION MCP server](lion-mcp/README.md) |

## Citations

Please cite the paper and record the software version and tracer model you used.

| What you used | Reference |
| --- | --- |
| **LION** | Pires M, Gutschmayer S, Bergalla E et al. [Fully Automated Segmentation of [¹⁸F]FDG and [⁶⁸Ga]/[¹⁸F]PSMA PET/CT Images via Data-Centric Deep Learning](https://doi.org/10.2967/jnumed.126.272852). *Journal of Nuclear Medicine* **67**, 1843–1852 (2026). |
| **Software** | [LION 1.1.0](https://github.com/ENHANCE-PET/LION/releases/tag/lionz-v.1.1.0) · [Zenodo software archive](https://doi.org/10.5281/zenodo.8354899) |
| **nnU-Net** | Isensee F et al. [nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation](https://doi.org/10.1038/s41592-020-01008-z). *Nature Methods* **18**, 203–211 (2021). |

## Community

LION started with the [Quantitative Imaging and Medical Physics (QIMP) team](https://mpbmt.meduniwien.ac.at/en/about-us/research-groups/quantitative-imaging-and-medical-physics-team/) at the Medical University of Vienna. Today, [DIGITX](https://thedigitxlab.com/) at LMU Munich develops and maintains LION. The project is part of [ENHANCE.PET](https://enhance.pet/), an open-source initiative.

If a run needs attention, try the [FAQ](docs/usage.md#faq) or [open an issue](https://github.com/ENHANCE-PET/LION/issues). Please leave patient details out of public reports.

## Contributors

[Lalith Kumar Shiyam Sundar](https://github.com/LalithShiyam) · [Manuel Pires](https://github.com/mprires) · [Sebastian Gutschmayer](https://github.com/Keyn34) · [All contributors](https://github.com/ENHANCE-PET/LION/graphs/contributors)

---

Welcome to the pride. [Back to the first run](#install-with-python)
