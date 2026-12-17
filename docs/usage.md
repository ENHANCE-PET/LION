[LION](../README.md) / Guide

# Running LION

Start with the [first scan](../README.md#install-with-python). This guide covers version 1.1.0.

[Models](#models) · [DICOM](#dicom) · [CLI](#command-options) · [Python](#python-api) · [Docker](#docker) · [Upgrading](#upgrading) · [Tests](#coding-agents-and-tests) · [FAQ](#faq)

## Models

The CLI applies the selected model to every eligible case under `-d`. Split mixed collections by tracer before running LION. Use one scan per case folder, including separate folders for different visits.

| Select | PET input | Output |
| --- | --- | --- |
| `-m fdg` | ¹⁸F-FDG | Binary tumor mask |
| `-m psma` | ⁶⁸Ga- or ¹⁸F-labeled PSMA tracer | Binary tumor mask |

For NIfTI, start the filename with `PT_` or `PT-` and use `.nii` or `.nii.gz`. Both models run without CT. LION writes to the case directory, so use a writable working copy.

```text
data/
├── fdg/
│   ├── case-20/PT_scan.nii.gz
│   └── case-21/PT_scan.nii.gz
└── psma/
    └── case-20/PT_scan.nii.gz
```

```sh
lionz -d ./data/fdg -m fdg
lionz -d ./data/psma -m psma
```

## DICOM

Keep one reconstructed PET series in a subfolder, for example `data/fdg/case-20/series/`. Put the DICOM instances directly in `series`. Run `lionz -d ./data/fdg -m fdg`. LION reads modality tags, converts the series to NIfTI and checks the resulting case folder. You still select the tracer.

Start with one case. Check the generated PET volume, orientation and units before scaling to a cohort. Conversion can depend on vendor-specific metadata, dose, timing, patient weight and scaling fields. Keep originals separate from outputs. If you already have a converted PET volume, use just that file for the case.

## Command options

| Task | Example |
| --- | --- |
| View all options | `lionz --help` |
| Download and verify both models | `lionz --model-download fdg,psma` |
| Save a rotating maximum-intensity projection (MIP) as a GIF | `lionz -d ./data/fdg -m fdg -g` |
| Run two cases concurrently if memory permits | `lionz -d ./data/psma -m psma -p 2` |
| Apply a lower intensity cutoff after prediction | `lionz -d ./data/fdg -m fdg -t 2.5` |

The last example retains predicted voxels at or above 2.5 in the input image’s units. Only interpret that number as SUV on SUV-calibrated data. The cutoff changes both the mask and the measurements. Omit `-t` for the default prediction.

## Measurements

Each CLI run creates a timestamped folder under each processed case. For `case-20/PT_scan.nii.gz`, check these files.

| File inside the run folder | What to expect |
| --- | --- |
| `segmentations/PT_scan_tumor_seg.nii.gz` | Binary mask on the input grid. Label 1 is the predicted tumor class and 0 is background. |
| `segmentations/case-20_no_tumor_seg.nii.gz` | Alternate filename for an empty mask. Both CSV values are zero in this case. |
| `stats/case-20_metrics.csv` | Total predicted volume and mean PET intensity across all foreground voxels. |
| `segmentations/case-20_rotational_mip.gif` | Optional preview from `-g`. |

**Check the units.** LION multiplies the number of foreground voxels by the voxel volume in mm³ and divides by 1,000 to get cm³ (mL). The 1.1.0 CSV labels intensity as `Bq/ml` even when the PET volume is in other units. The mean is calculated from the values in the PET image used for inference. Check calibration and any conversion before comparing scans.

## Python API

Save this as `segment.py` and run `python segment.py` after installation. Set the device to `"cpu"`, `"cuda"` or `"mps"` to match your machine. Keep the main guard for multiprocessing. This example uses Apple silicon.

```python
from pathlib import Path
import lionz

if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    mask = lionz.lion(
        "data/fdg/case-20/PT_scan.nii.gz",
        "fdg",
        output_dir="results",
        accelerator="mps",
    )
    print(mask)
```

A path string returns the saved mask path. A `SimpleITK.Image` returns an image. Passing `(array, spacing)` returns a NumPy array, with array axes in `(z, y, x)` order and spacing in `(x, y, z)` millimeters. Prefer an image or path if you need to preserve orientation and origin. For the metrics CSV and GIF, use the CLI.

## NVIDIA

The locked Linux and Windows environment uses PyTorch’s CUDA 12.6 packages. A plain pip install on Linux may select a different CUDA runtime. Consult the [release notes](../RELEASE_NOTES_1.1.0.md), [NVIDIA driver table](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html) and [PyTorch packages](https://pytorch.org/get-started/previous-versions/) for your driver and platform.

To select the CUDA 12.6 build explicitly in a fresh, activated environment, run these two commands in order.

```sh
python -m pip install "torch==2.13.0" "torchvision==0.28.0" --index-url https://download.pytorch.org/whl/cu126
python -m pip install "lionz==1.1.0"
```

Check the installed runtime and whether PyTorch can see your GPU.

```sh
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## Docker

Build a local Linux amd64 image from the [1.1.0 release](https://github.com/ENHANCE-PET/LION/releases/tag/lionz-v.1.1.0) to pin the software version independently of the registry’s `latest` tag. Start in a directory containing `data/fdg` and use a fresh destination for the clone.

```sh
git clone --branch lionz-v.1.1.0 --depth 1 https://github.com/ENHANCE-PET/LION.git LION-1.1.0
docker build --platform linux/amd64 -t lionz-local:1.1.0 ./LION-1.1.0
docker run --rm --platform linux/amd64 lionz-local:1.1.0 --help
```

On Linux with NVIDIA Container Toolkit, mount your data read-write for results. The named volume keeps verified models across runs.

```sh
docker run --rm --platform linux/amd64 --gpus all --shm-size=2g \
  -v "$PWD/data/fdg:/data" \
  -v lionz-models:/usr/local/models \
  -e LIONZ_TELEMETRY=0 \
  lionz-local:1.1.0 -d /data -m fdg
```

For CPU execution, omit `--gpus all`. For Apple silicon GPU acceleration, use the native Python installation. Check the runtime on your target machine before processing a batch.

### Apptainer

On Linux amd64, transfer an image built above to an Apptainer environment using a Docker archive. Run the first command on the Docker host. Run the remaining commands where Apptainer and your data are available.

```sh
docker save -o lionz-1.1.0.tar lionz-local:1.1.0
apptainer build lionz-1.1.0.sif docker-archive://lionz-1.1.0.tar
mkdir -p ./model-cache
apptainer exec --nv --bind "$PWD/data/fdg:/data" \
  --bind "$PWD/model-cache:/usr/local/models" \
  lionz-1.1.0.sif lionz -d /data -m fdg
```

## Upgrading

LION 1.1.0 keeps the 1.0.7 model URLs and verifies downloads with SHA-256. A legacy cache that only records the source URL needs a one-time refresh. Allow writes and network access during that run, then reuse the verified cache. The default cache lives under `models/nnunet_trained_models` in the environment. The Docker parent volume is `/usr/local/models`.

To choose a different cache, set `LIONZ_MODELS_DIRECTORY` for the download and all later runs. Keep the directory outside the input folders.

```sh
export LIONZ_MODELS_DIRECTORY="$HOME/.cache/lionz"
lionz --model-download fdg,psma
```

## Telemetry

LION sends usage statistics by default. The payload includes the software version, tracer model, platform, device, number of subjects and run status. To opt out, set the variable before starting the CLI or Python process.

| Environment | Command |
| --- | --- |
| macOS or Linux | `export LIONZ_TELEMETRY=0` |
| PowerShell | `$env:LIONZ_TELEMETRY = "0"` |
| Docker | `-e LIONZ_TELEMETRY=0` |

## Coding agents and tests

From a clean checkout with [uv](https://docs.astral.sh/uv/) installed, run the locked checks. These steps require no patient images or model weights.

```sh
export LIONZ_TELEMETRY=0
uv sync --locked --python 3.12
uv run --locked lionz --help
uv run --locked pytest -q
```

For an inference check, use a fresh copy of an authorized PET case, choose the matching tracer, then verify the queued case count, new mask geometry and CSV. Compare the foreground voxel count times voxel volume with the reported volume. The [film notes](film.md) provide one worked example. Passing unit tests alone does not establish segmentation accuracy.

The optional [MCP server](../lion-mcp/README.md) helps organize and validate input folders. Review the proposed changes before applying a plan.

## FAQ

**No cases queued?** Point `-d` at the folder containing the case folders. Check each case has exactly one PET file with a supported prefix and extension. Check the converted filenames after DICOM import.

**Running out of memory?** Try one case without `-p`. Check available RAM and GPU memory before increasing concurrency.

**Download failed?** Check network access, free disk space and cache write permissions. Retry with `lionz --model-download fdg` or `lionz --model-download psma`. Keep checksum verification enabled.

**Need more help?** [Open an issue](https://github.com/ENHANCE-PET/LION/issues) with your LION and Python versions, operating system, device and a de-identified error message.
