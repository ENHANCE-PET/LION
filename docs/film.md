[LION](../README.md) / Film

# One person. Two tracers.

[Watch the 42-second film](https://github.com/user-attachments/assets/70caf777-72e0-444d-8928-2e3c36769ffd) · [View the paired projections](../Images/paired.jpg)

The film follows one participant from [DEEP-PSMA](https://doi.org/10.5281/zenodo.15281784), case `train_0020`. Each scan was processed independently with its matching LION 1.1.0 model. The two scans illustrate differences in tracer uptake. Their predicted volumes cannot establish progression, treatment response or segmentation accuracy.

## How to read the film

| Time | What to look for |
| --- | --- |
| 0–5 s | The particle portrait is based on the original LION artwork. |
| 5–15 s | The FDG PET scan rotates into view. Watch the shoulders and central chest before the coral mask appears. |
| 15–24 s | The PSMA PET scan follows the same sequence. Bright uptake can also occur outside the predicted mask. |
| 24–30 s | The PET background dims to show the PSMA prediction and the total volume measured from its 3D mask. |
| 30–35 s | The projections appear side by side. Each uses its own display window. |
| 35–42 s | LION installation and DIGITX credits. |

The PET projection uses the maximum sampled value along each viewing ray. Each tracer has its own fixed intensity mapping for the entire scan. The PET-only view does not use mask values to set brightness or select regions. The camera moves from the full scan to the torso for detail.

Coral surfaces are projected separately from the binary masks. PET and mask can overlap on screen at different depths. The openings, lighting, camera moves and color treatment are specific to the film. The CLI’s `-g` option generates a separate rotating GIF.

## From mask to milliliters

Both scans were processed as PET NIfTI volumes with the published `lionz==1.1.0` package on Apple silicon using MPS. No extra intensity cutoff was applied. The model outputs, rather than dataset annotations, supplied the masks. The case was selected for illustration.

| Model | Input size in voxels | Mask voxels | Predicted volume |
| --- | --- | --- | --- |
| `fdg` | 192 × 192 × 299 | 6,493 | 174.2 mL |
| `psma` | 192 × 192 × 335 | 9,390 | 252.0 mL |

Both scans have a voxel spacing of approximately 2.8646 × 2.8646 × 3.27 mm. For FDG, 6,493 × 2.8646 × 2.8646 × 3.27 / 1,000 gives 174.2 mL. We verified that both masks contained only 0 and 1, matched their source scan geometry and reproduced the CLI’s CSV volumes using the full-precision spacing.

To repeat the example, obtain the data from the repository linked below and use the PET volumes for the indicated case. Put the FDG and PSMA volumes in the [example directory structure](usage.md#models) as `PT_scan.nii.gz` under their respective `case-20` folders. Use working copies and run each model separately.

```sh
lionz -d ./data/fdg -m fdg
lionz -d ./data/psma -m psma
```

Software dependencies, hardware and numeric precision can affect predictions. For a study, assess independent cases against an appropriate reference standard.

## Credits and reuse

PET data adapted from Price Jackson, Michael Hofman, James Patrick Buteau et al., [DEEP-PSMA](https://doi.org/10.5281/zenodo.15281784), Zenodo, under [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Changes include 3D projection, display windowing, camera rotation, cropping, LION prediction overlays and volume captions. These changes do not imply endorsement by the data creators.

The PET-derived content in `Images/LION.mp4`, `Images/paired.webp` and `Images/paired.jpg` carries the noncommercial reuse restriction. Retain the data credit and license when sharing. The [Apache 2.0 license](../LICENSE) applies to the LION source code.

[Back to the README](../README.md)
