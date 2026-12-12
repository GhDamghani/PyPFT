<h1 align="center">PyPFT</h1>

<p align="center"><b>The polar Fourier transform for Python: images and k-space sampled in polar coordinates, transformed without regridding.</b></p>

<p align="center">
  <a href="https://github.com/GhDamghani/PyPFT/actions/workflows/ci.yml"><img alt="Quality gate" src="https://github.com/GhDamghani/PyPFT/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/GhDamghani/PyPFT/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/GhDamghani/PyPFT/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://pypft.readthedocs.io"><img alt="Documentation" src="https://readthedocs.org/projects/pypft/badge/?version=latest"></a>
  <a href="https://pypi.org/project/pypft/"><img alt="PyPI" src="https://img.shields.io/pypi/v/pypft"></a>
  <a href="https://pypi.org/project/pypft/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/pypft"></a>
  <a href="https://github.com/GhDamghani/PyPFT/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-blue"></a>
  <a href="https://github.com/psf/black"><img alt="Code style: black" src="https://img.shields.io/badge/code%20style-black-000000"></a>
  <a href="https://peps.python.org/pep-0561/"><img alt="Typed" src="https://img.shields.io/badge/typing-typed-2a6db2"></a>
</p>

<p align="center">
  <img alt="Measured radial cardiac k-space next to the image PyPFT reconstructs from it" src="https://raw.githubusercontent.com/GhDamghani/PyPFT/main/docs/_static/readme/cardiac.png" width="720">
</p>

Radial MRI, polar imaging and anything with circular symmetry produce data on spokes, not on a Cartesian grid. The usual answer is to regrid onto Cartesian pixels and run an FFT. PyPFT instead computes the **polar Fourier transform** directly: an angular FFT, one radial transform per angular harmonic, and an inverse angular FFT. The radial step is what a **method** discretizes, and PyPFT ships its methods as peers behind one plan interface, with no default.

## Which method

| Method                                   | Input it expects                                         | Invertible                                            | Against the continuous transform                                   | Typical use                                                         |
| ---------------------------------------- | -------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------- |
| **Bessel-zero** (`pypft.BesselZeroPlan`) | Samples on its own order-dependent Bessel-zero grid      | Exactly, on its grid                                  | Reproduces Yao & Baddour's published errors (−63.8 dB at 383 × 15) | The discrete transform and its operational rules; on-grid synthesis |
| **Prolate** (`pypft.ProlatePlan`)        | Uniform polar samples, such as measured radial k-space   | Exactly on the data's own span                        | 4.5e-14 on 40 × 128 Gaussian k-space (the Bessel-zero grid: 0.78)  | Reconstructing measured radial k-space                              |
| **NUFFT** (`pypft.NufftPlan`)            | k-space samples on any trajectory, golden angle included | No: a quadrature (DC-NUDFT) or a pixel fit (LS-NUDFT) | 1.1e-2 (DC-NUDFT) and 9.2e-7 (LS-NUDFT) on the same Gaussian       | Reconstructing a pixel image from any trajectory; no support prior  |

The Bessel-zero method follows Baddour's discrete Hankel transform and Yao & Baddour's discrete polar Fourier transform. The prolate method expands k-space in the prolate functions of the disk, the functions best concentrated inside an object of radius $R$; it reconstructs the cardiac image above from the measured spokes as they are, with a round-trip closure of 0.095. The NUFFT method is the reference point both are measured against: the density-compensated and least-squares non-uniform DFTs behind gridding and iterative reconstruction, on a pixel grid, from samples anywhere (`pip install "pypft[nufft]"`).

## Why PyPFT

- **A discrete Hankel transform for Python.** The DHT is the part no other Python package provides: Baddour's transform of any non-negative order, usable on its own, with a choice of implementations; the PFT handles negative harmonics through an exact sign identity.
- **Checked against the papers.** The forward and inverse transforms reproduce Yao & Baddour's published error figures to the paper's own precision, and a from-scratch kernel oracle certifies the fast pipeline matrix by matrix.
- **Peer methods.** Every method is a plan with the same `kspace_from_image`/`image_from_kspace` calls and sample layouts, so code written against one runs on another.
- **Measured data in.** Radial k-space lines are converted into PyPFT's polar layout, one sample or a batch of coils; the image above is reconstructed from a public cardiac dataset.
- **Built for use.** Batches of samples, a typed API (`py.typed`), validated inputs with clear errors, and executed tutorial notebooks in a shared series and one series per method.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/GhDamghani/PyPFT/main/docs/_static/readme/pipeline_dark.svg">
    <img alt="The PFT chain: image, spatial harmonics, frequency harmonics, k-space, joined by an angular FFT, a per-harmonic Hankel transform and an inverse angular FFT" src="https://raw.githubusercontent.com/GhDamghani/PyPFT/main/docs/_static/readme/pipeline_light.svg" width="760">
  </picture>
</p>

Each step of the Bessel-zero method can be called on its own, and typed signal objects walk its chain one legal step at a time. Here a maze is carried through all four domains:

<p align="center">
  <img alt="A circular maze traced through the four domains of the polar Fourier transform" src="https://raw.githubusercontent.com/GhDamghani/PyPFT/main/docs/_static/readme/maze_pipeline.png" width="760">
</p>

## Installation

```bash
pip install pypft
```

PyPFT is on [PyPI](https://pypi.org/project/PyPFT/) and supports CPython 3.12, 3.13 and 3.14 on Windows, macOS and Linux. The Bessel-zero and prolate methods need nothing more; the NUFFT method needs the `nufft` extra, and GPU arrays one of the extras below:

```bash
pip install "pypft[nufft]"
```

| extra                                      | adds                                               |
| ------------------------------------------ | -------------------------------------------------- |
| `nufft`                                    | `finufft`, the NUFFT method's CPU strategy         |
| `cuda12`, `cuda13`, `rocm`, `torch`, `gpu` | an array library for GPU arrays (see "GPU arrays") |

## GPU arrays

Applying a plan is written against the [array API](https://data-apis.org/array-api/): the prolate method's default apply strategy (`STACKED`) and the Bessel-zero method's default radial step (`STACKED_KERNEL`) run on a CuPy or PyTorch array in that library, on that array's own device, and return an array of the same kind; so does the NUFFT method with `NufftImplementation.CUFINUFFT` (`cuda12` only, which also installs `cufinufft`). Pick the extra for your hardware; each installs the array library too:

| extra    | array library   | installs on                                                              |
| -------- | --------------- | ------------------------------------------------------------------------ |
| `cuda12` | `cupy-cuda12x`  | Linux, Windows; NVIDIA GPU, CUDA 12 driver                               |
| `cuda13` | `cupy-cuda13x`  | Linux, Windows; NVIDIA GPU, CUDA 13 driver                               |
| `rocm`   | `cupy-rocm-7-0` | Linux, CPython 3.13+; AMD GPU, ROCm 7.0; experimental, untested on a GPU |
| `torch`  | `torch`         | Linux, Windows, macOS; PyPI's build (CUDA on Linux, CPU elsewhere)       |
| `gpu`    | none            | anywhere; bring your own array library (e.g. PyTorch from its own index) |

```bash
pip install "pypft[cuda12]"
```

PyPI's PyTorch wheels for Windows and macOS have no CUDA; for a CUDA PyTorch there, install it from [pytorch.org](https://pytorch.org/get-started/locally/) and add `pypft[gpu]`. Apple's MPS device has no `float64`, which the plans need.

Plans are still built on the CPU in `float64` NumPy and copied to the device once per plan and device. GPU results match NumPy to rounding error. The prolate method's `closure` and `evaluate_*`, the Bessel-zero method's full plan calls (its angular DFT), its domain chain and its `HARMONIC_LOOP` implementation stay NumPy only.

## Performance

Timings of every strategy (DHT, angular DFT, Bessel-zero PFT, prolate build and apply, NUFFT, and CuPy/PyTorch on the GPU), with the machine and library versions they were measured on, are in [`docs/performance.rst`](https://github.com/GhDamghani/PyPFT/blob/main/docs/performance.rst) ([rendered in the documentation](https://pypft.readthedocs.io/en/latest/performance.html)). Regenerate them with `benchmarks/run_*_benchmarks.py`.

## Quickstart

The Bessel-zero method:

```python
import numpy as np
import pypft

# The transform's own polar sampling grid
grid = pypft.BesselZeroGrid(n_radial=383, n_angular=15, R=40.0)

# A Gaussian sampled on that grid, in PyPFT's (radial, angular) layout
f = np.exp(-(grid.r.T**2))

# Forward and inverse polar Fourier transform
F = pypft.BesselZeroPlan(grid=grid).kspace_from_image(values=f)
f_reconstructed = pypft.BesselZeroPlan(grid=grid).image_from_kspace(values=F)

# Show the spectrum as a disk
spectrum = pypft.PolarFrequencyAngularSignal(values=F, grid=grid)
pypft.render_signal(signal=spectrum, height=256, width=256)
```

The prolate method, on uniform polar k-space:

```python
import numpy as np
import pypft

# 64 rings by 128 spokes of a Gaussian's k-space, out to 8 radians per unit
layout = pypft.UniformPolarGrid(n_radial=64, n_angular=128, radius=8.0)
F = 2 * np.pi * np.exp(-(layout.radii**2) / 2) + 0j

# A plan for an object within R = 9, then the image on the plan's image grid
plan = pypft.ProlatePlan(
    kspace_layout=layout, object_radius=9.0, epsilon=1e-6, n_max=63
)
f = plan.image_from_kspace(values=F)
```

The NUFFT method, on the same samples, to a pixel image (needs the `nufft` extra):

```python
# 120 by 120 pixels of 0.1 units, the density-compensated inverse
image_grid = pypft.PixelGrid(height=120, width=120, pixel_size=0.1)
plan = pypft.NufftPlan(kspace_layout=layout, image_grid=image_grid)
f = plan.image_from_kspace(values=F)
```

For measured radial k-space, `ProlatePlan.from_kspace(kspace, object_radius=..., epsilon=1e-3)` builds the plan on a `pypft.acquisition.RadialKSpace`.

## What's inside

| Module                                | What it does                                                      | Tutorial                                     |
| ------------------------------------- | ----------------------------------------------------------------- | -------------------------------------------- |
| `pypft.cartesian_to_polar`            | Images onto a uniform polar grid and back                         | `01_polar_images_and_grids`                  |
| `pypft.dft`                           | The centered angular DFT every method starts with                 | `02_angular_harmonics`                       |
| `pypft.acquisition`                   | Radial k-space lines into the polar layout                        | `03_experimental_data`                       |
| `plot_polar`, `render_cartesian`      | Figures of any polar array, single samples or batches             | `04_batches_and_plotting`                    |
| `pypft.BesselZeroGrid`                | The Bessel-zero method's grid, with adequacy warnings             | `bz_01_sampling_grid`                        |
| `pypft.dht`                           | The discrete Hankel transform                                     | `bz_02_discrete_hankel_transform`            |
| `PolarDomain`, signal classes, traces | Typed signals that move along the chain                           | `bz_03_domains`                              |
| `pypft.BesselZeroPlan`                | The exact discrete PFT and its inverse, single samples or batches | `bz_04_pft_and_ipft`, `bz_05_pft_properties` |
| `pypft.prolate`                       | The prolates and their Zernike radials                            | `pp_01_prolates_and_zernike_radials`         |
| `pypft.ProlatePlan`                   | The prolate method, from uniform polar k-space to an image        | `pp_02_prolate_plan` to `pp_05`, `cmp_01`    |
| `pypft.nufft`                         | The NUFFT operator and density compensation                       | `nu_01_operator_and_density`                 |
| `pypft.NufftPlan`                     | Density-compensated and least-squares reconstruction, any points  | `nu_02_reconstruction`, `cmp_01`             |

The tutorials live in [`notebooks/`](https://github.com/GhDamghani/PyPFT/tree/main/notebooks), starting at `00_installation_and_quickstart`: a shared series (`00`-`04`), then the Bessel-zero series (`bz_01`-`bz_06`), the prolate series (`pp_01`-`pp_05`), the NUFFT series (`nu_01`-`nu_02`) and a comparison (`cmp_01`), and in the [documentation](https://pypft.readthedocs.io) with the user guide and API reference.

## Contributing

Issues and pull requests are welcome; [`CONTRIBUTING.md`](https://github.com/GhDamghani/PyPFT/blob/main/CONTRIBUTING.md) sets up a development copy in one step. Report security issues as described in [`SECURITY.md`](https://github.com/GhDamghani/PyPFT/blob/main/SECURITY.md).

## Citing

To cite PyPFT itself, use [`CITATION.cff`](https://github.com/GhDamghani/PyPFT/blob/main/CITATION.cff) (on GitHub, the "Cite this repository" button renders it as APA or BibTeX). PyPFT's transforms follow:

- Baddour, N. (2019). The Discrete Hankel Transform. In *Fourier Transforms - Century of Digitalization and Increasing Expectations*. IntechOpen. <https://doi.org/10.5772/intechopen.84399>
- Baddour, N. (2019). Discrete Two-Dimensional Fourier Transform in Polar Coordinates Part I: Theory and Operational Rules. *Mathematics*, 7(8), 698. <https://doi.org/10.3390/math7080698>
- Yao, X., & Baddour, N. (2020). Discrete Two-Dimensional Fourier Transform in Polar Coordinates Part II: Numerical Computation and Approximation of the Continuous Transform. *PeerJ Computer Science*, 6, e257. <https://doi.org/10.7717/peerj-cs.257>

The prolate method follows Slepian's generalized prolate functions and Noll's Zernike-Bessel identity:

- Slepian, D. (1964). Prolate Spheroidal Wave Functions, Fourier Analysis and Uncertainty - IV: Extensions to Many Dimensions; Generalized Prolate Spheroidal Functions. *Bell System Technical Journal*, 43(6), 3009-3057. <https://doi.org/10.1002/j.1538-7305.1964.tb01037.x>
- Noll, R. J. (1976). Zernike Polynomials and Atmospheric Turbulence. *Journal of the Optical Society of America*, 66(3), 207-211. <https://doi.org/10.1364/JOSA.66.000207>

The NUFFT method uses finufft and cufinufft, and Pipe and Menon's density compensation:

- Barnett, A. H., Magland, J., & af Klinteberg, L. (2019). A Parallel Nonuniform Fast Fourier Transform Library Based on an "Exponential of Semicircle" Kernel. *SIAM Journal on Scientific Computing*, 41(5), C479-C504. <https://doi.org/10.1137/18M120885X>
- Shih, Y., Wright, G., Andén, J., Blaschke, J., & Barnett, A. H. (2021). cuFINUFFT: a load-balanced GPU library for general-purpose nonuniform FFTs. In *2021 IEEE International Parallel and Distributed Processing Symposium Workshops (IPDPSW)* (pp. 688-697). <https://doi.org/10.1109/IPDPSW52791.2021.00105>
- Pipe, J. G., & Menon, P. (1999). Sampling density compensation in MRI: Rationale and an iterative numerical solution. *Magnetic Resonance in Medicine*, 41(1), 179-186. <https://doi.org/10.1002/(SICI)1522-2594(199901)41:1%3C179::AID-MRM25%3E3.0.CO;2-V>

The MR reconstruction application is based on:

- Golshani, S., & Nasiraei‐Moghaddam, A. (2017). Efficient radial tagging CMR exam: A coherent k‐space reading and image reconstruction approach. *Magnetic Resonance in Medicine*, 77(4), 1459-1472. <https://doi.org/10.1002/mrm.26219>

The cardiac image above is reconstructed from the MD-CNN radial cine dataset (El-Rewaidy et al., Harvard Dataverse, <https://doi.org/10.7910/DVN/CI3WB6>, CC0 1.0).

## License

BSD-3-Clause; see [`LICENSE`](https://github.com/GhDamghani/PyPFT/blob/main/LICENSE).
