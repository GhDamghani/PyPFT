User Guide
==========

A tour of PyPFT's public API, one layer at a time. The tutorial notebooks
(:doc:`tutorials`) cover each layer in depth; this page is the short version.

Methods and plans
-----------------

Every polar Fourier transform in PyPFT is the same chain: an angular DFT, one radial
transform per angular harmonic, and an inverse angular DFT. The radial step is what a
**method** discretizes, and PyPFT ships methods as peers, with no default. Each method
is a frozen *plan* built from its own parameters that satisfies
``pypft.PolarFourierPlan``: ``kspace_from_image``/``image_from_kspace`` on
``(radial, angular[, batch])`` arrays, and ``image_layout``/``kspace_layout``
(``pypft.PolarSampleLayout``), the radius and angle of every sample on each side.

.. code-block:: python

   import numpy as np
   import pypft

   grid = pypft.BesselZeroGrid(n_radial=383, n_angular=15, R=40.0)
   plan = pypft.BesselZeroPlan(grid=grid)
   f = np.exp(-(plan.image_layout.radii**2))
   F = plan.kspace_from_image(values=f)

=====================  ====================================================================
Method                 Radial step
=====================  ====================================================================
Bessel-zero            Baddour's discrete Hankel transform on an order-dependent Bessel-zero
                       grid (``BesselZeroPlan``); exactly invertible on that grid.
Prolate                A fit of uniform polar k-space in the prolate functions of the disk
                       (``pypft.ProlatePlan``); exact on the model's span.
NUFFT                  The non-uniform DFT between a pixel image and samples at any points
                       (``pypft.NufftPlan``); density-compensated or least squares,
                       neither exact.
=====================  ====================================================================

The NUFFT method's ``image_layout`` is a ``pypft.PixelGrid`` rather than a polar layout:
its image is ``(rows, cols[, batch])`` pixels. Its default implementation needs the
``nufft`` extra (``pip install "pypft[nufft]"``).

.. code-block:: python

   from pypft.methods import PixelGrid, UniformPolarGrid
   from pypft.nufft import NufftInverse, NufftPlan

   layout = UniformPolarGrid(n_radial=40, n_angular=128, radius=8.0)
   plan = NufftPlan(
       kspace_layout=layout,
       image_grid=PixelGrid(height=48, width=48, pixel_size=0.375),
       inverse=NufftInverse.LEAST_SQUARES,
   )

``NufftInverse.DENSITY_COMPENSATED`` (the default) is ``A^H W y``, a quadrature of the
inverse Fourier integral; ``LEAST_SQUARES`` runs conjugate gradients on the weighted
normal equations, with ``regularization`` and ``max_iterations``. ``DensityCompensation``
picks the weights ``W``: ``CELL_AREA`` (default), ``VORONOI`` or ``PIPE_MENON``.
``PixelNyquistWarning`` flags samples past the pixels' Nyquist frequency.

The tutorials follow the same split: a shared series for what every method uses, then
one series per method.

Array libraries and devices
---------------------------

Plans are built on the CPU in ``float64`` NumPy arrays. Applying one is written against
the array API standard (``pypft.backend``), so the arithmetic can run in the input's own
array library and on its own device: the prolate method's ``ApplyImplementation.STACKED``
(the default), whose four maps and ``image_from_kspace``/``kspace_from_image`` run in that
library, and the Bessel-zero method's radial step, ``scaled_hankel`` with
``PFTImplementation.STACKED_KERNEL`` (the default). Given a CuPy or PyTorch array, each
returns one of the same library on the same device, the plan's matrices copied there once
and cached. The Bessel-zero angular DFT and plan calls take NumPy arrays only.

A NumPy array needs nothing extra. Any other library needs ``array-api-compat``, which
every accelerator extra installs together with its array library:

.. code-block:: bash

   pip install "pypft[cuda12]"   # CuPy for CUDA 12 (Linux, Windows)
   pip install "pypft[cuda13]"   # CuPy for CUDA 13 (Linux, Windows)
   pip install "pypft[rocm]"     # CuPy for ROCm 7.0 (Linux, CPython 3.13+), experimental
   pip install "pypft[torch]"    # PyTorch from PyPI
   pip install "pypft[gpu]"      # array-api-compat only: bring your own library

PyPI's PyTorch wheels carry CUDA only on Linux; elsewhere install a CUDA build from
PyTorch's own index and add ``pypft[gpu]``.

.. code-block:: python

   import torch
   from pypft.axes import PolarAxis
   from pypft.bessel_zero import Direction, scaled_hankel

   harmonics = torch.zeros((grid.n_radial, grid.n_angular), dtype=torch.complex128,
                           device="cuda")
   transformed = scaled_hankel(values=harmonics, grid=grid, direction=Direction.FORWARD,
                               axis=PolarAxis.RADIAL, angular_axis=PolarAxis.ANGULAR)

The discrete Hankel transform
-----------------------------

.. code-block:: python

   import numpy as np
   import pypft

   n, R = 0, 8.0
   r, rho = pypft.sample_points(n, size=64, R=R)

   f = np.exp(-(r**2) / 2)
   F = pypft.hankel_transform(f, n, R)
   f_reconstructed = pypft.inverse_hankel_transform(F, n, R)

The angular discrete Fourier transform
--------------------------------------

``pypft.dft.angular_dft``/``pypft.dft.inverse_angular_dft`` compute the centered angular
DFT/IDFT -- the two angular steps of the polar Fourier transform, kept centered the same
way every other PyPFT array is (index ``n_angular // 2`` holds harmonic ``0``). This is a
lower-level building block of ``pypft.BesselZeroPlan.kspace_from_image``/``pypft.BesselZeroPlan.image_from_kspace`` rather than a
typical end-user entry point, so it is not re-exported from the top-level ``pypft``
package. ``pypft.dft.harmonics`` gives the centered harmonic-index range for a given
angular sample count (valid for either an odd or an even count), and
``pypft.dft.AngularParity`` names that parity:

.. code-block:: python

   import numpy as np
   from pypft.dft import angular_dft, inverse_angular_dft

   x = np.random.default_rng(0).standard_normal(16)
   X = angular_dft(x)
   x_reconstructed = inverse_angular_dft(X)

Cartesian and polar images
--------------------------

``pypft.cartesian_to_polar``/``pypft.polar_to_cartesian`` resample an ordinary image onto
(and back off of) a *uniform* polar grid. This is not the transform's own
(order-dependent, non-uniform) sampling grid -- it is the natural first illustration of
what "polar" means for an image:

.. code-block:: python

   polar = pypft.cartesian_to_polar(image, n_radial=128, n_angular=96)
   reconstructed = pypft.polar_to_cartesian(polar, height, width)

The returned array follows PyPFT's own ``(radial, angular)`` axis layout
(``pypft.PolarAxis``), with a centered angular axis: index ``n_angular // 2`` holds angle
``0``.

The transform's own sampling grid
---------------------------------

``pypft.BesselZeroGrid`` is the transform's *actual* sampling grid -- uniform in angle,
non-uniform in radius. Row ``i`` of ``grid.r`` is the spoke at angle ``grid.theta[i]``,
and its radii come from the zeros of the Bessel function of order
``abs(grid.harmonics[i])``, the spoke's own angular sample index. The transform
identifies that index with the harmonic order (Mathematics Part I, Eq. 18), which is
what makes it exactly invertible:

.. code-block:: python

   grid = pypft.BesselZeroGrid(n_radial=383, n_angular=15, R=40.0)
   grid.r      # (n_angular, n_radial) space-domain radii
   grid.theta  # (n_angular,) centered angles, shared by both domains

``pypft.sample_cartesian`` resamples an ordinary image directly onto a grid's own points:

.. code-block:: python

   polar = pypft.sample_cartesian(image, grid)

``pypft.resample_uniform_polar`` puts uniform polar data on the grid instead: a
``cartesian_to_polar`` result, or an acquisition with equally spaced samples along each
spoke. It interpolates each spoke along the radius with a cubic spline onto ``grid.r``
(and across the spokes too, periodically, when the data has a different number of
spokes), and returns ``kspace_from_image``'s ``(radial, angular[, batch])`` input directly.
Its ``radius`` is the radius the uniform samples cover, in ``cartesian_to_polar``'s
convention: sample ``k`` of ``n`` sits at ``k * radius / n``, so for a
``cartesian_to_polar`` result ``radius`` is half the smaller side of the image:

.. code-block:: python

   uniform = pypft.cartesian_to_polar(image, n_radial=256, n_angular=grid.n_angular)
   f = pypft.resample_uniform_polar(uniform, grid, radius=min(image.shape) / 2)
   F = pypft.BesselZeroPlan(grid).kspace_from_image(f)

``BesselZeroGrid.check_adequacy``/``BesselZeroGrid.check_nyquist_adequacy`` warn (never raise) when a grid's
``n_radial`` is too small for its ``n_angular``, or violates the discrete Hankel
transform's own Nyquist condition, respectively -- both are easy mistakes to make
silently, since neither failure mode raises an error on its own:

.. code-block:: python

   grid.check_adequacy()  # silent for this grid
   pypft.BesselZeroGrid(n_radial=383, n_angular=64, R=40.0).check_adequacy()  # warns

``check_adequacy`` predicts the forward transform's relative L2 error from a fit of a
centered Gaussian's measured error to ``(n_angular, n_radial)`` at ``R = 40``, and warns
when the prediction is worse than on Yao & Baddour's worked example
(``n_radial=382, n_angular=15, R=40``). An off-center function, or an ``R`` small
relative to the object, can still give a much larger error (see "Which grid?" below), so
its silence is necessary, not sufficient, for an accurate approximation.

Which grid?
~~~~~~~~~~~

Three grids play a role, and they answer different questions:

- **The uniform polar grid** (``cartesian_to_polar``) is what your data is on: the same
  equally spaced radii on every spoke, i.e. true rings.
- **The transform's grid** (``BesselZeroGrid``) is where the transform needs its samples if
  its output is meant to approximate the continuous Fourier transform. It has the same
  spokes for the same ``n_angular``, but different radii on each spoke, so a row of
  constant radial index is not a ring.
- **The bridge** between them is interpolation along each spoke, from the uniform radii
  onto ``grid.r``: ``pypft.resample_uniform_polar``. Measured, it gives the same
  transform as sampling on the grid directly.

So, can the PFT be applied to a uniformly polar-sampled image?

1. *As a discrete transform*, yes: ``kspace_from_image``/``image_from_kspace`` apply to any
   ``(n_radial, n_angular)`` array and invert each other to rounding error, and every
   discrete rule (orthogonality, shift, convolution, Parseval) holds.
2. *As an approximation of the continuous 2-D Fourier transform*, only after
   interpolating it along each spoke onto ``grid.r`` with
   ``pypft.resample_uniform_polar``. Fed as-is, a uniform array is read
   as a function warped differently along each spoke.
3. *Even on the grid*, the approximation carries the error of identifying a spoke with a
   harmonic. It is small only for content that varies slowly across the per-spoke radius
   offsets; report the relative L2 error, not only the average dB error, to see it.

``DESIGN_NOTES.md``, "Grid: the spatial row index is a spoke, and the transform
identifies it with a harmonic," has the measurements, and the
``bz_01_sampling_grid`` tutorial shows them.

The full PFT/IPFT pipeline
--------------------------

``pypft.BesselZeroPlan.kspace_from_image``/``pypft.BesselZeroPlan.image_from_kspace`` chain the angular DFT/IDFT with a
per-harmonic, ``R``-scaled discrete Hankel transform. Both take a ``pypft.BesselZeroGrid`` and
an ``(n_radial, n_angular)`` array in PyPFT's own layout (``pypft.PolarAxis``) --
**not** ``BesselZeroGrid.r``'s/``pypft.sample_cartesian``'s own ``(n_angular, n_radial)``
layout, so transpose a ``sample_cartesian`` result first:

.. code-block:: python

   grid = pypft.BesselZeroGrid(n_radial=382, n_angular=15, R=40.0)
   f = np.exp(-(grid.r.T**2))  # a radially symmetric Gaussian, on grid.r.T
   F = pypft.BesselZeroPlan(grid).kspace_from_image(f)  # the frequency-domain samples F(rho, phi)
   f_reconstructed = pypft.BesselZeroPlan(grid).image_from_kspace(F)

This is the **exact path**, and the default everywhere: square and exactly invertible for
any array, with every discrete rule holding exactly, but as an approximation of the
continuous transform it carries the spoke-to-harmonic identification error of "Which
grid?" above. The prolate method (``pypft.ProlatePlan``) reads uniform polar
k-space on its own samples, without that identification.

Typed domains and legal moves
-----------------------------

``pypft.PolarDomain``/``pypft.BaseSignal`` add nothing numerical on top of
``pypft.BesselZeroPlan.kspace_from_image``/``pypft.BesselZeroPlan.image_from_kspace``. They add a *typed* way to name where a polar
array sits along the chain, and to walk between those points one step at a time::

   SPATIAL_ANGULAR --DFT--> SPATIAL_HARMONIC
                   --DHT--> FREQUENCY_HARMONIC
                   --IDFT--> FREQUENCY_ANGULAR

Each coordinate system has its own domain enum, and a member names the state of every
coordinate of that system, with no system prefix. For a polar sample the first word
(``SPATIAL``/``FREQUENCY``) is the radial coordinate, changed only by the discrete
Hankel transform, and the second (``ANGULAR``/``HARMONIC``) is the angular coordinate: a
physical angle or a harmonic order, changed only by the angular DFT/IDFT.
``pypft.BaseSignal``'s four subclasses (``PolarSpatialAngularSignal``,
``PolarSpatialHarmonicSignal``, ``PolarFrequencyHarmonicSignal``,
``PolarFrequencyAngularSignal``) -- one per ``PolarDomain`` member -- wrap a ``(values,
grid)`` pair with the domain it currently occupies, and know only the neighbouring
domains they may legally step to. Each step method is named after the domain it moves
*into*, so a hand-written chain reads as the chain itself:

.. code-block:: python

   signal = pypft.PolarSpatialAngularSignal(f, grid)
   harmonic_signal = signal.to_spatial_harmonic()  # a PolarSpatialHarmonicSignal
   by_hand = (  # a PolarFrequencyAngularSignal
       signal.to_spatial_harmonic()
       .to_frequency_harmonic()
       .to_frequency_angular()
   )

   # `to` walks the same chain dynamically, to any target domain:
   walked = signal.to(pypft.PolarDomain.FREQUENCY_ANGULAR)

``by_hand``/``walked`` both match ``pypft.BesselZeroPlan(grid).kspace_from_image(f)`` exactly, since each step
method is a thin wrapper around the same calls ``kspace_from_image`` itself makes.

Batches of samples
------------------

``pypft.BesselZeroPlan.kspace_from_image``/``pypft.BesselZeroPlan.image_from_kspace`` (and every ``pypft.BaseSignal`` step method)
accept a single sample ``(n_radial, n_angular)`` or a batch of samples ``(n_radial,
n_angular, batch)`` -- the two sample axes (``pypft.PolarAxis``), plus one batch axis
after them (``pypft.DEFAULT_BATCH_AXIS``). The batch axis is not a coordinate of the
sample, so ``pypft.PolarAxis`` has no member for it. Batching changes only how many
samples one call transforms, never what it computes:

.. code-block:: python

   widths = np.array([0.5, 1.0, 2.0, 4.0])
   f_batch = np.exp(-widths * grid.r.T[..., np.newaxis] ** 2)  # (n_radial, n_angular, 4)
   F_batch = pypft.BesselZeroPlan(grid=grid).kspace_from_image(values=f_batch)  # every width transformed in one call

The batch axis always comes after the sample axes -- passing one anywhere else, or on a
single sample, raises immediately.

Visualization
-------------

``pypft.plot_signal``/``pypft.BaseSignal.plot`` render a signal as a ``matplotlib``
``(magnitude, phase)`` pair of ``Axes``, for every ``pypft.PolarDomain`` member alike.
The magnitude is gamma-enhanced, and ``SPATIAL_ANGULAR``'s magnitude is drawn in
grayscale, since it is literally an image. ``pypft.render_signal`` interpolates a
``SPATIAL_ANGULAR``/``FREQUENCY_ANGULAR`` signal's own non-uniform sample points onto
an ordinary Cartesian grid -- for display only; its output must never be fed back into
``pypft.BesselZeroPlan.kspace_from_image``/``pypft.BesselZeroPlan.image_from_kspace``:

.. code-block:: python

   grid = pypft.BesselZeroGrid(n_radial=96, n_angular=31, R=40.0)
   signal = pypft.PolarSpatialAngularSignal(np.exp(-(grid.r.T**2)), grid)

   signal.plot()
   signal.to_spatial_harmonic().plot()
   signal.to(pypft.PolarDomain.FREQUENCY_ANGULAR).plot()
   pypft.render_signal(signal, height=256, width=256)

``pypft.trace_kspace_from_image``/``pypft.trace_image_from_kspace`` run the same pipeline as
``pypft.BesselZeroPlan.kspace_from_image``/``pypft.BesselZeroPlan.image_from_kspace``, but return a ``pypft.PFTTrace`` recording
every domain (and, optionally, every figure) along the way -- ``visualize_steps=True``
renders one figure per domain, and ``visualize_pipeline=True`` renders one mosaic of all
of them:

.. code-block:: python

   from pathlib import Path

   trace = pypft.trace_kspace_from_image(
       values=f, grid=grid, visualize_steps=True, visualize_pipeline=True
   )
   trace.values  # identical to pypft.BesselZeroPlan(grid).kspace_from_image(f)
   len(trace.figures)  # 4 step figures + 1 pipeline mosaic
   trace.save(Path("out"))  # writes every figure as an enumerated, domain-named PNG
   trace.close()  # frees every figure the trace created

``PFTTrace.save`` and ``pypft.acquisition.RadialKSpace.save`` (below) are the only
places PyPFT ever writes to disk -- only when asked explicitly, never as a side effect
of tracing, reading or viewing.

Experimental acquisitions
-------------------------

``pypft.acquisition`` converts measured data into what PyPFT reads. Radial MRI records
k-space along *lines* through the center of k-space; PyPFT's polar layout is *spokes*
from the center. ``pypft.acquisition.radial_lines_to_polar`` splits every line at its
center sample into two spokes, so ``L`` lines at uniform angles over half a turn (in any
order) become a uniform polar frequency-domain array with ``2 * L`` spokes, returned as
a ``RadialKSpace`` with the frequency radius it covers (radians per pixel of the
readout's own inverse DFT). Golden-angle and other non-uniform trajectories raise
``NonUniformAnglesError`` there; ``radial_lines_to_points`` splits them the same way
but keeps every spoke at its own angle, returning a ``RadialPoints``: the samples with
their ``PolarPoints``, the ``kspace_layout`` of a ``pypft.NufftPlan`` (pixel size
``1.0``), the method that reads any trajectory. ``select_radial_points`` is the
matching reader.

Readers for specific array layouts sit on top, one ``RadialLineLayout`` member each,
named by the array's axes in order, whether the lines were measured or generated:
``selectable_axes`` lists the axes an array offers beyond the readout and the line
(slices, cardiac phases, coils, ...), and ``select_radial_kspace`` reads a
*selection*: an index per axis for a single sample, or ``None`` to keep an axis whole
in the batch. A layout describes the array, never the file: ``load_stored_array``
reads a ``.npy`` file's single array, or one named array of a ``.npz`` or ``.mat``
file, which ``stored_arrays`` lists with their shapes.

.. code-block:: python

   from pathlib import Path
   from pypft.acquisition import (
       RadialLineLayout,
       load_stored_array,
       select_radial_kspace,
   )

   lines = load_stored_array(
       Path("P01_slc1_phs25_lins196_cols832_cha16.mat"), name="data"
   )
   kspace = select_radial_kspace(
       lines,
       layout=RadialLineLayout.SLICE_PHASE_READOUT_LINE_COIL_COMPLEX,
       selection={"phase": 0, "coil": None},  # every coil of the first phase
   )
   grid = pypft.BesselZeroGrid(n_radial=208, n_angular=98, R=416.0)

   # The exact path: onto the grid's frequency points, then the exact inverse.
   F = pypft.resample_uniform_polar_frequency(kspace.values, grid, radius=kspace.radius)
   f_exact = pypft.BesselZeroPlan(grid).image_from_kspace(F)

   # The prolate method, on the data's own samples.
   from pypft.prolate import ProlatePlan

   plan = ProlatePlan.from_kspace(kspace, object_radius=320.0, epsilon=1e-3)
   f_prolate = plan.image_from_kspace(kspace.values)

On measured k-space the prolate method is the one that gives a recognizable image: the exact path's spoke-to-harmonic identification error is largest exactly where
such data lives, many spokes and content away from the center. A converted selection
is saved to and read from a ``.npz`` file by ``RadialKSpace.save``/``RadialKSpace.load``.
A new layout
is one reader class and one ``RadialLineLayout`` member. On an excerpt of a public
cardiac dataset, the ``03_experimental_data`` tutorial walks through the reading and
the ``bz_06_measured_kspace`` and ``pp_05_measured_kspace`` tutorials through the
reconstruction.

The prolate method
------------------

``pypft.ProlatePlan`` reads uniform polar k-space, a ``pypft.methods.UniformPolarGrid``
of ``N1`` rings and ``N2`` spokes, as it is. It models each angular harmonic of the
k-space as a sum of the prolate functions of the disk, Slepian's functions best
concentrated inside an object of radius ``R``, and keeps those whose image amplitude
``sqrt(lambda)`` is at least ``epsilon``. Four maps join the samples and the prolate
coefficients (a ``ProlateSpectrum``): ``analyze`` and ``synthesize_kspace`` on the k-space
side, ``analyze_image`` and ``synthesize_image`` on the side of the plan's own uniform polar
image grid; ``image_from_kspace``/``kspace_from_image`` chain them, and
``evaluate_image``/``evaluate_kspace`` give the model at any points in closed form::

   from pypft.methods import UniformPolarGrid
   from pypft.prolate import ProlatePlan

   layout = UniformPolarGrid(n_radial=64, n_angular=128, radius=8.0)
   plan = ProlatePlan(kspace_layout=layout, object_radius=9.0, epsilon=1e-6, n_max=63)
   f = plan.image_from_kspace(values=F)  # F: (64, 128[, batch]) k-space samples
   print(plan.closure(values=F))  # distance of the samples from the model's span

Both fits are exact on the model's span. The plan warns ``ProlateAdequacyWarning`` when a
fit is poorly conditioned and ``AngularTruncationWarning`` when the spokes resolve fewer
harmonics than the prolates have. ``minimum_rings``, ``maximum_space_bandwidth`` and
``minimum_spokes`` say what an object radius and ``epsilon`` ask of the samples; on
measured MR data, ``epsilon = 1e-3`` with ``R`` the object's radius. The ``pp_01`` to
``pp_05`` tutorials walk through the method, and ``cmp_01_comparing_methods`` compares it with
the Bessel-zero method.

The NUFFT method
----------------

``pypft.NufftPlan`` joins a ``pypft.PixelGrid`` image to k-space samples at any points:
a ``UniformPolarGrid``, or the ``PolarPoints`` of golden-angle or other non-uniform
lines (``pypft.acquisition.radial_lines_to_points``). Its forward map is the operator
``A f (k_j) = h^2 sum_q f(x_q) exp(-i k_j . x_q)`` over the pixel centers ``x_q`` of side
``h``; ``nufft_forward``, ``nufft_adjoint`` and ``nufft_exponential_sum`` expose it and its
relatives directly. ``image_from_kspace`` inverts it one of two ways:

- ``NufftInverse.DENSITY_COMPENSATED`` (DC-NUDFT, the default): ``A^H W y``, the inverse
  Fourier integral as a quadrature with density weights ``W``, in one adjoint;
- ``NufftInverse.LEAST_SQUARES`` (LS-NUDFT): conjugate gradients on
  ``(A^H W A + regularization) f = A^H W y`` from zero, stopped at ``cg_tolerance`` or
  ``max_iterations`` (``NufftConvergenceWarning``). The system is badly conditioned, and
  stopping early is part of the method.

.. code-block:: python

   import pypft
   from pypft.methods import UniformPolarGrid
   from pypft.nufft import DensityCompensation

   layout = UniformPolarGrid(n_radial=40, n_angular=128, radius=8.0)
   plan = pypft.NufftPlan(
       kspace_layout=layout,
       image_grid=pypft.PixelGrid(height=48, width=48, pixel_size=0.375),
       density=DensityCompensation.VORONOI,
   )
   f = plan.image_from_kspace(values=F)  # F: (40, 128[, batch]) -> (48, 48[, batch])
   f_points = plan.evaluate_image(x=x, y=y, values=F)  # DC-NUDFT at any points

``DensityCompensation`` picks ``W``: ``CELL_AREA`` (default, the annular sector around
each sample), ``VORONOI`` (each point's Voronoi cell, for any layout) or ``PIPE_MENON``
(iterated through the operator). ``NufftImplementation`` picks how ``A`` is computed:
``FINUFFT`` (the default, ``nufft`` extra), ``CUFINUFFT`` (CuPy and PyTorch CUDA arrays,
``cuda12`` extra, both inverses on the GPU) or ``NAIVE`` (exact direct sums, slow).
``tolerance`` bounds the distance to the discrete sum. ``PixelNyquistWarning`` flags
samples past the pixels' Nyquist frequency ``pi / h``. Unlike the other two methods,
neither inverse is exact: ``nu_01_operator_and_density`` and ``nu_02_reconstruction``
measure both on an analytic Gaussian and on the measured cardiac excerpt, and
``cmp_01_comparing_methods`` sets them beside the prolate and Bessel-zero methods.

The disk cache
--------------

Building a plan is the expensive part: a measured-data prolate plan (``c = 500``) takes a
few seconds, and a large Bessel-zero grid's discrete Hankel kernels cost ``n_radial**2``
Bessel values per order. Both depend only on the plan's parameters, so PyPFT keeps them
in a disk cache and reads them back on every later build with the same parameters, in
any process. The cache is on by default; ``ProlatePlan(..., cache=False)`` skips it for
one plan. Small plans and kernels are never stored, since they build faster than they
read back.

.. code-block:: python

   import pypft

   print(pypft.cache_directory())  # where the cache lives
   pypft.clear_cache()  # delete it; the next build recomputes

``cache_directory()`` is the platform's per-user cache directory followed by ``pypft``
(``%LOCALAPPDATA%\pypft\Cache`` on Windows, ``~/Library/Caches/pypft`` on macOS,
``~/.cache/pypft`` elsewhere), or the directory named by the ``PYPFT_CACHE_DIR``
environment variable when it is set. Each file is keyed by its parameters and the
installed PyPFT version, so an upgrade never reads an older version's arrays; clear the
cache to reclaim its space. A cache that cannot be read or written warns
``pypft.cache.CacheWarning`` and the plan is built as if it were empty.

A prolate plan is built one harmonic order per CPU at a time
(``BuildImplementation.THREADED``, the default); ``BuildImplementation.NAIVE`` builds the
orders one after another.

Citing PyPFT
------------

The repository's `CITATION.cff <https://github.com/GhDamghani/PyPFT/blob/main/CITATION.cff>`_
holds the metadata for citing PyPFT itself, and lists the papers behind its math as
references. Each tutorial notebook cites the results it states with numbered links, such
as ``[1] (Eq. 41)``, to a References section at its end.
