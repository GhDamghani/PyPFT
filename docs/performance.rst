Performance
===========

Mean and standard deviation of every strategy PyPFT ships, measured with
``pytest-benchmark`` on one machine. Absolute times depend on the hardware and
libraries below; the ordering of strategies is what carries over. Each strategy's
docstring states only that ordering.

Machine
-------

- CPU: AMD Ryzen 7 7700X 8-Core Processor
- Cores: 8 physical, 16 logical
- Memory: 31.1 GiB
- GPU: NVIDIA GeForce RTX 5060 Ti, 610.88, 16311 MiB
- CUDA (driver): 13.3
- OS: Windows-11-10.0.26300-SP0
- Python: 3.12.13 (CPython)
- BLAS: openblas64 0.3.23.dev
- pypft: 0.16.0
- numpy: 1.26.0
- scipy: 1.11.2
- numba: 0.59.0
- opencv-python-headless: 4.10.0.84
- finufft: 2.4.0
- cufinufft: 2.6.0
- array-api-compat: 1.9
- cupy-cuda12x: 13.6.0
- torch: 2.11.0+cu128

Regenerate
----------

Each suite writes a Markdown report, opening with this machine description, to
``.local_files/benchmarks/results/``:

.. code-block:: bash

   uv run python benchmarks/run_dht_benchmarks.py
   uv run python benchmarks/run_dft_benchmarks.py
   uv run python benchmarks/run_pft_benchmarks.py
   uv run python benchmarks/run_prolate_benchmarks.py
   uv run python benchmarks/run_nufft_benchmarks.py

GPU cases are skipped where CuPy, PyTorch, ``cufinufft`` or a device is missing.

DHT
---

Order 0: kernel build at size 128, repeated forward calls at size 256, and a
``(256, 15, 64)`` array along axis 0.


``kernel_build``

=====  =========  ===========
case   mean (ms)  stddev (ms)
=====  =========  ===========
``-``  7.57       0.46
=====  =========  ===========

``forward_repeated``

===================================  =========  ===========
case                                 mean (ms)  stddev (ms)
===================================  =========  ===========
``DHTImplementation.CACHED_BESSEL``  0.0683     0.022
``DHTImplementation.NAIVE``          27.3       0.85
===================================  =========  ===========

``apply_along_axis_nd``

===================================  =========  ===========
case                                 mean (ms)  stddev (ms)
===================================  =========  ===========
``DHTImplementation.NAIVE``          1.5        0.18
``DHTImplementation.CACHED_BESSEL``  1.51       0.2
===================================  =========  ===========

Angular DFT
-----------

128 angular samples, repeated, and a ``(32, 128, 64)`` batch along axis 1.


``forward_repeated``

===========================  =========  ===========
case                         mean (ms)  stddev (ms)
===========================  =========  ===========
``DFTImplementation.NUMPY``  0.0094     0.0053
``DFTImplementation.SCIPY``  0.011      0.0055
===========================  =========  ===========

``forward_batched``

===========================  =========  ===========
case                         mean (ms)  stddev (ms)
===========================  =========  ===========
``DFTImplementation.NUMPY``  2.58       0.28
``DFTImplementation.SCIPY``  3.89       0.43
===========================  =========  ===========

Bessel-zero PFT
---------------

``scaled_hankel`` on a 128 x 31 ``BesselZeroGrid``, single sample and a batch of
64; the last group is the batch in each array library (GPU synchronized per call).


``scaled_hankel_repeated``

====================================  =========  ===========
case                                  mean (ms)  stddev (ms)
====================================  =========  ===========
``PFTImplementation.HARMONIC_LOOP``   2.7        0.34
``PFTImplementation.STACKED_KERNEL``  3.52       0.86
====================================  =========  ===========

``scaled_hankel_batched``

====================================  =========  ===========
case                                  mean (ms)  stddev (ms)
====================================  =========  ===========
``PFTImplementation.STACKED_KERNEL``  4.16       0.3
``PFTImplementation.HARMONIC_LOOP``   4.8        0.54
====================================  =========  ===========

``stacked_kernel_batched_by_library``

====================  =========  ===========
case                  mean (ms)  stddev (ms)
====================  =========  ===========
``torch``             0.893      0.052
``cupy``              0.947      0.13
``array_api_strict``  3.71       0.39
``numpy``             4.19       0.34
====================  =========  ===========

Prolate
-------

Zernike radials (order 20, 260 terms, 512 points); ``mu`` and the prolates of order
10 at ``c = 40`` and ``c = 500``; a plan build on 208 rings x 392 spokes at
``epsilon = 1e-3`` (cold and from the disk cache); apply on a 40 x 128 plan, single
sample and a batch of 16; the model image on 256 x 256 pixels.


``zernike``

=====================================  =========  ===========
case                                   mean (ms)  stddev (ms)
=====================================  =========  ===========
``_ZernikeImplementation.RECURRENCE``  1.28       0.11
``_ZernikeImplementation.NAIVE``       88.3       0.92
=====================================  =========  ===========

``mu``

=======================================  =========  ===========
case                                     mean (ms)  stddev (ms)
=======================================  =========  ===========
``MuImplementation.ORIGIN_RATIO-40.0``   0.0243     0.0094
``MuImplementation.ORIGIN_RATIO-500.0``  0.111      0.025
``MuImplementation.NAIVE-40.0``          1.23       0.13
``MuImplementation.NAIVE-500.0``         15         0.6
=======================================  =========  ===========

``prolates``

===========================================  =========  ===========
case                                         mean (ms)  stddev (ms)
===========================================  =========  ===========
``ProlateImplementation.TRIDIAGONAL-40.0``   1.42       0.13
``ProlateImplementation.TRIDIAGONAL-500.0``  18.7       0.81
``ProlateImplementation.NAIVE-40.0``         52.6       0.97
===========================================  =========  ===========

``build``

======================================  =========  ===========
case                                    mean (ms)  stddev (ms)
======================================  =========  ===========
``BuildImplementation.THREADED-40.0``   67.9       2.2
``BuildImplementation.NAIVE-40.0``      86.2       0.68
``BuildImplementation.THREADED-128.0``  256        1.5
``BuildImplementation.NAIVE-128.0``     587        2.9
``BuildImplementation.THREADED-500.0``  2.43e+03   6.9
``BuildImplementation.NAIVE-500.0``     1.01e+04   2.6
======================================  =========  ===========

``build_from_disk_cache``

=========  =========  ===========
case       mean (ms)  stddev (ms)
=========  =========  ===========
``40.0``   34.9       6.9
``128.0``  133        8.4
``500.0``  902        36
=========  =========  ===========

``apply``

========================================  =========  ===========
case                                      mean (ms)  stddev (ms)
========================================  =========  ===========
``ApplyImplementation.STACKED-None``      0.343      0.058
``ApplyImplementation.NUMBA-None``        0.509      0.096
``ApplyImplementation.PRECOMPUTED-None``  0.771      0.092
``ApplyImplementation.NAIVE-None``        5.21       0.31
``ApplyImplementation.STACKED-16``        6.73       0.41
``ApplyImplementation.PRECOMPUTED-16``    7.29       0.58
``ApplyImplementation.NUMBA-16``          9.3        0.33
``ApplyImplementation.NAIVE-16``          13.6       0.57
========================================  =========  ===========

``evaluate_image``

=====================================  =========  ===========
case                                   mean (ms)  stddev (ms)
=====================================  =========  ===========
``ImageImplementation.DISK_PROLATES``  1.07e+03   9.1
``ImageImplementation.BESSEL_SERIES``  2.76e+03   9.6
=====================================  =========  ===========

NUFFT
-----

A 128 x 128 image and a 128 x 128 uniform polar trajectory, single sample and a
batch of 8; ``CUFINUFFT`` there takes NumPy arrays, so its times include the copies.
The last group is a batch of 8 in each array library, GPU synchronized per call.


``forward``

===============  =========  ===========
case             mean (ms)  stddev (ms)
===============  =========  ===========
``CUFINUFFT-1``  1.04       0.1
``CUFINUFFT-8``  2.51       0.18
``FINUFFT-1``    6.57       0.51
``FINUFFT-8``    9.67       0.44
``NAIVE-1``      6.34e+03   17
``NAIVE-8``      6.42e+03   45
===============  =========  ===========

``adjoint``

===============  =========  ===========
case             mean (ms)  stddev (ms)
===============  =========  ===========
``CUFINUFFT-1``  1.8        1.6
``CUFINUFFT-8``  4.11       1.8
``FINUFFT-1``    6.87       0.3
``FINUFFT-8``    9.95       0.62
``NAIVE-1``      7.02e+03   17
``NAIVE-8``      7.07e+03   16
===============  =========  ===========

``exponential_sum``

=============  =========  ===========
case           mean (ms)  stddev (ms)
=============  =========  ===========
``CUFINUFFT``  4.43       4.4
``FINUFFT``    7.67       0.37
``NAIVE``      7.02e+03   18
=============  =========  ===========

``batch_by_library``

=================================  =========  ===========
case                               mean (ms)  stddev (ms)
=================================  =========  ===========
``cupy-CUFINUFFT-forward``         1.72       0.12
``torch-CUFINUFFT-forward``        1.85       0.092
``numpy-CUFINUFFT-forward``        2.49       0.15
``torch-CUFINUFFT-adjoint``        3.29       0.28
``cupy-CUFINUFFT-adjoint``         3.34       0.26
``numpy-CUFINUFFT-adjoint``        4.23       0.29
``numpy-FINUFFT-forward``          9.47       0.56
``numpy-FINUFFT-adjoint``          10.2       0.53
``cupy-CUFINUFFT-least_squares``   48.3       2.4
``torch-CUFINUFFT-least_squares``  50.9       1
``numpy-CUFINUFFT-least_squares``  108        2.4
``numpy-FINUFFT-least_squares``    227        2
=================================  =========  ===========
