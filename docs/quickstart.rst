Quickstart
==========

Install PyPFT with ``pip``::

   pip install pypft

or add it to a `uv <https://docs.astral.sh/uv/>`_ project::

   uv add pypft

PyPFT supports Python 3.12, 3.13, and 3.14. Optional extras add the NUFFT method's
default backend and GPU arrays::

   pip install "pypft[nufft]"    # finufft, for NufftPlan
   pip install "pypft[cuda12]"   # CuPy for CUDA 12 (also cuda13, rocm, torch, gpu)

Each method is a plan with the same two calls, ``kspace_from_image`` and
``image_from_kspace``:

- ``pypft.BesselZeroPlan`` transforms samples on its own Bessel-zero grid, exactly
  invertibly;
- ``pypft.ProlatePlan`` reconstructs uniform polar k-space through the prolate functions
  of the disk;
- ``pypft.NufftPlan`` reconstructs k-space at any points onto a pixel grid.

The first notebook in :doc:`tutorials` covers other setups (virtual environments, conda,
installing from a clone) and then runs each method once. :doc:`user_guide` gives a short
example of each.
