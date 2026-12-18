PyPFT
=====

A Python toolkit for the polar Fourier transform -- an angular DFT around a radial
transform per angular harmonic -- with applications such as reconstructing
radially-sampled MR images from k-space. Three methods discretize the radial step as
peers: Bessel-zero (Baddour's discrete Hankel transform), prolate (a fit in the prolate
functions of the disk) and NUFFT (a non-uniform DFT onto pixels).

.. toctree::
   :maxdepth: 2
   :caption: Contents

   quickstart
   user_guide
   tutorials
   api
   performance
   contributing
