smfeval
=======

A SLAM system estimates a pose and states how uncertain it is. ``smfeval`` checks
that uncertainty against a reference trajectory: it scores the estimated position
together with its covariance or particles, and reports whether the stated
uncertainty matches the error.

Start with :doc:`metrics`, which explains what is scored and how to read the
numbers. The file format is described in ``SQUARE_spec.md``.

Methods
-------

- The scores are proper scoring rules (Gneiting & Raftery, 2007).
- Each pose is scored on its own, and the scores are averaged over the trajectory.
  Confidence intervals use the stationary bootstrap (Politis & Romano, 1994), with
  the block length chosen as in Politis & White (2004), because consecutive scores
  are not independent.
- Poses and their covariances follow the conventions of Solà, Deray & Atchuthan
  (2018) and Barfoot (2017).

.. toctree::
   :maxdepth: 2
   :caption: Metrics

   metrics

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
