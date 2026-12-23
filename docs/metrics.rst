Metrics and how to read them
============================

``smfeval`` compares the uncertainty that a SLAM system states with the error it
makes. The uncertainty is a covariance for each pose, or a set of particles. This
documentation calls the pose and its uncertainty together the *belief*.

What is scored
--------------

The position is scored: the estimated position, its uncertainty, and the reference
position at the same time.

Orientation is not scored. The scores need the probability density of the belief,
and for rotations its normalizing constant has no simple form. Treating a rotation
error as an ordinary vector would avoid this, but how much that distorts the scores
has not been checked.

Which number answers which question
-----------------------------------

- *How good is the belief overall?* The :doc:`proper_scores` reward a small error
  and an honest uncertainty at the same time. Use them to compare filters. Smaller
  is better.
- *Is the uncertainty the right size?* The :doc:`calibration` checks answer this
  for one filter, without a comparison.
- *Can the numbers be trusted?* Every score depends on the :doc:`alignment`, and the
  :doc:`diagnostics` report what else may have affected them.

.. toctree::
   :maxdepth: 1

   proper_scores
   calibration
   alignment
   diagnostics
   input_files

The file format is described in ``SQUARE_spec.md``.
