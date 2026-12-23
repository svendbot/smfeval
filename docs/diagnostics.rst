Diagnostics and caveats
=======================

The report ends with **diagnoses**. Each one says what was measured and what is
worth checking. It names a cause only where a measurement separates it from the
alternatives, so an over-confident filter is reported as such, without a guess
at which noise term is to blame.

Track-frame bias vs variance
----------------------------

Windowed translation error is split into a systematic **bias** and a random
**variance** along track-frame axes (along / cross / vertical). The reported

.. math::

   \text{bias\_fraction} = \frac{\lVert \text{bias} \rVert^2}{\mathrm{MSE}}

says whether the error is a fixable offset (close to 1) or irreducible noise
(close to 0), and the dominant axis localises the channel:

- **vertical** — gravity alignment or initial attitude;
- **along** — scale or time-offset (grows with speed);
- **cross** — a lateral extrinsic or heading error.

A few windows of slowly drifting errors also lean one way. The offset is
therefore reported only when it is also significant (``bias_p`` below 0.01), with
at most as many independent samples as windows fit end to end. On a run shorter
than three windows nothing can be said.

Uniform or uneven excess
------------------------

One covariance scale error multiplies the mean and the median NEES alike. Their
ratio, over its :math:`\chi^2_3` value, is ``tail_ratio``: 1 when a single factor
explains the errors, larger when some poses are much worse than the rest.
``heavy_tailed`` tests it against its sampling noise. Multiplying every covariance
by :math:`k` helps in the first case and leaves most poses under-confident in the
second. A Student-t belief (``--student-t``) scores better in both, so a better
score alone does not show heavy tails.

Alignment error
---------------

The scores treat the fitted alignment as exact. ``sigma_ratio`` estimates its
error at the scored poses, in units of the stated sigma. An alignment fitted on a
short prefix (``--n_to_align``) can be metres off further along and make an honest
filter look badly over-confident, so prefer fitting on all poses unless the prefix
is long and has turns in it.

Synchronization risk
--------------------

Nearest-neighbour timestamp matching can leave slop between an estimate pose and
its reference partner. The sync-risk score

.. math::

   r = \frac{\lVert v_\mathrm{ref} \rVert \, |\Delta t|}{\sigma_\mathrm{trans}}

measures the position error that slop induces, relative to the belief's own
translation sigma; pairs above :math:`\sim 0.3` are flagged. The slip adds to the
error and looks like over-confidence, so when many pairs fire, re-score with
``--sync=interpolate_ref`` (a GP on :math:`SE(3)` queried at each estimate
timestamp). Estimates that fall inside a reference gap
longer than 2.2 kernel length scales are dropped, not interpolated; for a
reference slower than about 5 Hz raise ``--sync_length_scale`` to match.

Reading the confidence intervals
--------------------------------

Scores are evaluated prequentially, so the per-step series is autocorrelated:
drift accumulates, and regimes (loop closure, degeneracy exit) persist for many
frames. An iid bootstrap therefore under-covers. ``smfeval`` reports each
aggregate with a **stationary bootstrap** interval (Politis & Romano 1994) and
prints the mean **block length** (Politis & White 2004) next to it. The block
length is a temporal-dependence diagnostic: a large value means few effectively
independent samples, so treat the interval — not the point estimate — as the
result.
