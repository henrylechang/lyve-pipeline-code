# Development sources

The implementation calls the installed libraries below. Third-party libraries and
ilastik are installed separately and retain their own licenses. The ilastik model
is supplied through the private repository; ilastik itself is installed separately.

1. **Sato et al. (2000), “TEASAR: Tree-Structure Extraction Algorithm for Accurate
   and Robust Skeletons.”** Pacific Conference on Computer Graphics and Applications,
   pp. 281–287 and 449. [DOI: 10.1109/PCCGA.2000.883951](https://doi.org/10.1109/PCCGA.2000.883951).
   Basis for distance-guided path extraction and suppression around existing paths.

2. **Kimimaro 5.9.0**, William Silversmith and contributors.
   [Repository and API](https://github.com/seung-lab/kimimaro) ·
   [Pinned package](https://pypi.org/project/kimimaro/5.9.0/) ·
   [Parameter explanation](https://github.com/seung-lab/kimimaro/wiki/Intuition-for-Setting-Parameters-const-and-scale).
   Used directly for native-resolution 2D TEASAR. `extra_targets_after` adds
   requested in-mask paths after the ordinary tree; `trace.py` sets vertex radii
   from the distance-to-background field. Graph edges define length and connectivity.
   The requirements file pins the implementation; repository `master` links can change.

3. **Berg et al. (2019), “ilastik: interactive machine learning for (bio)image analysis.”**
   Nature Methods 16, 1226–1232. [DOI: 10.1038/s41592-019-0582-9](https://doi.org/10.1038/s41592-019-0582-9).
   [Pixel classification](https://www.ilastik.org/documentation/pixelclassification/pixelclassification) ·
   [Headless processing](https://www.ilastik.org/documentation/basics/headless).
   Used for the trained two-class LYVE/background model and read-only label export.

4. **scikit-image**: [region measurements](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops)
   and [isotropic closing](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.isotropic_closing).
   Used for area, convex-outline circularity, eccentricity, solidity and mask repair.

5. **SciPy**: [PCHIP](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html),
   [distance transform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html),
   [connected components](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.connected_components.html).
   Used for the manual curve, distance-based mask cleanup and skeleton graph components.

6. **Arganda-Carreras and AnalyzeSkeleton contributors.**
   [AnalyzeSkeleton documentation](https://imagej.net/plugins/analyze-skeleton/).
   Background for endpoint/junction/branch terminology. This pipeline counts graph
   nodes and paths directly; it does not reproduce AnalyzeSkeleton's voxel-clustering conventions.

## Project-specific choices

The 2 µm contact band, minimum 5 µm contact span, vessel-radius connection test,
one-added-path-per-component rule, 50 µm disconnected-skeleton cutoff, mask-cleanup
thresholds and manual boundary are empirical choices reviewed on these images.
They are not published or independently validated biological thresholds.

A component already represented at the boundary receives no additional path.
Boundary additions preserve the ordinary TEASAR edges. Subsequent skeleton cleanup
removes only whole components shorter than the configured total graph-edge length.
All counts and lengths are recalculated from the retained graph. Mask area is unchanged.
