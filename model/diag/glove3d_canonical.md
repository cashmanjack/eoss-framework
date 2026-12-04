# Glove 3D: why the rebuild differed, and the canonical copy (2026-12-04, tethys; F616)

- Source identical: the GloVe zip and the UCI road zip downloaded on tethys have the sha256 of triton's manifest.
- Cause: NumPy's bundled OpenBLAS picks kernels by CPU model. tethys (Xeon w7-3445) gets the SkylakeX kernels; with them 4 of the 3.6 million float32 values of the PCA projection differ (largest difference 3e-11). OPENBLAS_CORETYPE=Haswell or Zen reproduces the committed file exactly; Prescott and Sandybridge give two other files. The system numpy 1.21 (python -I) gives yet others under its default. Triton's own CPU and kernels were not inspected.
- Canonical copy (home, shared by all machines, not in git): ~/shared_datasets/canonical/arkR_glove3d.txt.gz and arkRc_glove3d.csv.gz, SHA256SUMS beside them.
  - arkR_glove3d.txt  e397e84a5a9b (first 12; full value in SHA256SUMS)
  - arkRc_glove3d.csv a4f46df8e047 (first 12; full value in SHA256SUMS)
- Use the copy; do not rebuild. model/diag/prep_tethys.py now sets OPENBLAS_CORETYPE=Haswell, and with TrueKNN's repository file as 3droad.csv (609cb1fba126, vani-nag/OWLRayTracing samples/s01-trueknn/Dataset; the UCI original is a different file) all 11 fair table input files match their committed hashes.
- F612 (density boxes) used the earlier Glove build, which differs in those 4 values.
