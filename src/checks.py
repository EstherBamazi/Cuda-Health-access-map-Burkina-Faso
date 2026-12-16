"""Checks: np.allclose(rtol=1e-5) GPU vs CPU on the 1 km grid and on a non-square
100 m crop; histogram vs np.histogram with weights.
src/distance_kernels.py already has check_against_cpu(...) for the distances.

Owner: Ramzi · Reviewer: Rayan
Input: data/prepared/prepared_<grid>.npz (written by src/prepare.py).
"""
