"""CPU baselines: vectorized NumPy brute force (chunks of 10,000 cells, np.min over
facilities) and scipy.spatial.cKDTree. Reference distances for the GPU checks.

Owner: Ramzi · Reviewer: Rayan
Input: data/prepared/prepared_<grid>.npz (written by src/prepare.py).
"""
