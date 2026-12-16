"""Where to place k new facilities: Maximal Covering Location Problem, greedy on
the GPU. Candidates = populated 1 km cells beyond 10 km of any facility; at each
step pick the candidate that covers the most uncovered population within 10 km.
Reuses the tiled pairwise distance pattern of src/distance_kernels.py, then a
weighted sum per candidate (reduction) and an argmax. Greedy >= (1 - 1/e) of optimum.

Owner: Cédric · Reviewer: Fatim
Input: data/prepared/prepared_<grid>.npz + distances from src/distance_kernels.py.
"""
