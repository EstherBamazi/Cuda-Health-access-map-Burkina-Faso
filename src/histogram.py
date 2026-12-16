"""GPU histogram, sum and scan: population per 1 km distance band (per-block
shared histogram + cuda.atomic.add), total population, cumulative sum over
bands -> shares within 5, 10 and 20 km.

Owner: Fatim · Reviewer: Ramzi
Input: data/prepared/prepared_<grid>.npz (written by src/prepare.py).
"""
