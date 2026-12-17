# CPU/GPU validation — 1 km grid

Date of validation: 2026-12-17  
Branch: `fatim`  
GPU runtime: Google Colab, NVIDIA Tesla T4  
Input: repository's prepared 1 km grid and `distances_1km.npy`.

## Functional validation

Commands executed:

```bash
python src/histogram.py --self-test
python src/histogram.py --grid 1km --backend cpu --output-dir /content/results_cpu
python src/histogram.py --grid 1km --backend gpu --output-dir /content/results_gpu
```

Results:

- NumPy histogram, inclusive scan and access-threshold self-tests: PASS.
- CUDA histogram and inclusive scan self-tests: PASS.
- GPU histogram and prefix scan compared with the NumPy reference: PASS.
- Both backends generated the four expected deliverables:
  - `accessibility_1km.csv`
  - `accessibility_curve_1km.png`
  - `histogram_1km.png`
  - `distance_map_1km.png`

## Real-data results

| Indicator | CPU | GPU |
|---|---:|---:|
| Populated cells | 328,699 | 328,699 |
| Total population | 22,811,078.23 | 22,811,078.23 |
| Maximum distance | 87.772 km | 87.772 km |
| Population within 5 km | 8,723,143.33 (38.24%) | 8,723,143.33 (38.24%) |
| Population within 10 km | 12,057,848.21 (52.86%) | 12,057,848.21 (52.86%) |
| Population within 20 km | 16,493,861.13 (72.31%) | 16,493,861.13 (72.31%) |

The exported CPU and GPU CSV files had the same columns and number of rows. Small differences in some histogram-bin and cumulative values were observed (for example, cumulative population at 5 km: 8,723,143.33 on CPU versus 8,723,144.00 on GPU). These are consistent with floating-point accumulation differences in the GPU's float32 shared-memory atomics. The run's GPU-vs-NumPy tolerance checks passed.

## End-to-end timing

Three full-program runs were timed for each backend using Python `time.perf_counter()`, launching the script as a subprocess and including program startup, computation, and output generation.

| Run | CPU (s) | GPU (s) |
|---:|---:|---:|
| 1 | 6.015 | 10.233 |
| 2 | 7.637 | 9.647 |
| 3 | 6.040 | 8.418 |
| **Mean** | **6.564** | **9.433** |

For this 1 km workload and this end-to-end measurement, the GPU run took about 44% longer than the CPU run. This does not show that the GPU kernel itself is slower: the measurement includes CUDA initialization, transfers, process startup, and file/plot generation. Kernel-only timing with CUDA events or Numba's event timing is still needed before drawing conclusions about kernel performance.

## Conclusion and limitations

The 1 km CPU and CUDA histogram/scan pipeline passed the functional tests on a Tesla T4, and both generated the expected output files. The numerical results agree within the implemented tolerance. The end-to-end GPU run was slower in this benchmark; kernel-only timing and further profiling are recommended before optimization claims are made.

The 100 m grid was not tested in this validation. The current CUDA histogram and scan implementation has a `MAX_BINS = 256` limit, so the 100 m distance range must be checked before running it.
