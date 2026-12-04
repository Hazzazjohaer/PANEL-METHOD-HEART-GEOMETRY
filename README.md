# Panel Methods for a Heart-Shaped Body

Python implementation of the constant-strength source and vortex panel methods
(Hess and Smith, 1967) for 2D incompressible potential flow around a heart-shaped
geometry at zero angle of attack. The source method is solved on the complete body
and the vortex method on the upper half, using symmetry. Surface pressure
coefficients are validated against XFOIL (Drela, 1989).

## Key results

| Check | Result |
|---|---|
| Stagnation Cp | 1.0000 (matches theory) |
| Source method vs XFOIL, Cp RMSE (cusp excluded) | 0.0838 |
| Vortex method vs XFOIL, Cp RMSE (20 panels, upper half) | 0.212 |
| No-penetration residual | about 1e-14 |
| CL and total circulation | 0 (as symmetry requires) |

## Outputs
- Streamlines and velocity field
- Pressure field (p - p_inf)
- Surface Cp compared with XFOIL
- Cp vector plots for both methods
<img width="2000" height="1200" alt="02_spm_streamlines_velocity" src="https://github.com/user-attachments/assets/fa753b38-96a3-4ae0-9b94-61cfb97471b4" />
<img width="2000" height="1200" alt="06_spm_surface_cp_vs_xfoil" src="https://github.com/user-attachments/assets/5cc79b14-c74a-44f0-8464-a662b8ce0cc4" />

## Known limitation
The two surfaces meet tangentially at the cleft, forming a cusp. This is a singular
case for first-order panel methods, so Cp diverges locally and CD is 0.157 instead of
0. Away from the cusp, Cp min converges to about -5.01 as panels are added. A
convergence study is included. Resolving the cusp would need linear-strength panels.

## Run
`pip install -r requirements.txt`, then `python heart_project.py`
(requires NumPy and Matplotlib; XFOIL is optional and must be downloaded separately).

## Acknowledgements
Course project. Helper routines were supplied by the course instructor and are not
included. XFOIL is by M. Drela (MIT).
