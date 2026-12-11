# Split-cylinder LCE actuation

`lce_split_cylinder.cpp` uses `split_cylinder.g` and the reference twist from
`lce_constraint.csv` for a three-dimensional, quasistatic, finite-deformation
temperature-ramp simulation:

- Element attribute **1** is passive elastic material. It uses the thermotropic
  model's elastic law with `Smax = 0` and zero ordinary thermal expansion,
  regardless of the selected active model.
- Element attribute **2** is the active material, selected with `--lce-model`:
  `thermotropic` (the default `ThermomechanicalLCE` from `thermoelastic_material.hpp`)
  or `zhang` (`ThermomechanicalZhangLCE` from `zhang_lce_material.hpp`).
- Every displacement component is fixed on the boundary faces at the minimum
  reference z coordinate. All other external faces are traction-free.
- A spatially uniform temperature increases linearly from **300 K to 400 K**
  over **100 increments**, after writing the initial equilibrium at time zero.
  The default ramp duration is 1. This is prescribed temperature, not a heat
  conduction solve; duration only parameterizes the quasistatic loading path.

The supplied mesh has 50,964 HEX8 elements split equally between the negative-x
passive half and positive-x active half, with shared interface nodes. Its z range
is [-32.5, 32.5]. Because the Exodus file has no sidesets, the driver generates
the exterior boundary before partitioning and selects the 124 bottom faces
geometrically; it does not assume a boundary attribute identifies the bottom.

The director defaults to **z**, so heating contracts the active material along
the cylinder axis and expands it transversely. Bonding to the passive material
creates differential strain and can bend the cylinder. Both materials start
stress-free in the transformed geometry: the LCE reference temperature `T0` is set
to the low ramp temperature, rather than the material class's high-temperature
default.

The thermotropic material defaults are Young's modulus 100, Poisson's ratio 0.45,
maximum order parameter 0.6, transition temperature 350 K, transition width
10 K, and coupling 0.4. These are example parameters, not a calibrated material;
use consistent mesh-length and stress units. The passive stiffness initially
matches the active stiffness. Displacement and temperature use first-order H1
elements, without additional mesh refinement.
Self-contact is not included, so configurations in which the actuated cylinder
intersects itself require additional contact modeling.

## Zhang model

`--lce-model zhang` selects the constitutive law supplied for Li and Zhang,
"Arbitrary curvature programming of thermo-active liquid crystal elastomer via
topology optimization," *CMAME* 417 (2023), 116393. No LiDO dependency is required.
The supplied constructor has no numeric defaults; this example uses density 1,
shear modulus `100 / (2 * (1 + 0.45))` (about 34.48), bulk modulus
`100 / (3 * (1 - 2 * 0.45))` (about 333.33), and `omega = 0.4`.
These are illustrative example values, not a calibration from the paper.
`omega` is distinct from the thermotropic model's `alpha`, despite both using 0.4.

Zhang's law takes an order parameter, so the temperature adapter uses the existing
example's transition law:

```text
S(T) = 0.6 / (1 + exp(2 * (T - 350) / 10))
S0 = S(low_temperature)
```

This sets the initial geometry stress-free for the Zhang model as well.
`--director-axis` selects the same fixed reference direction for either model:
the Zhang angles `(gamma, eta)` are `(0, 0)` for x, `(pi/2, 0)` for y, and
`(0, pi/2)` for z. The adapter returns **first Piola-Kirchhoff stress**, not
Cauchy stress; the existing output system performs the Cauchy conversion.
The supplied strain energy is retained without a constant reference-energy shift.
The passive block and `--passive-stiffness-ratio` remain unchanged: the ratio
scales passive Young's modulus relative to 100, not the Zhang anisotropic tangent.
All constitutive settings use defaults; there are no extra material-parameter flags.

## Reference twist

Before distributing the mesh or creating finite-element fields, the driver reads
the `rest_arclength` and `theta` columns from `lce_constraint.csv`. Column order
does not matter; other columns are ignored. The file must be plain, unquoted CSV
with at least two finite samples and strictly increasing `rest_arclength`.

Angles are interpreted as **radians** and unwrapped across multiples of 2 pi
before constructing a shape-preserving cubic Hermite spline (`smith::PchipData`).
Adjacent samples should resolve angle changes to less than pi radians. This
gives a continuously differentiable angle profile without overshooting sampled
extrema. The first-order mesh remains a piecewise approximation to this smooth
transformation.

The CSV interval is mapped across the full cylinder height:

```text
s(z) = s_min + (s_max - s_min) * (z - z_min) / (z_max - z_min)
angle = theta_scale * spline(s(z))
x_new = cos(angle) * x - sin(angle) * y
y_new = sin(angle) * x + cos(angle) * y
z_new = z
```

For the supplied data, `s_min = 0.0627174323` and `s_max = 62.6552080964`
map to `z_min = -32.5` and `z_max = 32.5`. This explicitly stretches the sampled
profile to the 65-unit cylinder, rather than extrapolating beyond the CSV or
changing the cylinder length. Rotation is about the reference z axis, with a
positive angle rotating +x toward +y. Angles are absolute rotations of the
original split plane; the bottom cross-section is also rotated by its CSV angle.

Every cross-section, including the shared passive/active interface, rotates
together. Material attributes and connectivity remain unchanged; after twisting,
the material halves are no longer identified by the sign of the global x
coordinate. Radii and z coordinates are preserved at mesh nodes. The bottom
remains fixed in its transformed reference position, and the LCE director stays
along z. This is **reference geometry**, not an imposed torsional displacement or
an initial stress.

### Theta scaling

`--theta-scale` multiplies the entire reference angle profile, including the
bottom cross-section. Its default is **1**, preserving the original geometry;
**0** removes the reference twist, and negative values reverse the rotation.
The scale must be finite and must not overflow the sampled angles. Scaling is
applied after angle unwrapping and PCHIP interpolation, without wrapping the
scaled angles again. Arc lengths, material parameters, and the axial director
are unchanged. Large scales may require a finer axial mesh to resolve the twist.

For the no-contact input, `no_contact_theta.csv` in the project root already
contains `atan2(kappa2, kappa1)` in radians, with the two zero-curvature endpoint
angles extended from their nearest interior samples. Thus `--theta-scale` gives
`theta = scale * atan2(kappa2, kappa1)` at the interior input samples without
editing or regenerating the CSV. This scales the absolute angle, not just its
variation relative to the bottom angle, and does not scale curvature magnitude.

For example, run a 10% angle reduction from the project root:

```bash
build_dir=build-rzwhippet-toss_4_x86_64_ib-llvm@19.1.3-release
scale=0.9
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 flux run -n 16 -c 1 \
  "$build_dir/examples/lce_split_cylinder" \
  --lce-model zhang --theta-csv no_contact_theta.csv --theta-scale "$scale" \
  --low-temperature 300 --high-temperature 400 --steps 400 \
  --output-prefix "no_contact_zhang_scale_${scale}"
```

Change `scale` for each perturbation and use a distinct output prefix to avoid
overwriting results. The startup log records the scale and the scaled endpoint
rotations. Scale **1** is the baseline for comparison.

## Build and run

On a compute node, using your configured Smith build directory:

```bash
cmake --build <build-dir> --target lce_split_cylinder -j
<build-dir>/examples/lce_split_cylinder
```

To choose the active model explicitly (omitting the option keeps `thermotropic`):

```bash
<build-dir>/examples/lce_split_cylinder --lce-model thermotropic
<build-dir>/examples/lce_split_cylinder --lce-model zhang --output-prefix cylinder_zhang
```

The default mesh and theta CSV paths refer to this source tree, so running from
another working directory is supported. To use another copy of the inputs or
change the ramp:

```bash
<build-dir>/examples/lce_split_cylinder \
  --mesh /path/to/split_cylinder.g \
  --theta-csv /path/to/lce_constraint.csv \
  --low-temperature 300 --high-temperature 410 \
  --ramp-duration 1 --steps 110 \
  --passive-stiffness-ratio 1 --director-axis 2 \
  --output-prefix cylinder_actuation
```

`--director-axis` accepts 0 (x), 1 (y), or 2 (z). `--help` lists all options.
Use a ramp spanning the transition near 350 K to observe substantial actuation;
increase `--steps` if larger temperature increments fail to converge. The driver
stops with an error rather than writing an unconverged mechanical equilibrium. A build
with MFEM's NetCDF/Exodus mesh support is required.

## Output and smoke test

- `lce_split_cylinder_paraview/`: initial state and every heated equilibrium,
  including displacement, temperature, and Cauchy stress. Open the `.pvd` file
  in ParaView and apply **Warp By Vector** using displacement.
- `lce_split_cylinder.csv`: cycle, time, prescribed temperature, and the global
  minimum/maximum displacement in each coordinate direction.

Output paths are relative to the working directory unless an absolute
`--output-prefix` is given. Its parent directory must already exist.

With tests enabled, a short two-increment 300–301 K smoke test exercises mesh loading
and converged stepping without attempting the full actuation or asserting the
physical response:

```bash
ctest --test-dir <build-dir> -R '^lce_split_cylinder_smoke$' --output-on-failure
ctest --test-dir <build-dir> -R '^lce_split_cylinder_zhang_smoke$' --output-on-failure
```

The focused `test_cylinder_twist` unit tests cover CSV validation, angle unwrapping,
spline interpolation, and the cross-section transformation:

```bash
ctest --test-dir <build-dir> -R '^test_cylinder_twist' --output-on-failure
```

`test_zhang_lce_material` checks the energy/stress relation, automatic-differentiation
tangents, frame indifference, volumetric response, stress-free initialization,
director selection, and temperature sensitivity:

```bash
ctest --test-dir <build-dir> -R '^test_zhang_lce_material' --output-on-failure
```
