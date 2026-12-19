# Fixtures from DiffCG v0.1

Copied unchanged from the v0.1 examples (`git show v0.1.0:example/...`). Used for reader tests and the
polystyrene regression (design section 16).

| Path | Content | Units / format |
|---|---|---|
| `polystyrene/T{300,400,500,600}/PS.data` | 1-bead-per-monomer polystyrene: 500 beads in 50 chains of 10, 450 bonds, 400 angles; 1 atom, bond and angle type | LAMMPS data (`write_data`), Å; mass 104.0 |
| `polystyrene/T*/nb_smoothed.dist.tgt` | target non-bonded RDF, r = 0–2.3 nm in 0.001 nm steps | columns r, value, flag (VOTCA-style) |
| `polystyrene/T*/bondAA_smooth.dist.tgt` | target bond-length distribution, 0–1.0 nm | same |
| `polystyrene/T*/angleAAA.dist.tgt` | target angle distribution, 0–π | same, rad |
| `polystyrene/T*/dihedralAAAA.dist.tgt` | target dihedral distribution, −π–π | same, rad |
| `polystyrene/polymer/{bond,angle,dihedral}.csv` | bonded index lists (450 bonds, 400 angles, 350 dihedrals), 1-based | tab-separated |
| `spce_water/SPCE_water.data` | SPC/E water, 300 molecules (900 atoms) | LAMMPS data, Å |
| `spce_water/SPCE_water_oxygen.data` | the oxygen-only 1-bead mapping, 300 beads, box 2.08 nm | LAMMPS data, Å |
| `spce_water/water_oo_rdf.dat` | target O–O RDF, 300 bins up to 1.0 nm, 201 frames | columns r (nm), g |
| `spce_water/oxygen.adf` | neighbour-angle distribution, 361 rows | LAMMPS `fix ave/time` output of `compute adf` |
