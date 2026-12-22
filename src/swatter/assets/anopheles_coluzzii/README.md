# Anopheles coluzzii standalone SI body

`model.xml` is a passive MuJoCo model with two articulated wings. It loads independently of Flybody, control policies and sensors. Rebuild the XML and triangulated wing mesh from the supplied source files with:

```sh
uv run --locked python src/swatter/assets/anopheles_coluzzii/build_model.py
```

The builder requires Python `mujoco` (validated with MuJoCo 4.0.1). All model coordinates and masses use SI units (m, kg). The supplied `source/mosquito_geo.yaml` provides initial body dimensions and wing span/chord; `source/acoluzzii_wing.csv` supplies the ordered normalized contour. The builder affinely maps the contour bounds (2.84764754595 by 0.808633136457 normalized units) to a 2.5 mm span and 0.5 mm maximum chord, triangulates it as a 398-triangle fan, and places symmetric left/right meshes at the thorax hinges.

The source files include the [GNU LGPL v3](source/LICENCE.txt) and the [GNU GPL v3](source/COPYING). The source files come from FLiTrak3D by Antoine Cribellier at commit b5ceb9dfb1ac285e43b56fa68a862cc10c758883. [Skeleton](https://git.wur.nl/cribe001/flitrak3d/-/blob/b5ceb9dfb1ac285e43b56fa68a862cc10c758883/data/mosquito_escapes/initial_parameters/mosquito_geo.yaml) · [Wing outline](https://git.wur.nl/cribe001/flitrak3d/-/blob/b5ceb9dfb1ac285e43b56fa68a862cc10c758883/data/mosquito_escapes/acoluzzii_wing.csv)

The total mass of 1.23 mg follows the mean reported for 31 unfed female *Anopheles coluzzii* by [Muijres et al. (2017)](https://pubmed.ncbi.nlm.nih.gov/29046418/), *Journal of Experimental Biology*, DOI 10.1242/jeb.163402. The intended segment masses are engineering estimates. They assign 0.62 mg to the thorax, 0.32 mg to the head including eyes and antennae, 0.20 mg to the abdomen, 0.005 mg to the proboscis, 0.04 mg to both wings and 0.09 mg to the legs. MuJoCo scales the total to 1.23 mg with `settotalmass`. The archived proboscis value differs from the intended value as explained below.

The body is rigid at the thorax: head, proboscis, and abdomen are fixed geometry. Each wing has three rotational joints. The six legs are rigid, segmented visual geometry; only the distal tibiae collide with the ground. Insect self-collision is disabled. This model is for visualization and passive rigid-body simulation, not validated aerodynamic or biological dynamics.

**Mass correction for wingbeat trials.** The archived XML and its builder encode the proboscis as `0.000005` kg (5 mg before total-mass normalization). The intended 0.005 mg is `0.000000005` kg. Both versions compile to 1.23 mg total, with different centers of mass. `tools/wingbeat_public_hover.py --correct-proboscis` applies the intended mass before compilation. See the [wingbeat trial code](../../../../tools/wingbeat_public_hover.py) for this option.
