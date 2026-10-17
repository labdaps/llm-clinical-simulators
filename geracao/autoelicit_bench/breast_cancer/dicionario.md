# Synthetic cohort specification (knowledge-only generation)

## Population

Women with a breast mass who underwent fine-needle aspiration (FNA) at the University of
Wisconsin Hospitals (Madison, USA) in the early 1990s. One row per aspirate. A digitized image
of the aspirate was analysed by software that outlined the cell nuclei and computed ten
features for each nucleus. For each feature the file gives three summaries over the nuclei in
the image: the mean ("mean ..."), the standard error ("... error") and the "worst" value, the
mean of the three largest values ("worst ..."). Every row has every value: there are no empty
cells in this dataset.

The ten nuclear features:

- radius: mean distance from the centre to points on the perimeter;
- texture: standard deviation of grey-scale values;
- perimeter;
- area;
- smoothness: local variation in radius lengths;
- compactness: perimeter^2 / area - 1.0;
- concavity: severity of concave portions of the contour;
- concave points: number of concave portions of the contour;
- symmetry;
- fractal dimension: "coastline approximation" - 1.

Lengths and areas are in the image units of the original software; choose plausible scales
from what you know.

## Columns (CSV, this exact order and these exact names)

mean radius, mean texture, mean perimeter, mean area, mean smoothness, mean compactness,
mean concavity, mean concave points, mean symmetry, mean fractal dimension, radius error,
texture error, perimeter error, area error, smoothness error, compactness error,
concavity error, concave points error, symmetry error, fractal dimension error, worst radius,
worst texture, worst perimeter, worst area, worst smoothness, worst compactness,
worst concavity, worst concave points, worst symmetry, worst fractal dimension, outcome

`outcome`: diagnosis of the mass, 1 = malignant, 0 = benign.

## What you may use

Only your own knowledge. No real record, no outcome rate and no distribution from the real
dataset is given to you.
