Meander Symmetry Index Tool

This project provides a Python-based workflow for analyzing meandering river channel dynamics using historical channel centerlines. It implements the method of Ahmed & Constantine (2019) to calculate the Meander Symmetry Index (σ), a measure of bend evolution that distinguishes between upstream rotation, downstream rotation, and extension.

The tool accepts four inputs:

Centerline at time t₀ (shapefile)
Centerline at time t₁ (shapefile)
Bend apex points (shapefile)
Valley axis line (shapefile)

From these, it computes:

`meander_symmetry_results.csv`: symmetry index values with interpretation (upstream rotation, extension, downstream rotation, undefined) per bend
`eroded_meanders.shp`: polygons of eroded/deposited areas with σ values and classifications
`meander_inflections.shp`: inflection points along the centerline
`reflection_points.shp`: intersections of the valley line with channel centerlines

This workflow is designed for reproducibility and GIS integration, producing outputs that can be visualized in QGIS/ArcGIS or used for further geomorphological analysis. The inclusion of both numeric values and categorical interpretations makes it easier to evaluate bend evolution processes directly
