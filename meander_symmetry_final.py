"""
meander_symmetry_final.py

Calculate meander symmetry index (σ) per meander between two centerlines (t0, t1),
given apex points and a valley-line polyline.

Outputs:
 - meander_symmetry_results.csv
 - eroded_meanders.shp (polygon per meander, with σ, up_area, down_area, classification)
 - meander_inflections.shp (points)
 - reflection_points.shp (points)

Dependencies:
 - geopandas
 - shapely
 - numpy
 - pandas
 - pyproj
"""

import argparse
import math
import os
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split, linemerge, unary_union
from shapely.affinity import rotate
from pyproj import CRS

warnings.filterwarnings("ignore", category=UserWarning)

# Creating geometric functions

def ensure_single_linestring(geom):
    """Return a single LineString from a geometry (merge if MultiLineString)."""
    if geom is None:
        return None
    if geom.geom_type == "LineString":
        return geom
    if geom.geom_type == "MultiLineString":
        merged = linemerge(geom)
        if merged.geom_type == "LineString":
            return merged
        parts = list(geom)
        parts.sort(key=lambda g: g.length, reverse=True)
        return parts[0]
    if geom.geom_type == "Polygon":
        return LineString(geom.exterior.coords)
    raise ValueError(f"Unsupported geometry type {geom.geom_type} for centerline.")


def resample_linestring(ls, step=1.0):
    """Resample LineString vertices at spacing ~step (units = CRS units)."""
    length = ls.length
    if length == 0:
        return []
    if step <= 0:
        return [Point(c) for c in ls.coords]
    n = max(2, int(math.ceil(length / step)) + 1)
    pts = [ls.interpolate(distance) for distance in np.linspace(0, length, n)]
    return pts


def compute_inflection_points(linestring, sample_step=None):
    """
    Find inflection points along input LineString by curvature sign changes.
    Returns shapely Points (start, end, and flips).
    """
    ls = ensure_single_linestring(linestring)
    if sample_step is None:
        sample_step = max(ls.length / 500.0, 1.0)
    pts = resample_linestring(ls, step=sample_step)
    coords = [(p.x, p.y) for p in pts]
    signs = []
    for i in range(1, len(coords) - 1):
        x0, y0 = coords[i - 1]
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        v1 = (x1 - x0, y1 - y0)
        v2 = (x2 - x1, y2 - y0)
        cross_z = v1[0] * v2[1] - v1[1] * v2[0]
        signs.append(np.sign(cross_z))
    inflections_idx = [0]
    for i in range(len(signs) - 1):
        if signs[i] == 0 or signs[i + 1] == 0:
            continue
        if signs[i] * signs[i + 1] < 0:
            inflections_idx.append(i + 1)
    inflections_idx.append(len(coords) - 1)
    inflections_idx = sorted(set(inflections_idx))
    return [Point(coords[i]) for i in inflections_idx]


def nearest_point_on_linestring(linestring, pt):
    """Return point on linestring nearest to pt and its projection distance."""
    ls = ensure_single_linestring(linestring)
    proj = ls.project(pt)
    return ls.interpolate(proj), proj


def make_long_cutline_at_point(linestring, pt, length=1e5):
    """Create a long cut line through pt using tangent direction of the line."""
    ls = ensure_single_linestring(linestring)
    proj = ls.project(pt)
    delta = min(1.0, ls.length * 1e-3)
    p0 = ls.interpolate(max(0.0, proj - delta))
    p1 = ls.interpolate(min(ls.length, proj + delta))
    dx = p1.x - p0.x
    dy = p1.y - p0.y
    mag = math.hypot(dx, dy)
    if mag == 0:
        dx, dy, mag = 1.0, 0.0, 1.0
    ux, uy = dx / mag, dy / mag
    p_a = Point(pt.x - ux * length, pt.y - uy * length)
    p_b = Point(pt.x + ux * length, pt.y + uy * length)
    return LineString([p_a, p_b])


def split_polygon_with_line(poly, cutline):
    try:
        res = split(poly, cutline)
        return [p for p in res if isinstance(p, Polygon) and (p.area > 0)]
    except Exception:
        return [poly]


def estimate_channel_width(center_t0_ls, center_t1_ls):
    """Estimate channel width from median distance between two centerlines."""
    ls0 = ensure_single_linestring(center_t0_ls)
    ls1 = ensure_single_linestring(center_t1_ls)
    N = 200
    distances = []
    for frac in np.linspace(0, 1, N):
        p = ls0.interpolate(frac * ls0.length)
        proj = ls1.project(p)
        q = ls1.interpolate(proj)
        distances.append(p.distance(q))
    med = np.median(distances)
    if med <= 0.5:
        return 20.0
    return max(5.0, med)


def compute_eroded_polygon_for_meander(buffered_t0, buffered_t1, meander_slice_polygon):
    """Compute eroded/deposited area clipped to the meander slice polygon."""
    sym = buffered_t0.symmetric_difference(buffered_t1)
    eroded = sym.intersection(meander_slice_polygon)
    if eroded.is_empty:
        return None
    return eroded


def classify_sigma(sigma):
    """Classify σ using Ahmed & Constantine (2019)."""
    if sigma is None or (isinstance(sigma, float) and np.isnan(sigma)):
        return "undefined"
    if sigma < 0.90:
        return "upstream_rotation"
    if sigma <= 1.05:
        return "extension"
    return "downstream_rotation"

# Creating processing functions

def run_processing(centerfile_t0, centerfile_t1, apexfile, valleyfile,
                   channel_width=None, sampling_step=None, outdir="."):
    g0 = gpd.read_file(centerfile_t0)
    g1 = gpd.read_file(centerfile_t1)
    ap = gpd.read_file(apexfile)
    vl = gpd.read_file(valleyfile)

    def get_primary_line(gdf, name):
        if len(gdf) == 0:
            raise ValueError(f"No geometries in {name}")
        gdf = gdf.copy()
        gdf["len_tmp"] = gdf.geometry.length
        gdf = gdf.sort_values("len_tmp", ascending=False)
        return ensure_single_linestring(gdf.iloc[0].geometry)

    if g0.crs is None:
        raise ValueError("centerline_t0 has no CRS.")
    if CRS(g0.crs).is_geographic:
        centroid = g0.unary_union.centroid
        lon, lat = centroid.x, centroid.y
        utm_zone = int((lon + 180) / 6) + 1
        epsg = 32600 + utm_zone if lat >= 0 else 32700 + utm_zone
        print(f"Reprojecting all inputs to EPSG:{epsg}")
        g0 = g0.to_crs(epsg)
        g1 = g1.to_crs(epsg)
        ap = ap.to_crs(epsg)
        vl = vl.to_crs(epsg)

    ls0 = get_primary_line(g0, "centerline_t0")
    ls1 = get_primary_line(g1, "centerline_t1")
    valley = get_primary_line(vl, "valley_line")

    sample_step = sampling_step or max(ls0.length / 500.0, 1.0)
    inflection_pts = compute_inflection_points(ls0, sample_step=sample_step)
    inflection_gdf = gpd.GeoDataFrame({"geometry": inflection_pts}, crs=g0.crs)
    inflection_gdf["order"] = range(len(inflection_gdf))
    inflection_gdf.to_file(os.path.join(outdir, "meander_inflections.shp"))

    ref_pts_t0 = ls0.intersection(valley)
    ref_pts_t1 = ls1.intersection(valley)
    ref_list = []
    for inter in [ref_pts_t0, ref_pts_t1]:
        if inter.is_empty:
            continue
        if inter.geom_type == "Point":
            ref_list.append(inter)
        elif inter.geom_type == "MultiPoint":
            ref_list.extend(list(inter.geoms))
    ref_gdf = gpd.GeoDataFrame({"geometry": ref_list}, crs=g0.crs)
    ref_gdf.to_file(os.path.join(outdir, "reflection_points.shp"))

    if channel_width is None:
        channel_width = estimate_channel_width(ls0, ls1)
        print(f"Estimated channel width = {channel_width:.1f} m")
    half_w = channel_width / 2.0

    buffer_t0 = ls0.buffer(half_w, cap_style=2, join_style=2)
    buffer_t1 = ls1.buffer(half_w, cap_style=2, join_style=2)
    buffered_t0 = unary_union(buffer_t0)
    buffered_t1 = unary_union(buffer_t1)

    results = []
    eroded_polys = []
    inf_along = [(ls0.project(p), p) for p in inflection_pts]
    inf_along.sort(key=lambda x: x[0])
    segments = []
    for i in range(len(inf_along) - 1):
        a_proj, a_pt = inf_along[i]
        b_proj, b_pt = inf_along[i + 1]
        if (b_proj - a_proj) < 1e-6:
            continue
        segments.append((a_proj, b_proj, a_pt, b_pt))

    apex_on_line = []
    for idx, row in ap.iterrows():
        p = row.geometry
        online_pt, proj = nearest_point_on_linestring(ls0, p)
        apex_on_line.append({"apex_point": online_pt, "proj": proj})

    for seg_idx, (a_proj, b_proj, a_pt, b_pt) in enumerate(segments):
        start = ls0.interpolate(a_proj)
        end = ls0.interpolate(b_proj)
        subcoords = [ls0.interpolate(frac * ls0.length).coords[0]
                     for frac in np.linspace(a_proj / ls0.length, b_proj / ls0.length, 10)]
        subline = LineString(subcoords)
        meander_strip = subline.buffer(channel_width * 10, cap_style=2)

        eroded = compute_eroded_polygon_for_meander(buffered_t0, buffered_t1, meander_strip)
        if eroded is None or eroded.is_empty:
            results.append({
                "meander_id": seg_idx, "up_area": 0.0, "down_area": 0.0,
                "sigma": np.nan, "classification": "undefined", "status": "no_eroded_area"
            })
            continue

        candidate_apex = min(apex_on_line, key=lambda a: abs(a["proj"] - 0.5*(a_proj+b_proj)))
        apex_point = candidate_apex["apex_point"]
        apex_proj = candidate_apex["proj"]

        cutline = make_long_cutline_at_point(ls0, apex_point, length=max(2000.0, ls0.length*0.5))
        parts = split_polygon_with_line(eroded, cutline)
        if len(parts) == 1:
            perp = rotate(cutline, 90, origin=apex_point)
            parts = split_polygon_with_line(eroded, perp)

        up_area, down_area = 0.0, 0.0
        for p in parts:
            if not isinstance(p, Polygon):
                continue
            _, cproj = nearest_point_on_linestring(ls0, p.centroid)
            if cproj < apex_proj:
                up_area += p.area
            else:
                down_area += p.area

        if up_area == 0 and down_area == 0:
            results.append({
                "meander_id": seg_idx, "up_area": 0.0, "down_area": 0.0,
                "sigma": np.nan, "classification": "undefined", "status": "split_failed"
            })
            continue

        sigma = float("inf") if up_area == 0 and down_area > 0 else (down_area / up_area if up_area > 0 else np.nan)
        classification = classify_sigma(sigma)

        eroded_polys.append({
            "meander_id": seg_idx, "geometry": eroded,
            "up_area": up_area, "down_area": down_area,
            "sigma": sigma, "classification": classification
        })
        results.append({
            "meander_id": seg_idx, "up_area": up_area, "down_area": down_area,
            "sigma": sigma, "classification": classification, "status": "ok"
        })

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(outdir, "meander_symmetry_results.csv"), index=False)
    if len(eroded_polys) > 0:
        eroded_gdf = gpd.GeoDataFrame(eroded_polys, crs=g0.crs)
        eroded_gdf.to_file(os.path.join(outdir, "eroded_meanders.shp"))
    print("Processing complete. Outputs written to:", os.path.abspath(outdir))
    return res_df, inflection_gdf


# Command Line Interface

def main():
    parser = argparse.ArgumentParser(description="Compute meander symmetry index (σ).")
    parser.add_argument("--centerline_t0", required=True, help="Centerline shapefile at t0")
    parser.add_argument("--centerline_t1", required=True, help="Centerline shapefile at t1")
    parser.add_argument("--apex_points", required=True, help="Shapefile of bend apex points (t0)")
    parser.add_argument("--valley_line", required=True, help="Shapefile with valley line")
    parser.add_argument("--channel_width", type=float, default=None, help="Channel width in meters (optional)")
    parser.add_argument("--sampling_step", type=float, default=None, help="Sampling step for inflection detection")
    parser.add_argument("--outdir", default=".", help="Output directory")
    args = parser.parse_args()

    run_processing(args.centerline_t0, args.centerline_t1,
                   args.apex_points, args.valley_line,
                   channel_width=args.channel_width,
                   sampling_step=args.sampling_step,
                   outdir=args.outdir)


if __name__ == "__main__":
    main()
