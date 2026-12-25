---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.8
kernelspec:
  display_name: geo
  language: python
  name: python3
---

# Boalkhali Hills: Land Cover, Elevation and Population (1990–2026)

## Overview

This notebook studies the hill area in the east of **Boalkhali Upazila**, Chittagong, and compares it with the plains.

| Question | Data | Dates |
|---|---|---|
| How did land cover change? | Landsat 4/5/7/8/9, 30 m, random forest | 1990, 2000, 2026 |
| Does change depend on elevation? | The same maps, split by elevation band | 1990, 2000, 2026 |
| Did the ground surface change? | NASADEM and Copernicus GLO-30 elevation models | 2000 and about 2011–2015 |
| How did population density change? | GHS-POP 100 m grid, checked against the census | 1990–2025, with 2026 estimated |

**Elevation has no 1990 or 2026 data.** The first satellite elevation model of this area was measured in February 2000, and the freely available Copernicus model was measured between 2010 and 2015. Those are the two dates compared here. Section 6 explains how to extend this.

**What the dates mean.** Land cover maps use November to March images, when there is little cloud. The 1990 map pools two seasons either side of its date because images were scarce. The 2000 and 2026 maps pool one.

+++

## 1. Setup

You need a Google Cloud project registered for Earth Engine. Put its ID in `PROJECT`.

```{code-cell} ipython3
# %pip install -q earthengine-api geemap
```

```{code-cell} ipython3
from io import BytesIO

import ee
import geemap
import matplotlib.pyplot as plt
import pandas as pd
import requests
from matplotlib.patches import Patch
from PIL import Image

PROJECT = "your-ee-project-id"

ee.Authenticate()
ee.Initialize(project=PROJECT)
```

## 2. Upazila boundary and hill area

The boundary is the geoBoundaries upazila polygon that contains the centre of Boalkhali. The code stops if its area is more than 25% away from the published 126.46 km². If that happens, upload your own boundary as an Earth Engine asset and put its ID in `MY_BOUNDARY`.

```{code-cell} ipython3
MY_BOUNDARY = None  # e.g. "projects/your-ee-project-id/assets/boalkhali"

ADM3 = "projects/sat-io/open-datasets/geoboundaries/HPSCGS-ADM3"
PUBLISHED_KM2 = 126.46
CRS = "EPSG:32646"  # UTM zone 46N

if MY_BOUNDARY:
    aoi_fc = ee.FeatureCollection(MY_BOUNDARY)
else:
    aoi_fc = ee.FeatureCollection(ADM3).filterBounds(
        ee.Geometry.Point([91.9208, 22.3778])
    )

aoi = aoi_fc.geometry()
info = ee.Dictionary(
    {
        "polygons": aoi_fc.size(),
        "names": aoi_fc.aggregate_array("shapeName"),
        "km2": aoi.area(1).divide(1e6),
    }
).getInfo()
AOI_KM2 = info["km2"]
print(info)

if abs(AOI_KM2 - PUBLISHED_KM2) / PUBLISHED_KM2 > 0.25:
    raise ValueError(
        f"Boundary is {AOI_KM2:.1f} km², but Boalkhali is about {PUBLISHED_KM2} km². "
        "Set MY_BOUNDARY to your own boundary asset."
    )
```

There is no official "Boalkhali hills" boundary, so this notebook defines one: land at least 20 m high in 2000, including narrow valleys between hills, in patches of at least 10 hectares. The plains are only a few metres above sea level, and 20 m is meant to keep tall village trees out of the hill area.

**Check the map below before going on.** If plains are marked as hills, raise `HILL_MIN_M`. If hills are missing, lower it.

```{code-cell} ipython3
HILL_MIN_M = 20

dem_2000 = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
smooth_dem = dem_2000.focalMedian(3, "circle", "pixels").reproject(CRS, None, 30)

high = smooth_dem.gte(HILL_MIN_M)
closed = high.focalMax(4, "circle", "pixels").focalMin(4, "circle", "pixels")
patch_size = closed.selfMask().connectedPixelCount(256, True)
hills = closed.And(patch_size.gte(111).unmask(0)).reproject(CRS, None, 30)

ZONES = {1: "Hills", 2: "Plains"}
zone = hills.eq(0).add(1).rename("zone").toInt()


def grouped_sum(values, groups):
    """Sum a value image over the upazila for each value of an integer image."""
    result = (
        values.addBands(groups)
        .reduceRegion(
            reducer=ee.Reducer.sum().group(groupField=1, groupName="code"),
            geometry=aoi,
            scale=30,
            crs=CRS,
            maxPixels=1e9,
            tileScale=4,
        )
        .getInfo()["groups"]
    )
    return {int(g["code"]): g["sum"] for g in result}


def grouped_km2(groups):
    return grouped_sum(ee.Image.pixelArea().divide(1e6), groups)


zone_codes = grouped_km2(zone)
zone_km2 = pd.Series({ZONES[z]: zone_codes.get(z, 0) for z in ZONES}, name="km²")
if zone_km2["Hills"] < 1:
    raise ValueError("Less than 1 km² of hills was found. Lower HILL_MIN_M.")
zone_km2.round(1)
```

```{code-cell} ipython3
m = geemap.Map()
m.centerObject(aoi, 12)
m.add_basemap("HYBRID")
m.addLayer(hills.selfMask().clip(aoi), {"palette": ["ffff00"]}, "Hill area", True, 0.45)
m.addLayer(aoi_fc.style(color="ffffff", fillColor="00000000", width=2), {}, "Upazila")
m
```

## 3. Land cover maps

The method is the same as in `boalkhali_land_use_change.ipynb`, extended back to 1990. A random forest learns from [GLC_FCS30D](https://doi.org/10.5194/essd-16-1353-2024) pixels that kept the same class in every map from 1990 to 2022. Older Landsat sensors are adjusted to match Landsat 8 and 9 using [Roy et al. (2016)](https://doi.org/10.1016/j.rse.2015.12.024).

```{code-cell} ipython3
YEARS = [1990, 2000, 2026]
TRAIN_YEARS = [1990, 2000, 2010, 2020]

sample_region = aoi.buffer(10000).bounds()

BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
TM_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
OLI_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
TM_SLOPE = [0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071]
TM_OFFSET = [0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172]

# Landsat 7 stops in April 2022, when its orbit was lowered.
SENSORS = [
    ("LANDSAT/LT04/C02/T1_L2", TM_BANDS, "1982-01-01", "1994-01-01", True),
    ("LANDSAT/LT05/C02/T1_L2", TM_BANDS, "1984-01-01", "2012-06-01", True),
    ("LANDSAT/LE07/C02/T1_L2", TM_BANDS, "1999-01-01", "2022-04-01", True),
    ("LANDSAT/LC08/C02/T1_L2", OLI_BANDS, "2013-01-01", "2030-01-01", False),
    ("LANDSAT/LC09/C02/T1_L2", OLI_BANDS, "2021-01-01", "2030-01-01", False),
]


def load_landsat(asset, bands, start, end, to_oli):
    def prepare(img):
        sr = img.select(bands, BANDS).multiply(0.0000275).add(-0.2)
        if to_oli:
            sr = sr.multiply(ee.Image.constant(TM_SLOPE)).add(
                ee.Image.constant(TM_OFFSET)
            )
        # QA_PIXEL bits 0-4: fill, dilated cloud, cirrus, cloud, cloud shadow
        clear = img.select("QA_PIXEL").bitwiseAnd(0b11111).eq(0)
        unsaturated = img.select("QA_RADSAT").eq(0)
        return ee.Image(
            sr.clamp(0.0001, 1)
            .updateMask(clear)
            .updateMask(unsaturated)
            .copyProperties(img, ["system:time_start"])
        )

    return (
        ee.ImageCollection(asset)
        .filterBounds(sample_region)
        .filterDate(start, end)
        .filter(ee.Filter.calendarRange(11, 3, "month"))
        .map(prepare)
    )


landsat = load_landsat(*SENSORS[0])
for sensor in SENSORS[1:]:
    landsat = landsat.merge(load_landsat(*sensor))

terrain = dem_2000.addBands(ee.Terrain.slope(dem_2000))
FEATURES = BANDS + ["NDVI", "NDBI", "MNDWI", "elevation", "slope"]


def scenes(year):
    pad = 2 if year < 1999 else 1
    return landsat.filterDate(f"{year - pad - 1}-11-01", f"{year + pad}-04-01")


def composite(year):
    img = scenes(year).median()
    return img.addBands(
        [
            img.normalizedDifference(["nir", "red"]).rename("NDVI"),
            img.normalizedDifference(["swir1", "nir"]).rename("NDBI"),
            img.normalizedDifference(["green", "swir1"]).rename("MNDWI"),
            terrain,
        ]
    )


used_years = sorted(set(YEARS + TRAIN_YEARS))
scene_counts = ee.List([scenes(y).size() for y in used_years]).getInfo()
scene_counts = pd.Series(scene_counts, index=used_years, name="Landsat scenes")
if (scene_counts == 0).any():
    raise ValueError(
        f"No Landsat scenes for: {list(scene_counts.index[scene_counts == 0])}"
    )
scene_counts
```

```{code-cell} ipython3
CLASSES = {
    1: "Water & wetland",
    2: "Cropland",
    3: "Tree cover",
    4: "Shrub, grass & bare",
    5: "Built-up",
}
COLORS = {1: "#2a78d6", 2: "#eda100", 3: "#1b7f3b", 4: "#8c6bb1", 5: "#d7301f"}
NAME_COLORS = {CLASSES[c]: COLORS[c] for c in CLASSES}

GLC_CODES = {
    1: [181, 182, 183, 184, 186, 187, 210],
    2: [10, 11, 12, 20],
    3: [51, 52, 61, 62, 71, 72, 81, 82, 91, 92, 185],
    4: [120, 121, 122, 130, 140, 150, 152, 153, 200, 201, 202],
    5: [190],
}
glc_from = [code for codes in GLC_CODES.values() for code in codes]
glc_to = [cls for cls, codes in GLC_CODES.items() for code in codes]

GLC = "projects/sat-io/open-datasets/GLC-FCS30D/"
five_year = ee.ImageCollection(GLC + "five-years-map").mosaic()  # 1985, 1990, 1995
annual = ee.ImageCollection(GLC + "annual").mosaic()  # 2000 to 2022, one band each
glc_bands = [five_year.select(i) for i in (1, 2)] + [
    annual.select(i) for i in range(23)
]
glc_all = ee.Image.cat(
    [
        band.remap(glc_from, glc_to, 0).rename(f"map{i}")
        for i, band in enumerate(glc_bands)
    ]
)
lowest = glc_all.reduce(ee.Reducer.min())
highest = glc_all.reduce(ee.Reducer.max())
stable = lowest.updateMask(lowest.eq(highest)).selfMask().rename("class").toInt()

POINTS_PER_CLASS = 200  # lower this if Earth Engine reports a timeout

points = stable.stratifiedSample(
    numPoints=POINTS_PER_CLASS,
    classBand="class",
    region=sample_region,
    scale=30,
    projection=CRS,
    seed=42,
    geometries=True,
    tileScale=4,
).randomColumn("split", 42)


def sample_year(year):
    return composite(year).sampleRegions(
        collection=points,
        properties=["class", "split"],
        scale=30,
        projection=CRS,
        tileScale=4,
    )


samples = ee.FeatureCollection([sample_year(y) for y in TRAIN_YEARS]).flatten()
train = samples.filter(ee.Filter.lt("split", 0.7))
test = samples.filter(ee.Filter.gte("split", 0.7))

classifier = ee.Classifier.smileRandomForest(numberOfTrees=100, seed=42).train(
    features=train, classProperty="class", inputProperties=FEATURES
)


def land_cover(year):
    # The 3x3 majority filter removes isolated misclassified pixels.
    return (
        composite(year)
        .select(FEATURES)
        .classify(classifier)
        .focalMode(1, "square", "pixels")
        .rename("class")
        .toInt()
        .clip(aoi)
    )
```

The next table shows agreement with the reference labels at points that never changed. These are the easiest points to classify, so **this is not the true accuracy of the maps**.

```{code-cell} ipython3
matrix = (
    test.classify(classifier)
    .errorMatrix("class", "classification", list(CLASSES))
    .getInfo()
)
confusion = pd.DataFrame(
    matrix,
    index=[f"{n} (reference)" for n in CLASSES.values()],
    columns=list(CLASSES.values()),
)
correct = sum(confusion.iloc[i, i] for i in range(len(CLASSES)))
print(f"Overall agreement: {correct / confusion.to_numpy().sum():.1%}")
confusion
```

```{code-cell} ipython3
def draw_map(ax, image, palette, low, high, title):
    url = image.getThumbURL(
        {
            "min": low,
            "max": high,
            "palette": [c.strip("#") for c in palette],
            "region": aoi,
            "dimensions": 900,
            "crs": CRS,
            "format": "png",
        }
    )
    response = requests.get(url, timeout=300)
    response.raise_for_status()
    ax.imshow(Image.open(BytesIO(response.content)))
    ax.set_title(title, loc="left")
    ax.axis("off")


fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, year in zip(axes, YEARS):
    image = land_cover(year).updateMask(hills)
    draw_map(ax, image, COLORS.values(), 1, 5, f"Hill land cover, {year}")
fig.legend(
    handles=[Patch(color=COLORS[c], label=CLASSES[c]) for c in CLASSES],
    loc="lower center",
    ncol=5,
    frameon=False,
)
fig.savefig("hills_land_cover_maps.png", dpi=200, bbox_inches="tight")
plt.show()
```

## 4. Land cover change

The two periods have different lengths, 10 years and 26 years, so compare the yearly rates rather than the totals.

```{code-cell} ipython3
rows = []
for year in YEARS:
    for code, km2 in grouped_km2(
        zone.multiply(10).add(land_cover(year)).toInt()
    ).items():
        rows.append(
            {
                "year": year,
                "zone": ZONES[code // 10],
                "class": CLASSES[code % 10],
                "km2": km2,
            }
        )
cover = (
    pd.DataFrame(rows)
    .pivot_table(index=["zone", "year"], columns="class", values="km2", aggfunc="sum")
    .reindex(columns=list(CLASSES.values()))
    .fillna(0)
)
cover.to_csv("hills_plains_land_cover_km2.csv")

table = cover.round(2)
table["Mapped %"] = [
    round(100 * cover.loc[key].sum() / zone_km2[key[0]], 1) for key in cover.index
]
table
```

```{code-cell} ipython3
y0, y1, y2 = YEARS
hill_cover = cover.loc["Hills"]
hill_change = pd.DataFrame(
    {
        f"{y0}-{y1} km²": hill_cover.loc[y1] - hill_cover.loc[y0],
        f"{y1}-{y2} km²": hill_cover.loc[y2] - hill_cover.loc[y1],
        f"{y0}-{y2} km²": hill_cover.loc[y2] - hill_cover.loc[y0],
        f"{y0}-{y1} km²/year": (hill_cover.loc[y1] - hill_cover.loc[y0]) / (y1 - y0),
        f"{y1}-{y2} km²/year": (hill_cover.loc[y2] - hill_cover.loc[y1]) / (y2 - y1),
    }
)
hill_change.to_csv("hills_land_cover_change.csv")
hill_change.round(3)
```

```{code-cell} ipython3
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
    }
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, name in zip(axes, ZONES.values()):
    share = cover.loc[name].div(cover.loc[name].sum(axis=1), axis=0) * 100
    for cls in share.columns:
        ax.plot(
            share.index, share[cls], color=NAME_COLORS[cls], lw=2, marker="o", label=cls
        )
    ax.set_title(name)
    ax.set_xticks(YEARS)
axes[0].set_ylim(bottom=0)
axes[0].set_ylabel("Share of area (%)")
axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()
plt.show()
```

### What changed into what

Each row is a path through the three dates. For example, "Tree cover, Shrub, Shrub" is forest that was cleared before 2000 and had not grown back by 2026.

```{code-cell} ipython3
path_code = (
    land_cover(y0)
    .multiply(100)
    .add(land_cover(y1).multiply(10))
    .add(land_cover(y2))
    .updateMask(hills)
    .toInt()
)
paths = pd.DataFrame(
    [
        {
            y0: CLASSES[code // 100],
            y1: CLASSES[code // 10 % 10],
            y2: CLASSES[code % 10],
            "km2": km2,
        }
        for code, km2 in grouped_km2(path_code).items()
    ]
)
paths.to_csv("hills_change_paths.csv", index=False)

moved = paths[(paths[y0] != paths[y1]) | (paths[y1] != paths[y2])]
moved.sort_values("km2", ascending=False).head(10).round(2)
```

```{code-cell} ipython3
order = list(CLASSES.values())
hill_matrix = (
    paths.pivot_table(index=y0, columns=y2, values="km2", aggfunc="sum")
    .reindex(index=order, columns=order)
    .fillna(0)
)
hill_matrix.index.name = f"{y0} (rows) / {y2} (columns)"
hill_matrix.to_csv("hills_transition_matrix.csv")
hill_matrix.round(2)
```

## 5. Land cover by elevation

This shows whether clearing and building are moving up the hills. Elevation is from 2000. "Below 20 m" is the narrow valley floors inside the hill area.

```{code-cell} ipython3
BAND_NAMES = ["Below 20 m", "20-40 m", "40-80 m", "Above 80 m"]
band = smooth_dem.gte(20).add(smooth_dem.gte(40)).add(smooth_dem.gte(80)).add(1)

rows = []
for year in YEARS:
    codes = band.multiply(10).add(land_cover(year)).updateMask(hills).toInt()
    for code, km2 in grouped_km2(codes).items():
        rows.append(
            {
                "elevation": BAND_NAMES[code // 10 - 1],
                "year": year,
                "class": CLASSES[code % 10],
                "km2": km2,
            }
        )
by_elevation = pd.DataFrame(rows).pivot_table(
    index=["elevation", "year"], columns="class", values="km2", aggfunc="sum"
)
present = [b for b in BAND_NAMES if b in by_elevation.index.get_level_values(0)]
by_elevation = by_elevation.reindex(present, level="elevation")
by_elevation = by_elevation.reindex(columns=order).fillna(0)
by_elevation.to_csv("hills_land_cover_by_elevation.csv")
by_elevation.round(2)
```

```{code-cell} ipython3
fig, axes = plt.subplots(
    1, len(present), figsize=(3.2 * len(present), 4), sharey=True, squeeze=False
)
for ax, name in zip(axes[0], present):
    block = by_elevation.loc[name]
    share = block.div(block.sum(axis=1), axis=0) * 100
    bottom = pd.Series(0.0, index=share.index)
    for cls in order:
        ax.bar(
            [str(y) for y in share.index],
            share[cls],
            bottom=bottom,
            color=NAME_COLORS[cls],
            edgecolor="white",
            linewidth=1,
            width=0.65,
            label=cls,
        )
        bottom += share[cls]
    ax.set_title(f"{name}\n{block.sum(axis=1).mean():.1f} km²")
axes[0][0].set_ylabel("Share of area (%)")
axes[0][-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()
plt.show()
```

## 6. Elevation change, 2000 to about 2013

This subtracts the 2000 elevation model from the newer one. Three things have to be handled before the difference means anything:

- **Different height references.** The typical difference on flat, unchanged cropland is removed first.
- **Measurement noise.** Noise is estimated from the spread of values across the hills. Only differences larger than three times the noise, and at least 5 m, are counted.
- **Trees.** Both satellites measured the top of the vegetation, not bare ground. Cutting down trees therefore looks like a drop in elevation. Places that dropped *without* recorded tree loss are the ones to check for hill cutting.

```{code-cell} ipython3
glo30 = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(aoi).select("DEM")
dem_2013 = glo30.mosaic().setDefaultProjection(glo30.first().projection())
raw_change = (
    dem_2013.resample("bilinear").subtract(dem_2000.resample("bilinear")).rename("dh")
)


def median_of(image, mask):
    value = (
        image.updateMask(mask)
        .reduceRegion(
            reducer=ee.Reducer.median(),
            geometry=aoi,
            scale=30,
            crs=CRS,
            maxPixels=1e9,
            tileScale=4,
        )
        .get("dh")
        .getInfo()
    )
    if value is None:
        raise ValueError("No pixels to compare elevation. Check the hill area map.")
    return value


flat_cropland = hills.Not().And(terrain.select("slope").lt(3)).And(stable.eq(2))
datum_offset = median_of(raw_change, flat_cropland)
dh = raw_change.subtract(datum_offset)

hill_median = median_of(dh, hills)
noise = 1.4826 * median_of(dh.subtract(hill_median).abs(), hills)
threshold = max(5, 3 * noise)

print(f"Height reference offset removed: {datum_offset:+.1f} m")
print(f"Typical hill difference (mostly trees and radar type): {hill_median:+.1f} m")
print(f"Noise in the hills: {noise:.1f} m")
print(f"Smallest change counted: {threshold:.1f} m")
```

```{code-cell} ipython3
local_dh = dh.subtract(hill_median)
lowered = local_dh.lt(-threshold)
raised = local_dh.gt(threshold)

loss_year = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear")
tree_loss = loss_year.gte(1).And(loss_year.lte(14)).unmask(0)

ELEVATION_CODES = {
    1: "No detectable change",
    2: "Lower, with tree loss",
    3: "Lower, no tree loss recorded",
    4: "Higher",
}
elevation_code = (
    ee.Image(1)
    .where(lowered.And(tree_loss), 2)
    .where(lowered.And(tree_loss.Not()), 3)
    .where(raised, 4)
    .updateMask(dh.mask())
    .updateMask(hills)
    .toInt()
)
codes = grouped_km2(elevation_code)
elevation_change = pd.Series(
    {name: codes.get(code, 0) for code, name in ELEVATION_CODES.items()}, name="km²"
)
elevation_change.to_csv("hills_elevation_change.csv")
elevation_change.round(3)
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(10, 6))
limit = 2 * threshold
draw_map(
    ax,
    local_dh.updateMask(hills).clip(aoi),
    ["#d7301f", "#e4e4e4", "#2a78d6"],
    -limit,
    limit,
    "Surface height difference in the hills, 2000 to about 2013",
)
fig.legend(
    handles=[
        Patch(color="#d7301f", label=f"{limit:.0f} m or more lower"),
        Patch(color="#e4e4e4", label="Little difference"),
        Patch(color="#2a78d6", label=f"{limit:.0f} m or more higher"),
    ],
    loc="lower center",
    ncol=3,
    frameon=False,
)
fig.savefig("hills_elevation_change_map.png", dpi=200, bbox_inches="tight")
plt.show()
```

**To extend this beyond 2015,** DLR's free [TanDEM-X DEM Change Maps](https://geoservice.dlr.de/web/datasets/tdm30_dcm) measure change up to 2016–2022, although they are not in Earth Engine. For 1990, the realistic source is contour maps from the Survey of Bangladesh. For 2026, it is a drone or GPS survey of selected hills.

+++

## 7. Population density

GHS-POP spreads census counts over a 100 m grid according to where buildings are. The 2025 and 2030 values are projections, and 2026 is estimated here as a straight line between them.

```{code-cell} ipython3
def people_per_m2(year):
    # Each GHS-POP cell is 100 m x 100 m in an equal-area projection.
    return ee.Image(f"JRC/GHSL/P2023A/GHS_POP/{year}").select(0).unmask(0).divide(1e4)


population = {}
for year in range(1990, 2031, 5):
    people = people_per_m2(year).multiply(ee.Image.pixelArea())
    codes = grouped_sum(people, zone)
    population[year] = {ZONES[z]: codes.get(z, 0) for z in ZONES}
population = pd.DataFrame(population).T
population.loc[2026] = population.loc[2025] * 0.8 + population.loc[2030] * 0.2
population = population.drop(index=2030).sort_index()
population["Whole upazila"] = population.sum(axis=1)
population.index.name = "year"

density = population.copy()
for name in ZONES.values():
    density[name] = population[name] / zone_km2[name]
density["Whole upazila"] = population["Whole upazila"] / zone_km2.sum()

population.to_csv("population_by_zone.csv")
density.to_csv("population_density_by_zone.csv")

print("People")
print(population.loc[YEARS].round(0).astype(int).to_string())
print("\nPeople per km²")
density.loc[YEARS].round(0).astype(int)
```

The census is the reliable count for the whole upazila, so it is used here to check the grid. If the two are far apart, trust the census and use the grid only for the pattern between hills and plains.

```{code-cell} ipython3
# Bangladesh Bureau of Statistics totals, as quoted on Wikipedia. Confirm before citing.
CENSUS = pd.Series({1991: 195607, 2001: 201590, 2011: 223125, 2022: 258688})

grid_at_census = (
    population["Whole upazila"]
    .reindex(sorted({*population.index, *CENSUS.index}))
    .interpolate("index")
    .loc[CENSUS.index]
)
check = pd.DataFrame({"Census": CENSUS, "GHS-POP": grid_at_census.round(0).astype(int)})
check["Difference %"] = ((check["GHS-POP"] / check["Census"] - 1) * 100).round(1)

LINES = {"Hills": COLORS[3], "Plains": COLORS[2], "Whole upazila": MUTED}
fig, ax = plt.subplots(figsize=(9, 5))
for name, color in LINES.items():
    ax.plot(density.index, density[name], color=color, lw=2, marker="o", label=name)
ax.plot(
    CENSUS.index,
    CENSUS / AOI_KM2,
    ls="none",
    marker="D",
    ms=8,
    mfc="white",
    mec=INK,
    label="Whole upazila, census",
)
ax.set_ylim(bottom=0)
ax.set_ylabel("People per km²")
ax.set_title("Population density in Boalkhali")
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()
plt.show()
check
```

## 8. Findings and limitations

This cell writes the main findings from your own results.

```{code-cell} ipython3
total = hill_change[f"{y0}-{y2} km²"]
print(f"Boalkhali hills ({zone_km2['Hills']:.1f} km²), {y0} to {y2}")
print(f"- {moved['km2'].sum() / paths['km2'].sum():.0%} of the hills changed class.")
for cls in total.abs().sort_values(ascending=False).index:
    word = "gained" if total[cls] >= 0 else "lost"
    early = hill_change.loc[cls, f"{y0}-{y1} km²/year"]
    late = hill_change.loc[cls, f"{y1}-{y2} km²/year"]
    print(
        f"- {cls} {word} {abs(total[cls]):.2f} km² "
        f"({early:+.3f} km²/year before {y1}, {late:+.3f} after)."
    )

possible = elevation_change["Lower, no tree loss recorded"]
print(
    f"- {possible:.2f} km² of hill surface dropped by more than {threshold:.1f} m "
    "between 2000 and about 2013 with no recorded tree loss."
)
for name in ["Hills", "Plains"]:
    start, end = density.loc[y0, name], density.loc[y2, name]
    growth = f" ({end / start - 1:+.0%})" if start > 0 else ""
    print(f"- {name} density: {start:.0f} to {end:.0f} people per km²{growth}.")
```

**Limitations**

- **Map accuracy is not yet measured.** Before using these results in a thesis or report, check at least 50 random points per class. Google Earth's historical imagery works for recent years. For 1990, use the Landsat image itself.
- **Forest and orchards look alike.** "Tree cover" includes natural forest, plantations and fruit gardens, so forest replaced by orchards may not show as change.
- **The 1990 map is the weakest.** It uses the fewest images and the oldest sensors.
- **Hill population is an estimate.** The grid places people using building maps, and small hill settlements are easy to miss. Union-level census tables for hill unions such as Ahla Karaldenga would be stronger evidence.
- **Elevation change is only a screening tool.** It finds large changes worth checking on the ground or in Google Earth. It cannot measure small or gradual erosion.
