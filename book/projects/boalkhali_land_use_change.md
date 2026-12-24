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

# Land Use Change in Boalkhali Upazila, Chittagong (2000–2026)

## Overview

This notebook uses Google Earth Engine to map land use and land cover in **Boalkhali Upazila** (Chittagong District, Bangladesh, about 126 km²) and to measure how it changed between 2000 and 2026.

| Step | Data | Resolution | Period |
|---|---|---|---|
| Land cover maps, area change, transitions | Landsat 5/7/8/9, random forest | 30 m | 2000, 2005, 2010, 2015, 2020, 2026 |
| Training labels | GLC_FCS30D pixels that never changed class | 30 m | 2000–2022 |
| Cross-check of the latest map | Dynamic World (Sentinel-2) | 10 m | 2026 dry season |
| Yearly greenness and built-up trend | Landsat NDVI and NDBI | 30 m | 2000–2026 |
| Tree cover loss | Hansen Global Forest Change v1.13 | 30 m | 2001–2025 |

**Dry season only.** All Landsat images come from November to March, when Bangladesh has little cloud. The "2026" dry season means November 2025 to March 2026.

**Three seasons per map.** Each land cover map pools the dry seasons one year either side of its date, because early images are scarce. The 2000 map therefore represents roughly 1999–2001. The 2026 map uses the 2025 and 2026 seasons, plus whatever is available so far from the 2027 season.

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

## 2. Study area

The boundary comes from the geoBoundaries upazila (ADM3) layer in the Earth Engine community catalog. The code selects the polygon that contains the centre of Boalkhali, then compares its area with the published 126.46 km². It stops if the two differ by more than 25%, so the analysis can't silently run on the wrong area.

If it stops, upload a boundary shapefile as an Earth Engine asset (for example, from the Bangladesh administrative boundaries on [HDX](https://data.humdata.org)) and put its asset ID in `MY_BOUNDARY`.

```{code-cell} ipython3
MY_BOUNDARY = None  # e.g. "projects/your-ee-project-id/assets/boalkhali"

ADM3 = "projects/sat-io/open-datasets/geoboundaries/HPSCGS-ADM3"
PUBLISHED_KM2 = 126.46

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

```{code-cell} ipython3
outline = aoi_fc.style(color="ffff00", fillColor="00000000", width=2)

m = geemap.Map()
m.centerObject(aoi, 12)
m.add_basemap("HYBRID")
m.addLayer(outline, {}, "Boalkhali Upazila")
m
```

## 3. Landsat dry-season composites

Clouds, cloud shadows and saturated pixels are removed. Landsat 5 and 7 are then adjusted to match Landsat 8 and 9 using the coefficients from [Roy et al. (2016)](https://doi.org/10.1016/j.rse.2015.12.024), so a change of satellite isn't mistaken for a change in land cover.

```{code-cell} ipython3
EPOCHS = [2000, 2005, 2010, 2015, 2020, 2026]
CRS = "EPSG:32646"  # UTM zone 46N

sample_region = aoi.buffer(10000).bounds()

BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
TM_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
OLI_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
TM_SLOPE = [0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071]
TM_OFFSET = [0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172]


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


# Landsat 7 stops in April 2022, when its orbit was lowered.
landsat = (
    load_landsat("LANDSAT/LT05/C02/T1_L2", TM_BANDS, "1998-01-01", "2012-06-01", True)
    .merge(
        load_landsat(
            "LANDSAT/LE07/C02/T1_L2", TM_BANDS, "1999-01-01", "2022-04-01", True
        )
    )
    .merge(
        load_landsat(
            "LANDSAT/LC08/C02/T1_L2", OLI_BANDS, "2013-01-01", "2030-01-01", False
        )
    )
    .merge(
        load_landsat(
            "LANDSAT/LC09/C02/T1_L2", OLI_BANDS, "2021-01-01", "2030-01-01", False
        )
    )
)

elevation = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
terrain = elevation.addBands(ee.Terrain.slope(elevation))


def dry_seasons(first, last):
    return landsat.filterDate(f"{first - 1}-11-01", f"{last}-04-01")


def add_indices(img):
    return img.addBands(
        [
            img.normalizedDifference(["nir", "red"]).rename("NDVI"),
            img.normalizedDifference(["swir1", "nir"]).rename("NDBI"),
            img.normalizedDifference(["green", "swir1"]).rename("MNDWI"),
        ]
    )


def composite(year):
    return add_indices(dry_seasons(year - 1, year + 1).median()).addBands(terrain)


FEATURES = BANDS + ["NDVI", "NDBI", "MNDWI", "elevation", "slope"]

scene_counts = ee.List([dry_seasons(y - 1, y + 1).size() for y in EPOCHS]).getInfo()
pd.Series(scene_counts, index=EPOCHS, name="Landsat scenes per map")
```

Compare the false-colour images first. Vegetation is red, water is dark, and built-up or bare land is grey to cyan.

```{code-cell} ipython3
false_colour = {"bands": ["nir", "red", "green"], "min": 0, "max": 0.4}

m = geemap.Map()
m.centerObject(aoi, 12)
m.split_map(
    geemap.ee_tile_layer(composite(EPOCHS[0]).clip(aoi), false_colour, str(EPOCHS[0])),
    geemap.ee_tile_layer(
        composite(EPOCHS[-1]).clip(aoi), false_colour, str(EPOCHS[-1])
    ),
)
m
```

## 4. Land cover classification

Training labels come from [GLC_FCS30D](https://doi.org/10.5194/essd-16-1353-2024), a published 30 m land cover dataset. Only pixels that kept the same class every year from 2000 to 2022 are used. Their labels hold for every training date, so one classifier can learn from several years and then map 2026 as well.

Sample points come from the upazila plus a 10 km surrounding area, which gives enough examples of the rarer classes. 30% of the points are kept aside for testing.

```{code-cell} ipython3
CLASSES = {
    1: "Water & wetland",
    2: "Cropland",
    3: "Tree cover",
    4: "Shrub, grass & bare",
    5: "Built-up",
}
COLORS = {1: "#2a78d6", 2: "#eda100", 3: "#1b7f3b", 4: "#8c6bb1", 5: "#d7301f"}

GLC_CODES = {
    1: [181, 182, 183, 184, 186, 187, 210],
    2: [10, 11, 12, 20],
    3: [51, 52, 61, 62, 71, 72, 81, 82, 91, 92, 185],
    4: [120, 121, 122, 130, 140, 150, 152, 153, 200, 201, 202],
    5: [190],
}
glc_from = [code for codes in GLC_CODES.values() for code in codes]
glc_to = [cls for cls, codes in GLC_CODES.items() for code in codes]

# One band per year, 2000-2022
glc = ee.ImageCollection("projects/sat-io/open-datasets/GLC-FCS30D/annual").mosaic()
glc_years = ee.Image.cat(
    [glc.select(i).remap(glc_from, glc_to, 0).rename(f"y{2000 + i}") for i in range(23)]
)
lowest = glc_years.reduce(ee.Reducer.min())
highest = glc_years.reduce(ee.Reducer.max())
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

point_counts = points.aggregate_histogram("class").getInfo()
pd.Series({CLASSES[int(float(k))]: v for k, v in point_counts.items()}, name="points")
```

```{code-cell} ipython3
TRAIN_EPOCHS = [y for y in EPOCHS if y <= 2022]


def sample_epoch(year):
    return composite(year).sampleRegions(
        collection=points,
        properties=["class", "split"],
        scale=30,
        projection=CRS,
        tileScale=4,
    )


# Splitting by point keeps every date of a test point out of the training set.
samples = ee.FeatureCollection([sample_epoch(y) for y in TRAIN_EPOCHS]).flatten()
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

### 4.1 Agreement with the reference labels

This measures agreement with GLC_FCS30D at points that never changed, which are the easiest ones to classify. **It is not the true accuracy of the maps**, and accuracy in areas that changed will be lower. See the limitations in section 9.

```{code-cell} ipython3
class_ids = list(CLASSES)
matrix = (
    test.classify(classifier)
    .errorMatrix("class", "classification", class_ids)
    .getInfo()
)
confusion = pd.DataFrame(
    matrix,
    index=[f"{n} (reference)" for n in CLASSES.values()],
    columns=list(CLASSES.values()),
)

correct = sum(confusion.iloc[i, i] for i in range(len(class_ids)))
print(f"Overall agreement: {correct / confusion.to_numpy().sum():.1%}")
confusion
```

### 4.2 Maps: 2000 and 2026

```{code-cell} ipython3
class_vis = {"min": 1, "max": 5, "palette": [c.strip("#") for c in COLORS.values()]}

m = geemap.Map()
m.centerObject(aoi, 12)
m.split_map(
    geemap.ee_tile_layer(land_cover(EPOCHS[0]), class_vis, str(EPOCHS[0])),
    geemap.ee_tile_layer(land_cover(EPOCHS[-1]), class_vis, str(EPOCHS[-1])),
)
m.add_legend(
    title="Land cover", legend_dict={CLASSES[c]: COLORS[c].strip("#") for c in CLASSES}
)
m
```

The same maps as a still image, for reports or anywhere the slider doesn't work:

```{code-cell} ipython3
UNCHANGED = "#e4e4e4"


def draw_map(ax, image, title):
    """Draw a 0-5 class image, where 0 is unchanged land."""
    palette = [c.strip("#") for c in [UNCHANGED, *COLORS.values()]]
    url = image.getThumbURL(
        {
            "min": 0,
            "max": 5,
            "palette": palette,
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


class_patches = [Patch(color=COLORS[c], label=CLASSES[c]) for c in CLASSES]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, year in zip(axes, [EPOCHS[0], EPOCHS[-1]]):
    draw_map(ax, land_cover(year), f"Land cover, {year}")
fig.legend(handles=class_patches, loc="lower center", ncol=5, frameon=False)
fig.savefig("boalkhali_maps.png", dpi=200, bbox_inches="tight")
plt.show()
```

## 5. Area of each class

`Mapped %` is the share of the upazila with at least one clear image. If it is well below 100% for a year, treat that year's areas with caution.

```{code-cell} ipython3
def grouped_km2(image, key):
    """Area in km² for each value of a single-band integer image."""
    groups = (
        ee.Image.pixelArea()
        .divide(1e6)
        .addBands(image)
        .reduceRegion(
            reducer=ee.Reducer.sum().group(groupField=1, groupName=key),
            geometry=aoi,
            scale=30,
            crs=CRS,
            maxPixels=1e9,
            tileScale=4,
        )
        .getInfo()["groups"]
    )
    return {int(g[key]): g["sum"] for g in groups}


area = pd.DataFrame({y: grouped_km2(land_cover(y), "class") for y in EPOCHS}).T
area = area.reindex(columns=class_ids).fillna(0).rename(columns=CLASSES)
area.index.name = "year"
area.to_csv("boalkhali_area_by_class.csv")

table = area.round(2)
table["Mapped %"] = (area.sum(axis=1) / AOI_KM2 * 100).round(1)
table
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
NAME_COLORS = {CLASSES[c]: COLORS[c] for c in CLASSES}

fig, ax = plt.subplots(figsize=(9, 5))
for name in area.columns:
    ax.plot(
        area.index, area[name], color=NAME_COLORS[name], lw=2, marker="o", label=name
    )
ax.set_xticks(EPOCHS)
ax.set_ylim(bottom=0)
ax.set_ylabel("Area (km²)")
ax.set_title("Land cover area in Boalkhali Upazila")
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()
plt.show()
```

```{code-cell} ipython3
first, last = EPOCHS[0], EPOCHS[-1]
change = pd.DataFrame(
    {
        f"{first} km²": area.loc[first],
        f"{last} km²": area.loc[last],
        "Change km²": area.loc[last] - area.loc[first],
    }
)
change["Change %"] = (
    change["Change km²"] / area.loc[first].where(area.loc[first] > 0) * 100
)
change.to_csv("boalkhali_net_change.csv")

ordered = change["Change km²"].sort_values()
fig, ax = plt.subplots(figsize=(9, 3.5))
bars = ax.barh(
    ordered.index, ordered, color=[NAME_COLORS[n] for n in ordered.index], height=0.6
)
ax.bar_label(bars, fmt="%+.1f", padding=4, color=INK)
ax.axvline(0, color=MUTED, lw=1)
ax.grid(False)
ax.margins(x=0.15)
ax.set_xlabel("Change in area (km²)")
ax.set_title(f"Net land cover change, {first} to {last}")
fig.tight_layout()
plt.show()

change.round(2)
```

## 6. What changed into what

Rows show the class in 2000 and columns show the class in 2026. The diagonal is land that stayed the same.

```{code-cell} ipython3
codes = grouped_km2(
    land_cover(first).multiply(10).add(land_cover(last)).toInt(), "change"
)

transitions = pd.DataFrame(0.0, index=class_ids, columns=class_ids)
for code, km2 in codes.items():
    transitions.loc[code // 10, code % 10] = km2
transitions = transitions.rename(index=CLASSES, columns=CLASSES)
transitions.index.name = f"{first} (rows) / {last} (columns)"
transitions.to_csv("boalkhali_transitions.csv")
transitions.round(2)
```

```{code-cell} ipython3
flows = transitions.stack()
flows.index.names = ["from", "to"]
flows = flows.rename("km2").reset_index()
flows = flows[flows["from"] != flows["to"]].sort_values("km2", ascending=False)

changed_share = flows["km2"].sum() / transitions.to_numpy().sum()
print(f"Land that changed class, {first} to {last}: {changed_share:.1%}")
flows.head(8).round(2)
```

This map shows where the change happened. Coloured areas changed class and show what they are now. Grey areas stayed the same.

```{code-cell} ipython3
before, after = land_cover(first), land_cover(last)
changed_to = after.where(after.eq(before), 0).updateMask(before.mask())

fig, ax = plt.subplots(figsize=(10, 6.5))
draw_map(ax, changed_to, f"Land that changed class, {first} to {last}")
fig.legend(
    handles=[Patch(color=UNCHANGED, label="No change"), *class_patches],
    loc="lower center",
    ncol=3,
    frameon=False,
)
fig.savefig("boalkhali_change_map.png", dpi=200, bbox_inches="tight")
plt.show()
```

## 7. Cross-check with Dynamic World

Dynamic World is made separately from Sentinel-2 images, so it is a useful second opinion on the 2026 map. Where the two disagree strongly on a class, be careful about conclusions for that class.

```{code-cell} ipython3
dynamic_world = (
    ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
    .filterBounds(aoi)
    .filterDate(f"{last - 1}-11-01", f"{last}-04-01")
    .select("label")
    .mode()
    # water, trees, grass, flooded vegetation, crops, shrub, built, bare, snow
    .remap([0, 1, 2, 3, 4, 5, 6, 7], [1, 3, 4, 1, 2, 4, 5, 4])
    .rename("class")
    .toInt()
)

dw_area = grouped_km2(dynamic_world, "class")
same = grouped_km2(land_cover(last).eq(dynamic_world).toInt(), "same")

print(f"Area where both maps agree: {same.get(1, 0) / sum(same.values()):.1%}")
pd.DataFrame(
    {
        "This map (km²)": area.loc[last],
        "Dynamic World (km²)": pd.Series(
            {CLASSES[c]: dw_area.get(c, 0) for c in class_ids}
        ),
    }
).round(2)
```

## 8. Yearly trends

### 8.1 Greenness and built-up index

NDVI rises with vegetation. NDBI rises with built-up land, but also with dry bare soil, so harvested fields raise it too. Years where clear images cover less than 80% of the upazila are left out.

```{code-cell} ipython3
years = list(range(2000, 2027))
season_sizes = ee.List([dry_seasons(y, y).size() for y in years]).getInfo()

rows = []
for year, size in zip(years, season_sizes):
    if size == 0:
        continue
    indices = add_indices(dry_seasons(year, year).median()).select(["NDVI", "NDBI"])
    clear = indices.select("NDVI").mask().rename("clear")
    stats = (
        indices.addBands(clear)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=30,
            crs=CRS,
            maxPixels=1e9,
            tileScale=4,
        )
        .getInfo()
    )
    rows.append({"year": year, "scenes": size, **stats})

trend = pd.DataFrame(rows).set_index("year")
trend.to_csv("boalkhali_ndvi_ndbi.csv")
good = trend[trend["clear"] >= 0.8]
print("Years left out:", sorted(set(years) - set(good.index)) or "none")

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
panels = [
    ("NDVI", COLORS[3], "Mean NDVI (vegetation)"),
    ("NDBI", COLORS[5], "Mean NDBI (built-up and bare soil)"),
]
for ax, (band, color, title) in zip(axes, panels):
    ax.plot(good.index, good[band], color=color, lw=2, marker="o", ms=5)
    ax.set_title(title)
axes[-1].set_xlabel("Dry season (November to March), by ending year")
fig.tight_layout()
plt.show()
```

### 8.2 Tree cover loss

This counts loss only where canopy cover was at least 30% in 2000. "Tree cover" includes plantations, orchards and homestead trees, so loss can mean harvesting rather than permanent deforestation. The detection method improved over time, so compare early and recent years with care.

```{code-cell} ipython3
HANSEN_LAST = 2025
hansen = ee.Image(f"UMD/hansen/global_forest_change_{HANSEN_LAST}_v1_13")
trees_2000 = hansen.select("treecover2000").gte(30)

trees_2000_km2 = grouped_km2(trees_2000.selfMask().toInt(), "trees").get(1, 0)
loss = grouped_km2(
    hansen.select("lossyear").updateMask(trees_2000).selfMask().toInt(), "year"
)
loss = pd.Series({2000 + y: km2 for y, km2 in loss.items()}, dtype=float)
loss = loss.reindex(range(2001, HANSEN_LAST + 1), fill_value=0.0)
loss.rename_axis("year").rename("loss_km2").to_csv("boalkhali_tree_loss.csv")

print(f"Tree cover in 2000: {trees_2000_km2:.1f} km²")
if trees_2000_km2:
    print(
        f"Lost 2001-{HANSEN_LAST}: {loss.sum():.2f} km² "
        f"({loss.sum() / trees_2000_km2:.1%} of the 2000 tree cover)"
    )

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.bar(loss.index, loss, color=COLORS[3], width=0.7)
ax.set_ylabel("Loss (km²)")
ax.set_title("Tree cover loss per year in Boalkhali Upazila")
fig.tight_layout()
plt.show()
```

## 9. Findings and limitations

This cell writes the main findings from your own results.

```{code-cell} ipython3
net = change["Change km²"]
print(f"Boalkhali Upazila, {first} to {last}")
print(f"- {changed_share:.0%} of the mapped land changed class.")
for name in net.abs().sort_values(ascending=False).index:
    word = "gained" if net[name] >= 0 else "lost"
    print(
        f"- {name} {word} {abs(net[name]):.1f} km² "
        f"({area.loc[first, name]:.1f} to {area.loc[last, name]:.1f} km²)."
    )

new_built = flows[flows["to"] == "Built-up"]
if new_built["km2"].sum() > 0:
    source = new_built.iloc[0]
    print(
        f"- Most new built-up land was {source['from'].lower()} in {first} "
        f"({source['km2']:.1f} of {new_built['km2'].sum():.1f} km²)."
    )

early, late = good[good.index <= 2005], good[good.index >= 2022]
for band in ["NDVI", "NDBI"]:
    print(
        f"- Mean {band}: {early[band].mean():.3f} in 2000-2005, "
        f"{late[band].mean():.3f} in 2022-2026."
    )
print(f"- Tree cover loss, 2001-{HANSEN_LAST}: {loss.sum():.2f} km².")
```

**Limitations**

- **Accuracy is not yet measured.** For a thesis or report, label at least 50 random points per class by eye using Google Earth's historical imagery, then calculate accuracy from those.
- **Small changes are uncertain.** Comparing two maps adds up the errors of both, so differences of a few km² may not be real.
- **Village homes are often hidden by trees.** Homesteads under tree canopy tend to be mapped as tree cover, so built-up area is probably underestimated.
- **Maps show the dry season.** Seasonal flooding and monsoon crops are not captured, and fallow fields can look like bare land.

+++

## 10. Export the maps (optional)

This saves each land cover map to Google Drive as a GeoTIFF for use in QGIS or ArcGIS.

```{code-cell} ipython3
EXPORT = False

if EXPORT:
    for year in EPOCHS:
        ee.batch.Export.image.toDrive(
            image=land_cover(year).toByte(),
            description=f"boalkhali_land_cover_{year}",
            folder="boalkhali_land_cover",
            region=aoi,
            scale=30,
            crs=CRS,
            maxPixels=1e9,
        ).start()
    print("Exports started. Track them at https://code.earthengine.google.com/tasks")
```
