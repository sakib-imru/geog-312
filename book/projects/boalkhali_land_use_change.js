/**
 * Land use change in Boalkhali Upazila, Chittagong, 2000-2026
 *
 * Run this in the Earth Engine Code Editor: https://code.earthengine.google.com
 * Results appear in the Console tab, one step at a time. Exports are in the
 * Tasks tab and only start when you click RUN there.
 *
 * All Landsat images are from November to March, when there is little cloud.
 * Each land cover map pools the dry seasons one year either side of its date.
 */

// ---------------------------------------------------------------------------
// 1. Settings
// ---------------------------------------------------------------------------

// To use your own boundary, put its asset ID here, for example
// 'projects/your-project/assets/boalkhali'.
var MY_BOUNDARY = null;

// Lower this to 100 if a step fails with "Computation timed out".
var POINTS_PER_CLASS = 200;

var EPOCHS = [2000, 2005, 2010, 2015, 2020, 2026];
var FIRST = EPOCHS[0];
var LAST = EPOCHS[EPOCHS.length - 1];
var CRS = 'EPSG:32646'; // UTM zone 46N
var PUBLISHED_KM2 = 126.46;

var CLASS_NAMES = [
  'Water & wetland', 'Cropland', 'Tree cover', 'Shrub, grass & bare', 'Built-up'
];
var CLASS_COLORS = ['2a78d6', 'eda100', '1b7f3b', '8c6bb1', 'd7301f'];
var CLASS_IDS = [1, 2, 3, 4, 5];
var UNCHANGED = 'e4e4e4';

// ---------------------------------------------------------------------------
// 2. Study area: the upazila polygon that contains the centre of Boalkhali
// ---------------------------------------------------------------------------

var aoiFc = MY_BOUNDARY
  ? ee.FeatureCollection(MY_BOUNDARY)
  : ee.FeatureCollection('projects/sat-io/open-datasets/geoboundaries/HPSCGS-ADM3')
      .filterBounds(ee.Geometry.Point([91.9208, 22.3778]));
var aoi = aoiFc.geometry();
var sampleRegion = aoi.buffer(10000).bounds();

// ---------------------------------------------------------------------------
// 3. Landsat dry-season composites
// ---------------------------------------------------------------------------

var BANDS = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'];
var TM_BANDS = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'];
var OLI_BANDS = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'];

// Roy et al. (2016): adjusts Landsat 5 and 7 to match Landsat 8 and 9.
var TM_SLOPE = [0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071];
var TM_OFFSET = [0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172];

function loadLandsat(asset, bands, start, end, toOli) {
  return ee.ImageCollection(asset)
    .filterBounds(sampleRegion)
    .filterDate(start, end)
    .filter(ee.Filter.calendarRange(11, 3, 'month'))
    .map(function(img) {
      var sr = img.select(bands, BANDS).multiply(0.0000275).add(-0.2);
      if (toOli) {
        sr = sr.multiply(ee.Image.constant(TM_SLOPE))
          .add(ee.Image.constant(TM_OFFSET));
      }
      // QA_PIXEL bits 0-4: fill, dilated cloud, cirrus, cloud, cloud shadow
      var clear = img.select('QA_PIXEL').bitwiseAnd(31).eq(0);
      var unsaturated = img.select('QA_RADSAT').eq(0);
      // toFloat gives every sensor the same number type, so they can be combined.
      return ee.Image(sr.clamp(0.0001, 1)
        .toFloat()
        .updateMask(clear)
        .updateMask(unsaturated)
        .copyProperties(img, ['system:time_start']));
    });
}

// Landsat 7 stops in April 2022, when its orbit was lowered.
var landsat = loadLandsat('LANDSAT/LT05/C02/T1_L2', TM_BANDS, '1998-01-01', '2012-06-01', true)
  .merge(loadLandsat('LANDSAT/LE07/C02/T1_L2', TM_BANDS, '1999-01-01', '2022-04-01', true))
  .merge(loadLandsat('LANDSAT/LC08/C02/T1_L2', OLI_BANDS, '2013-01-01', '2030-01-01', false))
  .merge(loadLandsat('LANDSAT/LC09/C02/T1_L2', OLI_BANDS, '2021-01-01', '2030-01-01', false));

function drySeasons(first, last) {
  return landsat.filterDate((first - 1) + '-11-01', last + '-04-01');
}

// Used in place of the median when a season has no scenes. It is never mixed with
// Landsat images, because Earth Engine rejects collections with different types.
var blank = ee.Image.constant([0, 0, 0, 0, 0, 0]).toFloat().rename(BANDS).updateMask(0);

function medianWithIndices(collection) {
  var img = ee.Image(ee.Algorithms.If(collection.size().gt(0), collection.median(), blank));
  return img.addBands([
    img.normalizedDifference(['nir', 'red']).rename('NDVI'),
    img.normalizedDifference(['swir1', 'nir']).rename('NDBI'),
    img.normalizedDifference(['green', 'swir1']).rename('MNDWI')
  ]);
}

var elevation = ee.Image('NASA/NASADEM_HGT/001').select('elevation');
var terrain = elevation.addBands(ee.Terrain.slope(elevation));
var FEATURES = BANDS.concat(['NDVI', 'NDBI', 'MNDWI', 'elevation', 'slope']);

function composite(year) {
  return medianWithIndices(drySeasons(year - 1, year + 1)).addBands(terrain);
}

// ---------------------------------------------------------------------------
// 4. Land cover classification
// ---------------------------------------------------------------------------

// Training labels: GLC_FCS30D pixels that kept one class every year, 2000-2022.
var GLC_CODES = [
  [181, 182, 183, 184, 186, 187, 210],
  [10, 11, 12, 20],
  [51, 52, 61, 62, 71, 72, 81, 82, 91, 92, 185],
  [120, 121, 122, 130, 140, 150, 152, 153, 200, 201, 202],
  [190]
];
var glcFrom = [];
var glcTo = [];
GLC_CODES.forEach(function(codes, i) {
  codes.forEach(function(code) {
    glcFrom.push(code);
    glcTo.push(i + 1);
  });
});

var glc = ee.ImageCollection('projects/sat-io/open-datasets/GLC-FCS30D/annual').mosaic();
var glcYears = [];
for (var i = 0; i < 23; i++) {
  glcYears.push(glc.select(i).remap(glcFrom, glcTo, 0).rename('y' + (2000 + i)));
}
var glcAll = ee.Image.cat(glcYears);
var lowest = glcAll.reduce(ee.Reducer.min());
var highest = glcAll.reduce(ee.Reducer.max());
var stable = lowest.updateMask(lowest.eq(highest)).selfMask().rename('class').toInt();

var points = stable.stratifiedSample({
  numPoints: POINTS_PER_CLASS,
  classBand: 'class',
  region: sampleRegion,
  scale: 30,
  projection: CRS,
  seed: 42,
  geometries: true,
  tileScale: 4
}).randomColumn('split', 42);

// Splitting by point keeps every date of a test point out of the training set.
var samples = ee.FeatureCollection(
  EPOCHS.filter(function(year) { return year <= 2022; }).map(function(year) {
    return composite(year).sampleRegions({
      collection: points,
      properties: ['class', 'split'],
      scale: 30,
      projection: CRS,
      tileScale: 4
    });
  })
).flatten();
var train = samples.filter(ee.Filter.lt('split', 0.7));
var test = samples.filter(ee.Filter.gte('split', 0.7));

var classifier = ee.Classifier.smileRandomForest({numberOfTrees: 100, seed: 42})
  .train({features: train, classProperty: 'class', inputProperties: FEATURES});

function landCover(year) {
  // The 3x3 majority filter removes isolated misclassified pixels.
  return composite(year)
    .select(FEATURES)
    .classify(classifier)
    .focalMode(1, 'square', 'pixels')
    .rename('class')
    .toInt()
    .clip(aoi);
}

var before = landCover(FIRST);
var after = landCover(LAST);
var transitionCodes = before.multiply(10).add(after).toInt();
// 0 = unchanged; 1-5 = the new class of land that changed
var changedTo = after.where(after.eq(before), 0).updateMask(before.mask());

// ---------------------------------------------------------------------------
// 5. Other datasets
// ---------------------------------------------------------------------------

// Dynamic World classes: water, trees, grass, flooded vegetation, crops, shrub, built, bare
var dynamicWorld = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterBounds(aoi)
  .filterDate((LAST - 1) + '-11-01', LAST + '-04-01')
  .select('label')
  .mode()
  .remap([0, 1, 2, 3, 4, 5, 6, 7], [1, 3, 4, 1, 2, 4, 5, 4])
  .rename('class')
  .toInt();

var HANSEN_LAST = 2025;
var hansen = ee.Image('UMD/hansen/global_forest_change_2025_v1_13');
var trees2000 = hansen.select('treecover2000').gte(30);
var lossYear = hansen.select('lossyear').updateMask(trees2000).selfMask().toInt();

function trendFeature(year) {
  var indices = medianWithIndices(drySeasons(year, year)).select(['NDVI', 'NDBI']);
  var clear = indices.select('NDVI').mask().rename('clear');
  var stats = indices.addBands(clear).reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: aoi,
    scale: 30,
    crs: CRS,
    maxPixels: 1e9,
    tileScale: 4
  });
  return ee.Feature(null, stats).set('year', year);
}
var trendYears = [];
for (var y = 2000; y <= 2026; y++) {
  trendYears.push(y);
}
var trend = ee.FeatureCollection(trendYears.map(trendFeature));

// ---------------------------------------------------------------------------
// 6. Helpers
// ---------------------------------------------------------------------------

// Area in km2 for each value of an integer image, as a list of {code, sum}.
function groupedKm2(image) {
  return ee.List(ee.Image.pixelArea().divide(1e6).addBands(image).reduceRegion({
    reducer: ee.Reducer.sum().group({groupField: 1, groupName: 'code'}),
    geometry: aoi,
    scale: 30,
    crs: CRS,
    maxPixels: 1e9,
    tileScale: 4
  }).get('groups'));
}

function toLookup(groups) {
  var lookup = {};
  groups.forEach(function(g) { lookup[g.code] = g.sum; });
  return lookup;
}

function round(value, digits) {
  var factor = Math.pow(10, digits);
  return Math.round(value * factor) / factor;
}

function sum(values) {
  return values.reduce(function(a, b) { return a + b; }, 0);
}

function mean(values) {
  return values.length ? sum(values) / values.length : NaN;
}

function heading(text) {
  print(ui.Label(text, {fontWeight: 'bold', fontSize: '15px', margin: '12px 8px 2px'}));
}

// The first column is the axis or row label; all others are numbers.
function chart(type, firstType, headers, rows, options) {
  var header = headers.map(function(label, i) {
    return i === 0
      ? {label: label, role: 'domain', type: firstType}
      : {label: label, role: 'data', type: 'number'};
  });
  return ui.Chart([header].concat(rows)).setChartType(type).setOptions(options || {});
}

// ---------------------------------------------------------------------------
// 7. Analysis steps, run one after another
// ---------------------------------------------------------------------------

var results = {area: {}};

function areaStep(year) {
  return {
    name: 'land cover area ' + year,
    value: function() { return groupedKm2(landCover(year)); },
    done: function(groups) {
      var lookup = toLookup(groups);
      results.area[year] = CLASS_IDS.map(function(id) { return lookup[id] || 0; });
    }
  };
}

function showAreas() {
  var ready = EPOCHS.filter(function(year) { return results.area[year]; });
  if (!ready.length) {
    return;
  }
  heading('Land cover area (km²)');
  print(chart('Table', 'string', ['Year'].concat(CLASS_NAMES, ['Mapped %']),
    ready.map(function(year) {
      var areas = results.area[year];
      return [String(year)].concat(
        areas.map(function(v) { return round(v, 2); }),
        [round(100 * sum(areas) / results.aoiKm2, 1)]);
    })));
  print(chart('LineChart', 'number', ['Year'].concat(CLASS_NAMES),
    ready.map(function(year) { return [year].concat(results.area[year]); }), {
      title: 'Land cover area in Boalkhali Upazila',
      colors: CLASS_COLORS,
      lineWidth: 2,
      pointSize: 6,
      hAxis: {format: '####', ticks: ready, gridlines: {color: 'transparent'}},
      vAxis: {title: 'Area (km²)', viewWindow: {min: 0}}
    }));

  if (results.area[FIRST] && results.area[LAST]) {
    results.net = CLASS_IDS.map(function(id, i) {
      return {
        name: CLASS_NAMES[i],
        color: CLASS_COLORS[i],
        start: results.area[FIRST][i],
        end: results.area[LAST][i],
        change: results.area[LAST][i] - results.area[FIRST][i]
      };
    });
    var rows = results.net.map(function(n) {
      return [n.name, round(n.change, 2), '#' + n.color];
    });
    var header = [
      {label: 'Class', role: 'domain', type: 'string'},
      {label: 'Change (km²)', role: 'data', type: 'number'},
      {role: 'style', type: 'string'}
    ];
    print(ui.Chart([header].concat(rows)).setChartType('BarChart').setOptions({
      title: 'Net land cover change, ' + FIRST + ' to ' + LAST,
      legend: {position: 'none'},
      hAxis: {title: 'Change in area (km²)'}
    }));
  }
}

function showTransitions(groups) {
  var lookup = toLookup(groups);
  heading('What changed into what (km²)');
  print('Rows: class in ' + FIRST + '. Columns: class in ' + LAST + '.');
  print(chart('Table', 'string', ['From / to'].concat(CLASS_NAMES),
    CLASS_IDS.map(function(from) {
      return [CLASS_NAMES[from - 1]].concat(CLASS_IDS.map(function(to) {
        return round(lookup[from * 10 + to] || 0, 2);
      }));
    })));

  var flows = [];
  var total = 0;
  CLASS_IDS.forEach(function(from) {
    CLASS_IDS.forEach(function(to) {
      var km2 = lookup[from * 10 + to] || 0;
      total += km2;
      if (from !== to && km2 > 0) {
        flows.push({from: CLASS_NAMES[from - 1], to: CLASS_NAMES[to - 1], km2: km2});
      }
    });
  });
  flows.sort(function(a, b) { return b.km2 - a.km2; });
  results.flows = flows;
  results.changedShare = sum(flows.map(function(f) { return f.km2; })) / total;
  print('Largest changes:', flows.slice(0, 8).map(function(f) {
    return f.from + ' to ' + f.to + ': ' + round(f.km2, 2) + ' km²';
  }));
}

function showTrend(fc) {
  var good = fc.features
    .map(function(f) { return f.properties; })
    .filter(function(p) { return p.clear >= 0.8; });
  results.trend = good;
  heading('Yearly greenness and built-up index');
  var kept = good.map(function(p) { return p.year; });
  var dropped = trendYears.filter(function(year) { return kept.indexOf(year) < 0; });
  print('Years left out (under 80% clear images): ' + (dropped.join(', ') || 'none'));
  [
    ['NDVI', '1b7f3b', 'Mean NDVI (vegetation)'],
    ['NDBI', 'd7301f', 'Mean NDBI (built-up and bare soil)']
  ].forEach(function(s) {
    print(chart('LineChart', 'number', ['Year', s[0]],
      good.map(function(p) { return [p.year, p[s[0]]]; }), {
        title: s[2],
        colors: [s[1]],
        lineWidth: 2,
        pointSize: 5,
        legend: {position: 'none'},
        hAxis: {format: '####', title: 'Dry season, by ending year'}
      }));
  });
}

function showTreeLoss(result) {
  var lookup = toLookup(result.loss);
  var base = toLookup(result.base)[1] || 0;
  var rows = [];
  for (var year = 2001; year <= HANSEN_LAST; year++) {
    rows.push([year, lookup[year - 2000] || 0]);
  }
  results.treeLoss = sum(rows.map(function(r) { return r[1]; }));
  heading('Tree cover loss');
  print('Tree cover in 2000: ' + round(base, 1) + ' km²');
  print('Lost 2001-' + HANSEN_LAST + ': ' + round(results.treeLoss, 2) + ' km²' +
    (base ? ' (' + round(100 * results.treeLoss / base, 1) + '% of the 2000 tree cover)' : ''));
  print(chart('ColumnChart', 'number', ['Year', 'Loss (km²)'], rows, {
    title: 'Tree cover loss per year',
    colors: ['1b7f3b'],
    legend: {position: 'none'},
    hAxis: {format: '####'},
    vAxis: {title: 'Loss (km²)', viewWindow: {min: 0}}
  }));
}

function showFindings() {
  heading('Main findings, ' + FIRST + ' to ' + LAST);
  if (results.failed) {
    print('INCOMPLETE: at least one step above failed, so some findings are missing.');
  }
  if (results.changedShare !== undefined) {
    print('• ' + round(100 * results.changedShare, 0) + '% of the mapped land changed class.');
  }
  (results.net || []).slice()
    .sort(function(a, b) { return Math.abs(b.change) - Math.abs(a.change); })
    .forEach(function(n) {
      print('• ' + n.name + (n.change >= 0 ? ' gained ' : ' lost ') +
        round(Math.abs(n.change), 1) + ' km² (' + round(n.start, 1) + ' to ' +
        round(n.end, 1) + ' km²).');
    });
  var newBuilt = (results.flows || []).filter(function(f) { return f.to === 'Built-up'; });
  if (newBuilt.length) {
    print('• Most new built-up land was ' + newBuilt[0].from.toLowerCase() + ' in ' + FIRST +
      ' (' + round(newBuilt[0].km2, 1) + ' of ' +
      round(sum(newBuilt.map(function(f) { return f.km2; })), 1) + ' km²).');
  }
  if (results.trend) {
    ['NDVI', 'NDBI'].forEach(function(band) {
      var average = function(from, to) {
        return round(mean(results.trend
          .filter(function(p) { return p.year >= from && p.year <= to; })
          .map(function(p) { return p[band]; })), 3);
      };
      print('• Mean ' + band + ': ' + average(2000, 2005) + ' in 2000-2005, ' +
        average(2022, 2026) + ' in 2022-2026.');
    });
  }
  if (results.treeLoss !== undefined) {
    print('• Tree cover loss, 2001-' + HANSEN_LAST + ': ' + round(results.treeLoss, 2) + ' km².');
  }
  heading('Before you use these results');
  print('• Map accuracy is not measured yet. Check at least 50 random points per class ' +
    'in Google Earth.');
  print('• Differences of a few km² may not be real change.');
  print('• Homes under trees are often mapped as tree cover, so built-up area is ' +
    'probably underestimated.');
}

var steps = [
  {
    name: 'Landsat scene counts',
    value: function() {
      return ee.List(EPOCHS.map(function(year) {
        return drySeasons(year - 1, year + 1).size();
      }));
    },
    done: function(counts) {
      heading('Landsat scenes used for each map');
      print(chart('Table', 'string', ['Year', 'Scenes'],
        EPOCHS.map(function(year, i) { return [String(year), counts[i]]; })));
    }
  },
  {
    name: 'tree cover loss',
    value: function() {
      return ee.Dictionary({
        base: groupedKm2(trees2000.selfMask().toInt()),
        loss: groupedKm2(lossYear)
      });
    },
    done: showTreeLoss
  },
  {name: 'yearly trend', value: function() { return trend; }, done: showTrend},
  {
    name: 'classifier check',
    value: function() {
      return test.classify(classifier).errorMatrix('class', 'classification', CLASS_IDS).array();
    },
    done: function(matrix) {
      var correct = sum(matrix.map(function(row, i) { return row[i]; }));
      heading('Agreement with reference labels');
      print('Overall: ' + round(100 * correct / sum(matrix.map(sum)), 1) +
        '%. This uses points that never changed, so it is NOT the true map accuracy.');
      print(chart('Table', 'string', ['Reference / mapped'].concat(CLASS_NAMES),
        matrix.map(function(row, i) { return [CLASS_NAMES[i]].concat(row); })));
    }
  }
].concat(EPOCHS.map(areaStep), [
  {
    name: 'land cover transitions',
    value: function() { return groupedKm2(transitionCodes); },
    done: function(groups) {
      showAreas();
      showTransitions(groups);
    },
    failed: showAreas
  },
  {
    name: 'Dynamic World cross-check',
    value: function() {
      return ee.Dictionary({
        area: groupedKm2(dynamicWorld),
        same: groupedKm2(after.eq(dynamicWorld).toInt())
      });
    },
    done: function(result) {
      var area = toLookup(result.area);
      var same = toLookup(result.same);
      var agree = same[1] || 0;
      heading('Cross-check of the ' + LAST + ' map with Dynamic World');
      print('Area where both maps agree: ' + round(100 * agree / (agree + (same[0] || 0)), 1) + '%');
      print(chart('Table', 'string', ['Class', 'This map (km²)', 'Dynamic World (km²)'],
        CLASS_NAMES.map(function(name, i) {
          var mine = results.area[LAST] ? round(results.area[LAST][i], 2) : null;
          return [name, mine, round(area[i + 1] || 0, 2)];
        })));
    }
  }
]);

function runSteps(index) {
  if (index === steps.length) {
    showFindings();
    return;
  }
  var step = steps[index];
  step.value().evaluate(function(result, error) {
    if (error) {
      results.failed = true;
      print('Step failed (' + step.name + '): ' + error);
      if (/timed out|memory/i.test(error)) {
        print('Lower POINTS_PER_CLASS and run again, or use the exports in the Tasks tab.');
      }
      if (step.failed) {
        step.failed();
      }
    } else {
      step.done(result);
    }
    runSteps(index + 1);
  });
}

// ---------------------------------------------------------------------------
// 8. Map: 2000 on the left, 2026 on the right. Drag the divider to compare.
// ---------------------------------------------------------------------------

function showMaps() {
  var falseColour = {bands: ['nir', 'red', 'green'], min: 0, max: 0.4};
  var classVis = {min: 1, max: 5, palette: CLASS_COLORS};
  var outline = aoiFc.style({color: '191919', fillColor: '00000000', width: 2});

  var maps = [[FIRST, before], [LAST, after]].map(function(item) {
    var map = ui.Map();
    map.addLayer(composite(item[0]).clip(aoi), falseColour, 'Satellite image ' + item[0], false);
    map.addLayer(item[1], classVis, 'Land cover ' + item[0]);
    return map;
  });
  maps[1].addLayer(changedTo, {min: 0, max: 5, palette: [UNCHANGED].concat(CLASS_COLORS)},
    'Changed land only (grey = same)', false);
  maps.forEach(function(map, i) {
    map.addLayer(outline, {}, 'Boalkhali Upazila');
    map.add(ui.Label(String(i === 0 ? FIRST : LAST), {
      position: i === 0 ? 'top-left' : 'top-right',
      fontWeight: 'bold',
      fontSize: '20px'
    }));
  });

  var legend = ui.Panel({style: {position: 'bottom-left', padding: '8px'}});
  legend.add(ui.Label('Land cover', {fontWeight: 'bold', margin: '0 0 4px'}));
  CLASS_NAMES.forEach(function(name, i) {
    legend.add(ui.Panel([
      ui.Label('', {backgroundColor: '#' + CLASS_COLORS[i], padding: '8px', margin: '0 6px 4px 0'}),
      ui.Label(name, {margin: '0 0 4px'})
    ], ui.Panel.Layout.flow('horizontal')));
  });
  maps[0].add(legend);

  ui.Map.Linker(maps);
  ui.root.widgets().reset([ui.SplitPanel({
    firstPanel: maps[0],
    secondPanel: maps[1],
    orientation: 'horizontal',
    wipe: true,
    style: {stretch: 'both'}
  })]);
  maps[0].centerObject(aoi, 12);
}

// ---------------------------------------------------------------------------
// 9. Exports to Google Drive. Click RUN beside each one in the Tasks tab.
// ---------------------------------------------------------------------------

function addExports() {
  EPOCHS.forEach(function(year) {
    Export.image.toDrive({
      image: landCover(year).toByte(),
      description: 'boalkhali_land_cover_' + year,
      folder: 'boalkhali_land_use',
      region: aoi,
      scale: 30,
      crs: CRS,
      maxPixels: 1e9
    });
  });

  var areaTable = ee.FeatureCollection(EPOCHS.map(function(year) {
    return ee.FeatureCollection(groupedKm2(landCover(year)).map(function(group) {
      group = ee.Dictionary(group);
      var id = group.getNumber('code');
      return ee.Feature(null, {
        year: year,
        class: ee.List(CLASS_NAMES).get(id.subtract(1)),
        km2: group.get('sum')
      });
    }));
  })).flatten();

  var transitionTable = ee.FeatureCollection(groupedKm2(transitionCodes).map(function(group) {
    group = ee.Dictionary(group);
    var code = group.getNumber('code');
    return ee.Feature(null, {
      from: ee.List(CLASS_NAMES).get(code.divide(10).floor().subtract(1)),
      to: ee.List(CLASS_NAMES).get(code.mod(10).subtract(1)),
      km2: group.get('sum')
    });
  }));

  [
    [areaTable, 'boalkhali_area_by_class', ['year', 'class', 'km2']],
    [transitionTable, 'boalkhali_transitions', ['from', 'to', 'km2']],
    [trend, 'boalkhali_ndvi_ndbi', ['year', 'NDVI', 'NDBI', 'clear']]
  ].forEach(function(item) {
    Export.table.toDrive({
      collection: item[0],
      description: item[1],
      folder: 'boalkhali_land_use',
      fileFormat: 'CSV',
      selectors: item[2]
    });
  });
}

// ---------------------------------------------------------------------------
// 10. Check the boundary, then start
// ---------------------------------------------------------------------------

print('Script version 2');

ee.Dictionary({
  polygons: aoiFc.size(),
  names: aoiFc.aggregate_array('shapeName'),
  km2: aoi.area(1).divide(1e6)
}).evaluate(function(info, error) {
  if (error) {
    print('Could not load the boundary: ' + error);
    return;
  }
  print('Boundary: ' + (info.names.join(', ') || 'your own asset') + ', ' +
    round(info.km2, 1) + ' km²');
  if (Math.abs(info.km2 - PUBLISHED_KM2) / PUBLISHED_KM2 > 0.25) {
    print('STOPPED: Boalkhali is about ' + PUBLISHED_KM2 + ' km², so this boundary looks wrong. ' +
      'Upload your own boundary under Assets and set MY_BOUNDARY.');
    return;
  }
  results.aoiKm2 = info.km2;
  showMaps();
  addExports();
  print('Working. Results appear below one step at a time and can take several minutes.');
  runSteps(0);
});
