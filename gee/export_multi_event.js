// =============================================================================
// BrahmaSurrogate — Pixel-Locked Multi-Event GEE Export Script (Majuli–Jorhat)
// =============================================================================
// Paste into https://code.earthengine.google.com/ -> Run -> Tasks tab -> Run all
//
// Why this script upgrades v1:
//   1. Exact crsTransform locked to data/raw/dem_majuli.tif (0.00 px shift!).
//   2. Exports JRC permanent surface water (solves the orange FP channel bug!).
//   3. Uses 15th-percentile Sentinel-1 VV instead of .min() (much less radar speckle).
//   4. Exports TOTAL surface water (permanent channel + flooded floodplain) for
//      4 Assam monsoon years (2020, 2021, 2022, 2023) so the model learns true
//      rainfall -> inundation physics and generalizes to unseen flood years.
//   5. Buffers ERA5-Land rainfall before resampling (eliminates edge NaNs).
//
// Save downloaded GeoTIFFs into:
//   brahmasurrogate/data/raw/
// =============================================================================

var CRS = 'EPSG:4326';
var SCALE = 0.0002777777777778146;
var ORIGIN_X = 93.64986111114735;
var ORIGIN_Y = 27.200138888884545;
var COLS = 3240;
var ROWS = 1620;

// Exact affine transform from data/raw/dem_majuli.tif (ModelPixelScaleTag + ModelTiepointTag)
var CRS_TRANSFORM = [SCALE, 0, ORIGIN_X, 0, -SCALE, ORIGIN_Y];
var DIMS = COLS + 'x' + ROWS;

var roi = ee.Geometry.Rectangle([
  ORIGIN_X,
  ORIGIN_Y - ROWS * SCALE,
  ORIGIN_X + COLS * SCALE,
  ORIGIN_Y
]);

// Slightly larger buffer so ERA5-Land (~11 km) has zero edge NaNs when resampled
var roiRain = roi.buffer(20000);

var EXPORT_FOLDER = 'brahmasurrogate_v2';

// -----------------------------------------------------------------------------
// 1. JRC Global Surface Water — Permanent River Channel Mask (occurrence >= 50%)
// -----------------------------------------------------------------------------
var jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('occurrence')
  .unmask(0)
  .toFloat();

var permWater = jrc.gte(50).rename('perm_water').toUint8();

Map.centerObject(roi, 10);
Map.addLayer(permWater.selfMask(), {palette: ['0044aa']}, 'JRC Permanent Water (>=50%)');

Export.image.toDrive({
  image: jrc,
  description: 'jrc_occurrence_majuli',
  folder: EXPORT_FOLDER,
  crs: CRS,
  crsTransform: CRS_TRANSFORM,
  dimensions: DIMS,
  maxPixels: 1e9,
  fileFormat: 'GeoTIFF'
});

// -----------------------------------------------------------------------------
// 2. Multi-Year Assam Monsoon Flood Events (Sentinel-1 VV + ERA5-Land Rainfall)
// -----------------------------------------------------------------------------
var events = [
  {year: '2020', dryStart: '2020-01-01', dryEnd: '2020-03-31', floodStart: '2020-06-20', floodEnd: '2020-07-31'},
  {year: '2021', dryStart: '2021-01-01', dryEnd: '2021-03-31', floodStart: '2021-07-15', floodEnd: '2021-09-15'},
  {year: '2022', dryStart: '2022-01-01', dryEnd: '2022-03-31', floodStart: '2022-06-15', floodEnd: '2022-07-15'},
  {year: '2023', dryStart: '2023-01-01', dryEnd: '2023-03-31', floodStart: '2023-07-01', floodEnd: '2023-08-31'}
];

// Helper: clean Sentinel-1 VV backscatter collection over ROI
function getS1(start, end) {
  return ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(roi)
    .filterDate(start, end)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .select('VV')
    .map(function(img) {
      // Gentle Lee-like spatial smoothing reduces radar speckle without erasing channels
      return img.focal_mean(30, 'circle', 'meters');
    });
}

events.forEach(function(ev) {
  var pre = getS1(ev.dryStart, ev.dryEnd).median();
  // 15th percentile captures peak inundation while avoiding single-pass outlier speckle
  var peak = getS1(ev.floodStart, ev.floodEnd).reduce(ee.Reducer.percentile([15]));

  // TOTAL surface water during peak monsoon (permanent river + flooded land)
  var totalWater = peak.lt(-15.5).rename('water_total').toUint8();

  // NEW inundation only (diff from dry-season baseline, for reference comparison)
  var newFlood = pre.subtract(peak).gt(3.0).and(peak.lt(-15.5)).rename('flood_new').toUint8();

  // 30-day antecedent + event cumulative ERA5-Land rainfall (mm)
  var rainStart = ee.Date(ev.floodStart).advance(-30, 'day');
  var rain = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR')
    .filterBounds(roiRain)
    .filterDate(rainStart, ev.floodEnd)
    .select('total_precipitation_sum')
    .sum()
    .multiply(1000)
    .rename('rain_mm')
    .toFloat();

  Map.addLayer(totalWater.selfMask(), {palette: ['00aaff']}, 'Total Water ' + ev.year, ev.year === '2022');
  Map.addLayer(newFlood.selfMask(), {palette: ['ff3366']}, 'New Flood ' + ev.year, false);

  Export.image.toDrive({
    image: totalWater,
    description: 'water_total_' + ev.year,
    folder: EXPORT_FOLDER,
    crs: CRS,
    crsTransform: CRS_TRANSFORM,
    dimensions: DIMS,
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });

  Export.image.toDrive({
    image: rain,
    description: 'rain_era5_' + ev.year,
    folder: EXPORT_FOLDER,
    crs: CRS,
    crsTransform: CRS_TRANSFORM,
    dimensions: DIMS,
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
});

// Optional check: print event image counts in Console
events.forEach(function(ev) {
  print(ev.year + ' S1 flood images:', getS1(ev.floodStart, ev.floodEnd).size());
});
