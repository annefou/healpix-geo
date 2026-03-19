//! HEALPix geometry for JavaScript/WASM.
//!
//! Provides the functions needed by web viewers to render HEALPix cells:
//! - `pixcoord2vec_nest`: get 3D cartesian position within a cell (sphere)
//! - `cell_lonlat`: get lon/lat position within a cell with ellipsoid support
//! - `cell_vertices_lonlat`: get 4 corner lon/lat of a cell with ellipsoid support
//! - `bit_combine`: Morton/Z-order bit interleaving for texture mapping
//!
//! Uses `cdshealpix` for the core HEALPix math and `geodesy` for ellipsoid
//! corrections. Supports nside up to 2^29 (no 32-bit integer limitation).

use wasm_bindgen::prelude::*;

/// Convert authalic latitude (radians) to geodetic latitude (radians) on WGS84.
/// Snyder (1987) series expansion — same algorithm as healpix-geo's geodesy-based conversion.
fn authalic_to_geodetic_wgs84(beta: f64) -> f64 {
    // WGS84 eccentricity squared
    const E2: f64 = 0.00669437999014;
    const E4: f64 = E2 * E2;
    const E6: f64 = E4 * E2;
    const A1: f64 = E2 / 3.0 + 31.0 * E4 / 180.0 + 59.0 * E6 / 560.0;
    const A2: f64 = 17.0 * E4 / 360.0 + 61.0 * E6 / 1260.0;
    const A3: f64 = 383.0 * E6 / 45360.0;
    beta + A1 * (2.0 * beta).sin() + A2 * (4.0 * beta).sin() + A3 * (6.0 * beta).sin()
}

// --- Sphere-based functions (for Three.js / gridlook) ---

/// Returns [x, y, z] unit vector for a position within a HEALPix nested cell.
/// Coordinates are on the unit sphere (no ellipsoid correction).
#[wasm_bindgen]
pub fn pixcoord2vec_nest(depth: u8, hash: u64, dx: f64, dy: f64) -> Box<[f64]> {
    let dx = dx.clamp(0.0, 1.0 - 1e-15);
    let dy = dy.clamp(0.0, 1.0 - 1e-15);
    let (lon, lat) = cdshealpix::nested::sph_coo(depth, hash, dx, dy);
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    Box::new([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat])
}

/// Convenience wrapper that takes nside instead of depth.
#[wasm_bindgen]
pub fn pixcoord2vec_nest_nside(nside: u32, hash: u64, dx: f64, dy: f64) -> Box<[f64]> {
    let depth = nside.trailing_zeros() as u8;
    pixcoord2vec_nest(depth, hash, dx, dy)
}

// --- Ellipsoid-aware functions (for MapLibre / GeoJSON) ---

/// Returns [lon_deg, lat_deg] for a position within a HEALPix cell on WGS84.
/// `dx` and `dy` are fractional positions within the cell, both in [0, 1].
#[wasm_bindgen]
pub fn cell_lonlat(depth: u8, hash: u64, dx: f64, dy: f64) -> Box<[f64]> {
    let dx = dx.clamp(0.0, 1.0 - 1e-15);
    let dy = dy.clamp(0.0, 1.0 - 1e-15);
    let (lon, lat) = cdshealpix::nested::sph_coo(depth, hash, dx, dy);
    let geodetic_lat = authalic_to_geodetic_wgs84(lat);
    Box::new([((lon.to_degrees() + 180.0).rem_euclid(360.0)) - 180.0, geodetic_lat.to_degrees()])
}

/// Returns the 4 corner vertices of a cell as [lon0,lat0, lon1,lat1, ...] in degrees on WGS84.
/// Corners are in order: S, E, N, W.
#[wasm_bindgen]
pub fn cell_vertices_lonlat(depth: u8, hash: u64) -> Box<[f64]> {
    let corners = cdshealpix::nested::vertices(depth, hash);
    let mut result = [0.0f64; 8];
    for (i, (lon, lat)) in corners.iter().enumerate() {
        let geodetic_lat = authalic_to_geodetic_wgs84(*lat);
        result[i * 2] = ((lon.to_degrees() + 180.0).rem_euclid(360.0)) - 180.0;
        result[i * 2 + 1] = geodetic_lat.to_degrees();
    }
    Box::new(result)
}

/// Returns [lon_deg, lat_deg] for a position within a cell, taking nside instead of depth.
#[wasm_bindgen]
pub fn cell_lonlat_nside(nside: u32, hash: u64, dx: f64, dy: f64) -> Box<[f64]> {
    cell_lonlat(nside.trailing_zeros() as u8, hash, dx, dy)
}

/// Returns 4 corner vertices for a cell, taking nside instead of depth.
#[wasm_bindgen]
pub fn cell_vertices_lonlat_nside(nside: u32, hash: u64) -> Box<[f64]> {
    cell_vertices_lonlat(nside.trailing_zeros() as u8, hash)
}

// --- Sphere-based vertex function (no ellipsoid) ---

/// Returns the 4 corner vertices of a cell as [lon,lat, ...] in radians on the sphere.
#[wasm_bindgen]
pub fn vertices_nest(depth: u8, hash: u64) -> Box<[f64]> {
    let [(lon_s, lat_s), (lon_e, lat_e), (lon_n, lat_n), (lon_w, lat_w)] =
        cdshealpix::nested::vertices(depth, hash);
    Box::new([lon_s, lat_s, lon_e, lat_e, lon_n, lat_n, lon_w, lat_w])
}

// --- Utility functions ---

/// Morton/Z-order bit interleaving: combines i and j into a single index.
#[wasm_bindgen]
pub fn bit_combine(x: u32, y: u32) -> u64 {
    let zoc = cdshealpix::nested::zordercurve::get_zoc(29);
    zoc.ij2h(x, y)
}

/// Returns the depth (level) for a given nside value.
#[wasm_bindgen]
pub fn nside_to_depth(nside: u32) -> u8 {
    nside.trailing_zeros() as u8
}
