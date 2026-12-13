# Orca Image to 3MF Studio

100% offline **PNG / JPG / WebP / SVG → Smooth Vector Multicolor `.3MF` & `.STL`** studio directly inside OrcaSlicer 2.5+. Powered by **`manifold3d` + `contourpy` + `shapely` + `edt` + `pillow`**, zero uploads, zero ads, strictly **Low risk**.

## Key Features (v1.1.0)
- **C++ Smooth Vector Engine (`contourpy` + `shapely` + `manifold3d`):** Silky-smooth sub-pixel vector contours with topology-preserving polygon cleanup and mathematically watertight `0 open edges` 3D CSG booleans.
- **1-Click Visual Recipe Presets:** Instant presets for **25mm NFC Keychain**, **Fridge Magnet 8×3mm**, **Raised Logo Badge**, and **Single-Nozzle Coaster**.
- **Interactive Front / Back / 3D Preview + Safe Center:** Drag the keychain loop freely outside any edge, flip to the Back view to inspect NFC/Magnet clearance, orbit the offline 3D preview, or click **Safe Center** (Polylabel/EDT) to auto-place pockets at the widest interior point.
- **Perceptual Color Quantization (2–20 Colors):** Chroma-aware K-Means++, Lanczos resampling (`pillow`), C++ `edt` fringe halo cleanup, and 1-click **Match Orca Filaments**.
- **3 Print Modes:** **Face-Down AMS** (flush PEI inlays), **Raised Relief** (independent per-color heights), and **Single-Nozzle Step Swaps** (automatic pause/swap layers).
- **Workflow & Ultrawide Polish:** Collapsible Advanced Settings, `Ctrl+Z` Undo, local saved presets (`localStorage`), live PLA weight/swap estimator, responsive `max-width: 1120px` HiDPI layout, and 7 languages (EN, PT, ES, DE, FR, ZH, JA).
