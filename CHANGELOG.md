# Changelog — Orca Image to 3MF Studio

## v1.1.0 (2026-12-12)
- **C++ Vector & Geometry Engine (`contourpy`, `shapely`, `edt`, `pillow`):** Upgraded contour tracing to C++ Marching Squares (`contourpy`), added GEOS polygon validation & topology-preserving simplification (`shapely`), C++ Euclidean Distance Transform (`edt`) fringe halo decontamination, Lanczos resampling (`pillow`), and **Safe Center** (Polylabel/EDT) automatic interior centering for NFC/Magnet pockets.
- **1-Click Recipe Presets & Simple/Advanced UI:** Added 4 instant recipe cards (*25mm NFC Keychain*, *Fridge Magnet 8×3mm*, *Raised Logo Badge*, *Single-Nozzle Coaster*) and tucked expert parameters into collapsible Advanced accordions.
- **Front / Back Flip + Offline 3D Preview:** Added 1-click Back View (mirrored NFC/Magnet inspection) and an offline draggable 3D preview right inside the panel.
- **Undo (`Ctrl+Z`), Local Presets & Live Estimator:** Added drag undo history, `localStorage` Save/Load presets, and a live PLA weight / color-swap / 0-error estimate bar.
- **Ultrawide, HiDPI & OrcaSlicer 2.5 Pages Compatibility:** Centered responsive `max-width: 1120px` layout, `devicePixelRatio` + `ResizeObserver` canvas sync, hardened dark-mode CSS, and both `get_ui()` + `get_html()`.

## v1.0.0 (2026-12-08)
- Initial release with `manifold3d` smooth vector contours, chroma-aware quantizer (2–20 colors), Contour/Plaque/Circle backing, external drag Keychain Loop, and Recessed/Embedded NFC & Magnet cavities.
