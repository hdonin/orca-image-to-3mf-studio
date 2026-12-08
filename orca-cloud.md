# Orca Image to 3MF Studio

100% offline **PNG / JPG / WebP / SVG → Multicolor `.3MF` & `.STL`** studio directly inside OrcaSlicer 2.5+. Pure Python + NumPy, zero uploads, zero ads, strictly **Low risk**.

## Key Features
- **Perceptual Color Quantization (2–8 Colors):** Pure-NumPy K-Means++ with automatic background removal (alpha + corner flood-fill BG Cut) and speck cleanup (`mm²`).
- **Match Loaded Orca Filaments:** 1-click snapping of image colors to the actual filament colors loaded in your open OrcaSlicer project.
- **3 Print Modes:**
  - **Face-Down AMS (Smooth PEI Top):** Mirrors X and lays color inlays flush on layer 1 for glass-smooth multicolor faces.
  - **Raised Relief (AMS / ACE Pro):** Independent per-color heights on a watertight base.
  - **Single-Nozzle Step Swaps:** Ascending color heights with automatic Pause / Color Swap layer numbers.
- **NFC Tag & Magnet Pockets:** Presets for **25 mm / 30 mm NFC Stickers (Back Recess)**, **25 mm / 30 mm Embedded Sealed NFC Coins** (with automatic pause layer calculation), **6×2 / 8×3 / 10×2 mm Magnets**, and custom cavities.
- **Keychain Loops & 0-Error Geometry:** Watertight top/left keychain rings and 0 open edges across all modes, localized in 7 languages (EN, PT, ES, DE, FR, ZH, JA).
