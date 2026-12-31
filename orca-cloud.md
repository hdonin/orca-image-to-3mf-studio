Turn any AI prompt, logo, mascot, or SVG into a watertight, multicolor 3D-printable .3MF directly inside OrcaSlicer — complete with face-down PEI finish, keychain rings, NFC pockets, and magnet recesses.

![Orca Image to 3MF Studio v1.3.0 — Prompt or Logo to Multicolor .3MF](https://raw.githubusercontent.com/hdonin/orca-image-to-3mf-studio/main/img/banner1.png)

## What's New in v1.3.0

- **Built-In Multi-AI Art Studio (6 Providers):** Don't have a graphic designer? Switch to the new **AI Art Studio** tab, pick from **9 3D-print presets** (Mascot Keychain, Logo Badge, Chibi, Vintage Coaster, Botanical, Esports Emblem, Monogram, 2-Color Silhouette, or Custom Freeform Prompt), and generate flat, closed-shape vector art ready for 4-color AMS / ACE Pro / MMU printing.
- **Free-Tier AI Included:** Works out of the box with **Cloudflare Workers AI** (~200 free FLUX.1-schnell images/day), plus **Pollinations.ai**, **Hugging Face**, **Google Gemini**, **OpenAI**, and **Local Ollama**.
- **Sharper 200px Vector Engine:** Automatic margin cropping, outline-preserving edge cleanup, and stray-island pruning keep bold dark outlines crisp and eliminate ghost edges in 2D contour previews.
- **Native Plugins → Configuration Panel:** Manage AI provider keys, an automatic **AI Art Save Folder**, and an optional **Custom Export Folder** right inside OrcaSlicer's plugin settings.
- **1-Click PNG Download & Clear:** Save any generated artwork as a PNG or remove/swap images instantly without restarting.

![4 One-Click Production Recipes — NFC Keychains, Magnets, Badges & Coasters](https://raw.githubusercontent.com/hdonin/orca-image-to-3mf-studio/main/img/banner2.png)

## 4 One-Click Production Recipes

- **25mm NFC Keychain:** Face-down textured PEI front, custom contour outline, drag-to-place keyring loop, 25.6mm NFC tag recess, and a matching snap-in back cover cap.
- **Fridge Magnet 8×3mm:** Face-down contour body with a Polylabel Safe-Center Ø8.3mm cylindrical magnet recess — inspect clearance live in the mirrored **Back (NFC/Magnet)** view.
- **Raised Logo Badge:** Crisp multi-height 3D relief extrusion on a 55mm disc for brand plaques, pins, and medallions.
- **Single-Nozzle Coaster:** Automatic layer-height step swaps on a 95mm disc so even single-extruder printers can produce vibrant multicolor prints without an AMS.

![Built-In Multi-AI Art Studio with 6 Providers](https://raw.githubusercontent.com/hdonin/orca-image-to-3mf-studio/main/img/banner3.png)

## Built for Real OrcaSlicer 2.5+ Print Beds

- **Zero Profile Overwrites:** Exported `.3MF` assemblies map every color layer, backing plate, and NFC cover cap to your active filament slots while leaving your printer, plate, and process presets untouched.
- **Watertight Geometry:** Powered by `manifold3d` CSG, C++ Marching Squares (`contourpy`), and `Shapely` for clean, 0-open-edge meshes ready to slice immediately.
- **7 Built-In Languages:** English, Português, Español, Deutsch, Français, 中文, and 日本語, saved automatically.

![Clean Vector Meshes and Native OrcaSlicer Integration](https://raw.githubusercontent.com/hdonin/orca-image-to-3mf-studio/main/img/banner4.png)

## Quick Start

1. Open **Orca Image to 3MF Studio** in OrcaSlicer 2.5+.
2. Choose a recipe at the top (**25mm NFC Keychain**, **Fridge Magnet**, **Raised Badge**, or **Single-Nozzle Coaster**).
3. Drop any PNG/JPG/WebP/SVG in **Upload Image**, or open **AI Art Studio** to generate flat 3D-ready art from a text prompt (configure your preferred AI provider anytime in **Plugins → Configuration**).
4. Drag the blue keyring loop and amber NFC/magnet pocket (or click **Safe Center**), click **Match Orca Filaments**, and export your multicolor `.3MF`.

---

If this plugin saves you time or helps your 3D printing shop, consider supporting continued development: [Support SevenLabs 3D on Ko-fi](https://ko-fi.com/sevenlabs3d)
