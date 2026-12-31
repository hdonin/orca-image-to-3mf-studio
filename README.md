# Orca Image to 3MF Studio (v1.3.0)

Turn any AI prompt, logo, mascot, PNG, JPG, WebP, or SVG into a watertight, multicolor 3D-printable `.3MF` directly inside **OrcaSlicer 2.5+**.

![Orca Image to 3MF Studio v1.3.0](img/banner1.png)

## Key Features

- **Multi-AI Art Studio (6 Providers):** Generate flat, closed-shape, 3D-print-ready vector art inside OrcaSlicer using **Cloudflare Workers AI** (~200 free FLUX.1-schnell generations/day), **Pollinations.ai**, **Hugging Face**, **Google Gemini**, **OpenAI**, or **Local Ollama**.
- **9 Pre-Tuned 3D-Print Prompt Presets:** Keychain Mascot, Logo Badge, Chibi Cute, Retro Circular Coaster, Botanical, Gaming/Esports, Monogram Text, 2-Color Silhouette, and Custom Freeform Prompt — with 2-Color, 4-Color AMS, and 6-Color Vibrant palettes.
- **4 One-Click Production Recipes:** `25mm NFC Keychain` (with snap-in cover cap), `Fridge Magnet 8×3mm`, `Raised Logo Badge`, and `Single-Nozzle Coaster` (layer-height step swaps).
- **Interactive Front / Back (Mirrored) / 3D Preview:** Drag-to-place keyring loops and NFC/magnet pockets with `Ctrl+Z` undo and Polylabel **Safe Center** auto-snapping.
- **200px Auto-Crop Vector Engine:** Automatically trims empty margins, preserves bold dark outlines during fringe cleanup, and prunes stray background islands for crisp `manifold3d` + `contourpy` + `Shapely` watertight meshes (0 open edges).
- **Printer-Preserving Multicolor `.3MF`:** Maps quantized colors, base backing, and NFC caps cleanly to AMS / ACE Pro / MMU slots without overwriting your active OrcaSlicer printer or process presets.
- **Native `Plugins → Configuration` Panel:** Manage AI credentials, automatic **AI Art Save Folder**, and optional **Custom Export Folder** (with automatic fallback to Instant Download).
- **7 Built-In Languages:** English, Português, Español, Deutsch, Français, 中文, and 日本語.

![4 One-Click Production Recipes](img/banner2.png)

![Built-In Multi-AI Art Studio](img/banner3.png)

![Native OrcaSlicer Integration](img/banner4.png)

## Installation

Install directly from **Orca Cloud** inside OrcaSlicer 2.5+, or download `orca_image_to_3mf_studio_any.py` from the latest GitHub Release and place it in your OrcaSlicer plugins directory.

### Optional: Setting Up Free Cloudflare Workers AI

1. In OrcaSlicer, open **Plugins → Configuration → Orca Image to 3MF Studio**.
2. Select **Cloudflare Workers AI** (`@cf/black-forest-labs/flux-1-schnell`, ~200 free images/day).
3. Enter your free Cloudflare Account ID and Workers AI API Token, then click **Save Configuration**.
4. Return to the **AI Art Studio** tab and generate 3D-ready multicolor art in seconds.

## License

MIT License — see [LICENSE](LICENSE).

---

If this plugin helps your workflow or 3D print shop, you can support ongoing development here: [Support SevenLabs 3D on Ko-fi](https://ko-fi.com/sevenlabs3d)
