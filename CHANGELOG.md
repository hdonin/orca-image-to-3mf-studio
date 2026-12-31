# Changelog

## v1.3.0 (2026-12-31)
- **Built-In Multi-AI Art Studio (6 Providers):** Added an integrated AI Art Studio tab supporting Cloudflare Workers AI (free ~200 FLUX.1-schnell images/day), Pollinations.ai, Hugging Face, Google Gemini, OpenAI, and Local Ollama.
- **9 3D-Print Prompt Presets & Palette Modes:** Pre-engineered prompt templates for flat, closed-shape vector art (Keychain Mascot, Logo Badge, Chibi, Retro Circular Coaster, Botanical, Gaming/Esports, Monogram, 2-Color Silhouette, and Custom Freeform Prompt) with 2-Color, 4-Color AMS, and 6-Color Vibrant modes, collapsible full-prompt editor, 1-click PNG download, and Remove button.
- **Native OrcaSlicer Configuration Panel:** Added a dedicated `Plugins → Configuration` screen for managing AI provider settings, an automatic AI Art Save Folder, and an optional Custom Export Folder.
- **Sharper Vectorization & Contour Preview:** Upgraded default detail resolution to 200px with automatic margin cropping, outline-preserving fringe cleanup, stray background island pruning, and a clean solid-silhouette 2D contour outline preview.
- **Full 7-Language Parity:** Updated all new controls and AI Studio strings across English, Português, Español, Deutsch, Français, 中文, and 日本語 with persistent language selection.

## v1.2.1 (2026-12-25)
- **Security Dependency Updates:** Pinned `pillow>=13.0.0` to include upstream image-decoding security fixes and pinned `manifold3d<4` for stable boolean geometry compatibility.
- **CI Dependency Sync:** Synchronized GitHub Actions publishing checks with the updated plugin dependency versions.

## v1.2.0 (2026-12-22)
- **Live OrcaSlicer Preset Sync in `.3MF` Export:** Exported multicolor `.3MF` files now preserve your active OrcaSlicer printer and process presets while automatically mapping AMS / ACE Pro filament colors.
- **Improved Orca Filament Detection:** Reads active filament slots directly from OrcaSlicer's live preset bundle for more accurate 1-click color matching.
- **Adaptive Light & Dark Theme:** Refactored all UI surfaces, cards, badges, previews, and alerts to adapt cleanly to both Light and Dark OrcaSlicer themes with high contrast.
- **Zero Permission Pop-ups:** Streamlined internal module loading so `.3MF` and `.STL` generation runs smoothly in memory without triggering runtime security prompts.

## v1.1.0 (2026-12-13)
- Added 1-click Visual Recipe Presets, interactive Front/Back/3D preview, drag-to-place keychain loop & NFC/magnet pockets with `Ctrl+Z` undo, Safe Center Polylabel snapping, and live filament/swap estimator.

## v1.0.0 (2026-12-08)
- Initial release of Orca Image to 3MF Studio for OrcaSlicer 2.5+.
