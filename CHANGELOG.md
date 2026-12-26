# Changelog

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
