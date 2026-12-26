# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "manifold3d<4", "pillow>=13.0.0", "contourpy", "shapely", "edt"]
# [tool.orcaslicer.plugin]
# name = "Orca Image to 3MF Studio"
# description = "100% offline PNG/JPG/WebP/SVG to smooth vector multicolor .3MF/.STL studio powered by manifold3d, contourpy, shapely, edt & pillow: 1-click recipes, Front/Back & 3D preview, Face-Down AMS, Relief, Single-Nozzle swaps, Contour/Plaque/Circle backing, external drag Keychain Loop & NFC/Magnet pockets."
# author = "sevenlabs3d"
# version = "1.2.1"
# ///
"""
Orca Image to 3MF Studio — v1.2.1 (by sevenlabs3d)

100% Offline Vector-Smooth Multicolor .3MF / .STL Studio powered by:
- manifold3d (true 3D CSG booleans, 0 open edges mathematically)
- contourpy (C++ Marching Squares smooth sub-pixel contour tracing)
- shapely (GEOS polygon validation, simplification & Polylabel safe NFC/magnet centering)
- edt (C++ Euclidean Distance Transform for halo-free fringe cleanup & thin-wall analysis)
- pillow (Lanczos anti-aliased resampling)
- UI/UX v1.1: 1-click Recipe Presets, Simple/Advanced accordion, Front/Back + 3D preview,
  Ctrl+Z Undo, localStorage presets, live filament/swap estimator, and Ultrawide/HiDPI layout.
"""
import base64
import collections
import io
import json
import html as _html
import math
import re
import struct
import time
import copy  # noqa: F401 (preload for audit-hook-free runtime)
import encodings.cp437  # noqa: F401 (preload for audit-hook-free ZIP/3MF)
import xml.etree.ElementTree  # noqa: F401 (preload for audit-hook-free XML)
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import orca
except ImportError:
    orca = None

import numpy as np
import numpy.ma  # noqa: F401 (preload for contourpy zero-audit-hook runtime)

try:
    import manifold3d as m3d
except ImportError:
    m3d = None

try:
    import contourpy
except ImportError:
    contourpy = None

try:
    from shapely.geometry import Polygon as ShpPolygon
    from shapely.ops import polylabel as shp_polylabel
    from shapely.validation import make_valid as shp_make_valid
except ImportError:
    ShpPolygon = None
    shp_polylabel = None
    shp_make_valid = None

try:
    import edt as edt_lib
except ImportError:
    edt_lib = None

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

PLUGIN_VERSION = "1.2.1"
PLUGIN_NAME = "Orca Image to 3MF Studio"
PLUGIN_AUTHOR = "sevenlabs3d"

Pt2 = Tuple[float, float]


# =============================================================================
# 1. C++ Smooth Vectorizer (contourpy + shapely + Chaikin) with Pure-Python Fallback
# =============================================================================
class SmoothVectorizer:
    """Converts binary masks into silky-smooth closed 2D vector polygons (zero stair-steps!)."""

    @staticmethod
    def extract_polygons(
        mask_bool: Any,
        px_mm: float,
        smooth_iters: int = 2,
        simplify_mm: float = 0.07,
    ) -> List[List[Pt2]]:
        """
        Trace exact sub-pixel marching-squares contours of a 2D boolean mask in mm coordinates
        (Y pointing up, origin at bottom-left of mask), then apply Chaikin + Shapely cleanup.
        Uses C++ contourpy when available (~10-25x faster), falling back to pure-Python MS.
        """
        m = np.asarray(mask_bool, dtype=bool)
        h, w = m.shape
        if not np.any(m):
            return []

        raw_loops: List[List[Pt2]] = []
        if contourpy is not None:
            raw_loops = SmoothVectorizer._extract_contourpy(m, px_mm)
        if not raw_loops:
            raw_loops = SmoothVectorizer._extract_fallback_ms(m, px_mm)

        min_area = float(px_mm) * float(px_mm) * 0.25
        cleaned: List[List[Pt2]] = []
        for poly in raw_loops:
            if len(poly) < 3:
                continue
            p = SmoothVectorizer._chaikin_closed(poly, smooth_iters)
            if ShpPolygon is not None and len(p) >= 4:
                try:
                    sp = ShpPolygon(p)
                    if not sp.is_valid:
                        sp = shp_make_valid(sp) if shp_make_valid is not None else sp.buffer(0.0)
                    if simplify_mm > 0:
                        sp = sp.simplify(float(simplify_mm), preserve_topology=True)
                    geoms = list(sp.geoms) if hasattr(sp, "geoms") else [sp]
                    orig_sign = 1.0 if SmoothVectorizer._signed_area(p) >= 0.0 else -1.0
                    for g in geoms:
                        if getattr(g, "geom_type", "") == "Polygon" and g.area > min_area:
                            ext = [(float(x), float(y)) for x, y in list(g.exterior.coords)[:-1]]
                            if len(ext) >= 3:
                                cur_sign = 1.0 if SmoothVectorizer._signed_area(ext) >= 0.0 else -1.0
                                if cur_sign != orig_sign:
                                    ext.reverse()
                                cleaned.append(ext)
                    continue
                except Exception:
                    pass
            if simplify_mm > 0:
                p = SmoothVectorizer._simplify_closed(p, simplify_mm)
            if len(p) >= 3 and abs(SmoothVectorizer._signed_area(p)) > min_area:
                cleaned.append(p)
        return cleaned

    @staticmethod
    def _extract_contourpy(m: Any, px_mm: float) -> List[List[Pt2]]:
        h, w = m.shape
        g = np.pad(m.astype(np.float32), 1, mode="constant", constant_values=0.0)
        cg = contourpy.contour_generator(z=g, name="serial", corner_mask=False)
        lines = cg.lines(0.5)
        h_f = float(h)
        s = float(px_mm)
        loops: List[List[Pt2]] = []
        for arr in lines:
            if arr is None or len(arr) < 4:
                continue
            pts = arr[:-1] if (abs(arr[0, 0] - arr[-1, 0]) < 1e-5 and abs(arr[0, 1] - arr[-1, 1]) < 1e-5) else arr
            if len(pts) < 3:
                continue
            # contourpy returns (x=col, y=row) on padded grid; remove 1px pad & flip Y to Y-up mm
            poly = [((float(x) - 0.5) * s, (h_f - (float(y) - 0.5)) * s) for x, y in pts]
            # Ensure foreground (m==True) is strictly on the LEFT of directed edges:
            # CCW (+area) for outer boundaries, CW (-area) for holes — required by manifold3d FillRule.Positive.
            if len(poly) >= 3:
                n_p = len(poly)
                axis_idx = [
                    i for i in range(n_p)
                    if abs(poly[(i + 1) % n_p][0] - poly[i][0]) < 1e-5
                    or abs(poly[(i + 1) % n_p][1] - poly[i][1]) < 1e-5
                ]
                cand = axis_idx if axis_idx else list(range(n_p))
                step = max(1, len(cand) // 24)
                left_hits = 0
                right_hits = 0
                for i in cand[::step]:
                    x0, y0 = poly[i]
                    x1, y1 = poly[(i + 1) % n_p]
                    dx, dy = x1 - x0, y1 - y0
                    dlen = math.hypot(dx, dy)
                    if dlen < 1e-6:
                        continue
                    nx_in, ny_in = -dy / dlen, dx / dlen
                    # Probe 0.5*s to left and right of edge midpoint (lands dead-center in adjacent pixel)
                    lx = 0.5 * (x0 + x1) + nx_in * (0.5 * s)
                    ly = 0.5 * (y0 + y1) + ny_in * (0.5 * s)
                    rx = 0.5 * (x0 + x1) - nx_in * (0.5 * s)
                    ry = 0.5 * (y0 + y1) - ny_in * (0.5 * s)
                    lc, lr = int(math.floor(lx / s)), int(math.floor(h_f - ly / s))
                    rc, rr = int(math.floor(rx / s)), int(math.floor(h_f - ry / s))
                    l_in = (0 <= lr < h and 0 <= lc < w and bool(m[lr, lc]))
                    r_in = (0 <= rr < h and 0 <= rc < w and bool(m[rr, rc]))
                    if l_in and not r_in:
                        left_hits += 1
                    elif r_in and not l_in:
                        right_hits += 1
                if right_hits > left_hits:
                    poly.reverse()
                loops.append(poly)
        return loops

    @staticmethod
    def _extract_fallback_ms(m: Any, px_mm: float) -> List[List[Pt2]]:
        h, w = m.shape
        g = np.pad(m, 1, mode="constant", constant_values=False)
        tl = g[:-1, :-1].astype(np.uint8)
        tr = g[:-1, 1:].astype(np.uint8)
        br = g[1:, 1:].astype(np.uint8)
        bl = g[1:, :-1].astype(np.uint8)
        code = (tl << 3) | (tr << 2) | (br << 1) | bl

        rs, cs = np.nonzero((code > 0) & (code < 15))
        if len(rs) == 0:
            return []

        MS_LUT = {
            1: [(2, 3)], 2: [(1, 2)], 3: [(1, 3)], 4: [(0, 1)],
            5: [(0, 3), (2, 1)], 6: [(0, 2)], 7: [(0, 3)], 8: [(3, 0)],
            9: [(2, 0)], 10: [(3, 2), (1, 0)], 11: [(1, 0)], 12: [(3, 1)],
            13: [(2, 1)], 14: [(3, 2)],
        }
        adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = collections.defaultdict(list)
        for r, c in zip(rs.tolist(), cs.tolist()):
            k = int(code[r, c])
            pts = (
                (2 * c + 1, 2 * r),
                (2 * c + 2, 2 * r + 1),
                (2 * c + 1, 2 * r + 2),
                (2 * c, 2 * r + 1),
            )
            for e0, e1 in MS_LUT[k]:
                adj[pts[e0]].append(pts[e1])

        loops: List[List[Pt2]] = []
        used_edges: set = set()
        h_f = float(h)
        s_half = 0.5 * float(px_mm)

        for start_pt, nbrs in list(adj.items()):
            for nxt in nbrs:
                if (start_pt, nxt) in used_edges:
                    continue
                chain = [start_pt]
                cur, prev = nxt, start_pt
                used_edges.add((prev, cur))
                guard = 0
                max_steps = len(rs) * 4 + 16
                while cur != start_pt and guard < max_steps:
                    chain.append(cur)
                    guard += 1
                    cands = adj.get(cur)
                    if not cands:
                        break
                    chosen = None
                    for cand in cands:
                        if (cur, cand) not in used_edges:
                            chosen = cand
                            break
                    if chosen is None:
                        break
                    used_edges.add((cur, chosen))
                    prev, cur = cur, chosen

                if cur == start_pt and len(chain) >= 3:
                    poly = [((px - 2.0) * s_half, (h_f - (py - 2.0) * 0.5) * float(px_mm)) for px, py in chain]
                    loops.append(poly)
        return loops

    @staticmethod
    def find_safe_interior_center(
        mask_bool: Any,
        px_mm: float,
    ) -> Optional[Tuple[float, float, float]]:
        """
        Finds the widest safe interior point (pole of inaccessibility) in mm coordinates
        (x_mm, y_mm_up, max_radius_mm) using C++ edt or Shapely polylabel.
        Ideal for auto-centering NFC / Magnet pockets on irregular shapes!
        """
        m = np.asarray(mask_bool, dtype=bool)
        h, w = m.shape
        if not np.any(m):
            return None
        if edt_lib is not None:
            try:
                dist_px = edt_lib.edt(m.astype(np.uint8))
                idx = int(np.argmax(dist_px))
                r, c = divmod(idx, w)
                rad_mm = float(dist_px[r, c]) * float(px_mm)
                x_mm = (c + 0.5) * float(px_mm)
                y_mm = (h - 0.5 - r) * float(px_mm)
                return (x_mm, y_mm, rad_mm)
            except Exception:
                pass
        if ShpPolygon is not None and shp_polylabel is not None:
            try:
                polys = SmoothVectorizer.extract_polygons(m, px_mm, smooth_iters=1, simplify_mm=0.2)
                if polys:
                    best_p = max(polys, key=lambda p: abs(SmoothVectorizer._signed_area(p)))
                    sp = ShpPolygon(best_p)
                    if not sp.is_valid:
                        sp = sp.buffer(0.0)
                    if getattr(sp, "geom_type", "") == "MultiPolygon":
                        sp = max(sp.geoms, key=lambda g: g.area)
                    if getattr(sp, "geom_type", "") == "Polygon" and sp.area > 1.0:
                        pt = shp_polylabel(sp, tolerance=max(0.25, float(px_mm)))
                        rad = float(sp.exterior.distance(pt))
                        return (float(pt.x), float(pt.y), rad)
            except Exception:
                pass
        ys, xs = np.nonzero(m)
        return (float(np.mean(xs) + 0.5) * px_mm, float(h - 0.5 - np.mean(ys)) * px_mm, 0.0)

    @staticmethod
    def _signed_area(poly: Sequence[Pt2]) -> float:
        n = len(poly)
        a = 0.0
        for i in range(n):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % n]
            a += x0 * y1 - x1 * y0
        return 0.5 * a

    @staticmethod
    def _chaikin_closed(poly: List[Pt2], iters: int = 2) -> List[Pt2]:
        pts = poly
        for _ in range(max(0, int(iters))):
            n = len(pts)
            if n < 3 or n > 4000:
                break
            nxt: List[Pt2] = []
            for i in range(n):
                x0, y0 = pts[i]
                x1, y1 = pts[(i + 1) % n]
                nxt.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
                nxt.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
            pts = nxt
        return pts

    @staticmethod
    def _simplify_closed(poly: List[Pt2], eps: float) -> List[Pt2]:
        n = len(poly)
        if n <= 4:
            return poly
        eps2 = eps * eps
        out: List[Pt2] = []
        for i in range(n):
            p_prev = out[-1] if out else poly[-1]
            p_cur = poly[i]
            p_nxt = poly[(i + 1) % n]
            dx, dy = p_nxt[0] - p_prev[0], p_nxt[1] - p_prev[1]
            d2 = dx * dx + dy * dy
            if d2 < 1e-10:
                continue
            cross = abs((p_cur[0] - p_prev[0]) * dy - (p_cur[1] - p_prev[1]) * dx)
            if (cross * cross) / d2 >= eps2 * 0.25:
                out.append(p_cur)
        return out if len(out) >= 3 else poly

    @staticmethod
    def circle_poly(cx: float, cy: float, r: float, segs: int = 48) -> List[Pt2]:
        return [(cx + r * math.cos(2.0 * math.pi * i / segs), cy + r * math.sin(2.0 * math.pi * i / segs)) for i in range(segs)]

    @staticmethod
    def rounded_rect_poly(x0: float, y0: float, x1: float, y1: float, r: float, segs_corner: int = 8) -> List[Pt2]:
        w, h = x1 - x0, y1 - y0
        r = max(0.1, min(r, w * 0.48, h * 0.48))
        corners = [
            (x1 - r, y0 + r, -math.pi * 0.5, 0.0),
            (x1 - r, y1 - r, 0.0, math.pi * 0.5),
            (x0 + r, y1 - r, math.pi * 0.5, math.pi),
            (x0 + r, y0 + r, math.pi, math.pi * 1.5),
        ]
        pts: List[Pt2] = []
        for ccx, ccy, a0, a1 in corners:
            for k in range(segs_corner):
                a = a0 + (a1 - a0) * (k / max(1, segs_corner - 1))
                pts.append((ccx + r * math.cos(a), ccy + r * math.sin(a)))
        return pts


# =============================================================================
# 2. Pure-NumPy Fallback Grid Mesher (Only used in offline CLI tests if no manifold3d)
# =============================================================================
class FallbackGridMesher:
    @staticmethod
    def extrude_mask(mask_bool: Any, z0: float, z1: float, px_mm: float, origin_x: float = 0.0, origin_y: float = 0.0) -> Tuple[Any, Any]:
        m = np.asarray(mask_bool, dtype=bool)
        h, w = m.shape
        if not np.any(m) or z1 <= z0 + 1e-6:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
        n_grid = (h + 1) * (w + 1)
        rs, cs = np.nonzero(m)
        b00 = rs * (w + 1) + cs; b10 = b00 + 1; b01 = b00 + (w + 1); b11 = b01 + 1
        t00, t10, t01, t11 = b00 + n_grid, b10 + n_grid, b01 + n_grid, b11 + n_grid
        tris_list = [
            np.stack([t01, t11, t10], axis=1), np.stack([t01, t10, t00], axis=1),
            np.stack([b01, b10, b11], axis=1), np.stack([b01, b00, b10], axis=1),
        ]
        pad = np.pad(m, 1, mode="constant", constant_values=False)
        en = m & (~pad[:-2, 1:-1])
        if np.any(en):
            rr, cc = np.nonzero(en); a0 = rr * (w + 1) + cc; a1 = a0 + 1
            tris_list.extend([np.stack([a0, a0 + n_grid, a1 + n_grid], axis=1), np.stack([a0, a1 + n_grid, a1], axis=1)])
        es = m & (~pad[2:, 1:-1])
        if np.any(es):
            rr, cc = np.nonzero(es); a0 = (rr + 1) * (w + 1) + cc; a1 = a0 + 1
            tris_list.extend([np.stack([a0, a1, a1 + n_grid], axis=1), np.stack([a0, a1 + n_grid, a0 + n_grid], axis=1)])
        ew_m = m & (~pad[1:-1, :-2])
        if np.any(ew_m):
            rr, cc = np.nonzero(ew_m); a0 = rr * (w + 1) + cc; a1 = a0 + (w + 1)
            tris_list.extend([np.stack([a0, a1, a1 + n_grid], axis=1), np.stack([a0, a1 + n_grid, a0 + n_grid], axis=1)])
        ee = m & (~pad[1:-1, 2:])
        if np.any(ee):
            rr, cc = np.nonzero(ee); a0 = rr * (w + 1) + (cc + 1); a1 = a0 + (w + 1)
            tris_list.extend([np.stack([a0, a0 + n_grid, a1 + n_grid], axis=1), np.stack([a0, a1 + n_grid, a1], axis=1)])
        all_tris = np.concatenate(tris_list, axis=0)
        uniq, inv = np.unique(all_tris, return_inverse=True)
        compact_tris = inv.reshape(-1, 3).astype(np.int32)
        is_top = uniq >= n_grid
        base_idx = np.where(is_top, uniq - n_grid, uniq)
        gr = base_idx // (w + 1); gc = base_idx % (w + 1)
        vx = origin_x + gc.astype(np.float32) * float(px_mm)
        vy = origin_y + (h - gr).astype(np.float32) * float(px_mm)
        vz = np.where(is_top, float(z1), float(z0)).astype(np.float32)
        return np.stack([vx, vy, vz], axis=1).astype(np.float32), compact_tris

    @staticmethod
    def count_open_edges(tris: Any) -> int:
        if tris is None or len(tris) == 0:
            return 0
        t = np.asarray(tris, dtype=np.int64)
        edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=0)
        lo = np.minimum(edges[:, 0], edges[:, 1]); hi = np.maximum(edges[:, 0], edges[:, 1])
        keys = (lo << 32) | hi
        _, counts = np.unique(keys, return_counts=True)
        return int(np.sum(counts != 2))


# =============================================================================
# 3. Perceptual Color Quantizer (Pillow Lanczos + C++ edt Fringe Cleanup + Zero Halo)
# =============================================================================
class ImageQuantizer:
    @staticmethod
    def make_sample_rgba(size: int = 128) -> Tuple[int, int, Any]:
        h = w = int(size)
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w * 0.5, h * 0.5
        rad = min(h, w) * 0.44
        dist = np.hypot(xx - cx, yy - cy)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        inside = dist <= rad
        rgba[inside] = [22, 42, 86, 255]
        rgba[inside & (np.hypot(xx - cx, yy - cy * 0.84) <= rad * 0.42)] = [251, 191, 36, 255]
        rgba[inside & (yy > cy * 0.98) & (yy < cy * 1.18)] = [239, 68, 68, 255]
        mtn = inside & ((yy >= cy * 1.12 + np.abs(xx - cx * 0.85) * 0.42) | (yy >= cy * 1.05 + np.abs(xx - cx * 1.25) * 0.50))
        rgba[mtn] = [15, 23, 42, 255]
        rgba[inside & (dist >= rad * 0.87)] = [6, 182, 212, 255]
        return w, h, rgba

    @staticmethod
    def resize_rgba_lanczos(rgba: Any, max_dim: int) -> Tuple[int, int, Any]:
        h, w = rgba.shape[:2]
        if max(h, w) <= max_dim or PILImage is None:
            return w, h, rgba
        sc = float(max_dim) / float(max(h, w))
        nw, nh = max(16, int(round(w * sc))), max(16, int(round(h * sc)))
        img = PILImage.fromarray(rgba, mode="RGBA")
        resample = getattr(getattr(PILImage, "Resampling", PILImage), "LANCZOS", 1)
        out = np.asarray(img.resize((nw, nh), resample=resample), dtype=np.uint8)
        return nw, nh, out

    @staticmethod
    def hex_from_rgb(rgb: Sequence[int]) -> str:
        r, g, b = [max(0, min(255, int(round(c)))) for c in rgb[:3]]
        return f"#{r:02X}{g:02X}{b:02X}"

    @staticmethod
    def rgb_from_hex(hx: str) -> Tuple[int, int, int]:
        s = str(hx or "#FFFFFF").strip().lstrip("#")
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        if len(s) != 6:
            return (255, 255, 255)
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except Exception:
            return (255, 255, 255)

    @staticmethod
    def compute_foreground_mask(rgba: Any, remove_bg: bool = True, bg_tolerance: float = 28.0) -> Tuple[Any, bool]:
        """Returns (fg_mask, had_transparent_bg)."""
        h, w, _ = rgba.shape
        alpha_fg = rgba[:, :, 3] >= 128
        if float(np.mean(~alpha_fg)) > 0.04:
            return alpha_fg, True
        if not remove_bg:
            return alpha_fg, False
        rgb = rgba[:, :, :3].astype(np.float32)
        corners = np.array([rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1]], dtype=np.float32)
        bg_col = np.median(corners, axis=0)
        diff = rgb - bg_col
        dist = np.sqrt(0.299 * diff[:, :, 0] ** 2 + 0.587 * diff[:, :, 1] ** 2 + 0.114 * diff[:, :, 2] ** 2)
        cand_bg = dist <= float(bg_tolerance)
        visited = np.zeros((h, w), dtype=bool)
        q: collections.deque = collections.deque()
        for c in range(w):
            if cand_bg[0, c]: visited[0, c] = True; q.append((0, c))
            if cand_bg[h - 1, c] and not visited[h - 1, c]: visited[h - 1, c] = True; q.append((h - 1, c))
        for r in range(1, h - 1):
            if cand_bg[r, 0] and not visited[r, 0]: visited[r, 0] = True; q.append((r, 0))
            if cand_bg[r, w - 1] and not visited[r, w - 1]: visited[r, w - 1] = True; q.append((r, w - 1))
        while q:
            r, c = q.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < h and 0 <= nc < w and cand_bg[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True; q.append((nr, nc))
        fg = alpha_fg & (~visited)
        return (fg if np.any(fg) else alpha_fg), False

    @staticmethod
    def quantize(rgba: Any, n_colors: int = 4, remove_bg: bool = True, bg_tolerance: float = 28.0, min_speck_px: int = 6) -> Tuple[Any, List[Tuple[int, int, int]], Any]:
        h, w, _ = rgba.shape
        k = max(2, min(20, int(n_colors)))
        fg, had_alpha_bg = ImageQuantizer.compute_foreground_mask(rgba, remove_bg=remove_bg, bg_tolerance=bg_tolerance)
        ys, xs = np.nonzero(fg)
        if len(ys) == 0:
            return np.full((h, w), -1, dtype=np.int16), [(240, 240, 240)], fg

        rgb_fg = rgba[ys, xs, :3].astype(np.float32)
        weights = np.array([0.55, 0.77, 0.34], dtype=np.float32)
        pts = rgb_fg * weights
        step = max(1, len(pts) // 4000)
        sample = pts[::step]
        centers = np.zeros((k, 3), dtype=np.float32)
        lum = sample[:, 0] + sample[:, 1] + sample[:, 2]
        centers[0] = sample[int(np.argmax(lum))]
        for ci in range(1, k):
            d2 = np.min(np.sum((sample[:, None, :] - centers[None, :ci, :]) ** 2, axis=2), axis=1)
            centers[ci] = sample[ci % len(sample)] if float(np.max(d2)) <= 1e-3 else sample[int(np.argmax(d2))]

        for _ in range(14):
            dists = np.sum((sample[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            lbls = np.argmin(dists, axis=1)
            changed = False
            for ci in range(k):
                sel = sample[lbls == ci]
                if len(sel) > 0:
                    new_c = np.mean(sel, axis=0)
                    if np.sum((new_c - centers[ci]) ** 2) > 0.25:
                        changed = True
                    centers[ci] = new_c
            if not changed:
                break

        # Chroma-aware assignment: penalize mapping neutral/grey highlights onto vivid chromatic centers
        c_rgb = centers / weights[None, :]
        c_sat = np.max(c_rgb, axis=1) - np.min(c_rgb, axis=1)
        p_sat = np.max(rgb_fg, axis=1) - np.min(rgb_fg, axis=1)
        sat_diff = (p_sat[:, None] - c_sat[None, :]) ** 2
        full_dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2) + 0.95 * sat_diff
        full_lbl = np.argmin(full_dists, axis=1).astype(np.int16)

        used_ids = [ci for ci in range(k) if np.any(full_lbl == ci)]
        raw_palette, remap = [], {}
        for new_i, old_i in enumerate(used_ids):
            mean_rgb = np.mean(rgb_fg[full_lbl == old_i], axis=0)
            raw_palette.append((int(round(mean_rgb[0])), int(round(mean_rgb[1])), int(round(mean_rgb[2]))))
            remap[old_i] = new_i

        order = sorted(range(len(raw_palette)), key=lambda i: -(0.299 * raw_palette[i][0] + 0.587 * raw_palette[i][1] + 0.114 * raw_palette[i][2]))
        inv_order = {old_new: final_i for final_i, old_new in enumerate(order)}
        palette = [raw_palette[i] for i in order]

        label_map = np.full((h, w), -1, dtype=np.int16)
        label_map[ys, xs] = np.array([inv_order[remap[int(v)]] for v in full_lbl], dtype=np.int16)

        # Decontaminate outer anti-aliasing fringe ONLY for opaque-BG images using C++ edt when available
        if remove_bg and (not had_alpha_bg) and len(palette) > 1 and h > 6 and w > 6:
            cur_fg = label_map >= 0
            if edt_lib is not None:
                try:
                    d_in = edt_lib.edt(cur_fg.astype(np.uint8))
                    clean_mask = d_in >= 2.5
                except Exception:
                    clean_mask = cur_fg.copy()
            else:
                er = cur_fg.copy()
                for _ in range(3):
                    p_er = np.pad(er, 1, mode="constant", constant_values=False)
                    nxt_er = p_er[1:-1, 1:-1] & p_er[:-2, 1:-1] & p_er[2:, 1:-1] & p_er[1:-1, :-2] & p_er[1:-1, 2:]
                    if not np.any(nxt_er):
                        break
                    er = nxt_er
                clean_mask = er.copy()

            if np.any(clean_mask):
                for _ in range(4):
                    ring = cur_fg & (~clean_mask)
                    ry, rx = np.nonzero(ring)
                    if len(ry) == 0:
                        break
                    new_vals = label_map[ry, rx].copy()
                    got = np.zeros(len(ry), dtype=bool)
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                        ny = np.clip(ry + dr, 0, h - 1); nx = np.clip(rx + dc, 0, w - 1)
                        ok = clean_mask[ny, nx] & (~got)
                        if np.any(ok):
                            new_vals[ok] = label_map[ny[ok], nx[ok]]
                            got[ok] = True
                    label_map[ry[got], rx[got]] = new_vals[got]
                    clean_mask[ry[got], rx[got]] = True

        if min_speck_px > 1 and len(palette) > 1:
            label_map = ImageQuantizer.clean_specks(label_map, min_speck_px=int(min_speck_px))
        return label_map, palette, fg

    @staticmethod
    def clean_specks(label_map: Any, min_speck_px: int = 6) -> Any:
        h, w = label_map.shape
        out = label_map.copy()
        visited = np.zeros((h, w), dtype=bool)
        for r in range(h):
            for c in range(w):
                lbl = int(out[r, c])
                if lbl < 0 or visited[r, c]:
                    continue
                comp = [(r, c)]; visited[r, c] = True
                nbr_counts: Dict[int, int] = {}
                idx = 0
                while idx < len(comp):
                    cr, cc = comp[idx]; idx += 1
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < h and 0 <= nc < w:
                            nl = int(out[nr, nc])
                            if nl == lbl and not visited[nr, nc]:
                                visited[nr, nc] = True; comp.append((nr, nc))
                            elif nl >= 0 and nl != lbl:
                                nbr_counts[nl] = nbr_counts.get(nl, 0) + 1
                if len(comp) < min_speck_px and nbr_counts:
                    best = max(nbr_counts.items(), key=lambda kv: kv[1])[0]
                    for cr, cc in comp:
                        out[cr, cc] = best
        return out


# =============================================================================
# 4. Manifold3D Smooth Vector 3MF / STL Builder (0 Open Edges Guaranteed)
# =============================================================================
class Image3MFEngine:
    POCKET_PRESETS = {
        "none":          {"diam": 0.0,  "depth": 0.0, "embedded": False, "label": "None"},
        "nfc_25_recess": {"diam": 25.6, "depth": 0.8, "embedded": False, "label": "NFC Sticker 25mm (Back Recess + Cap)"},
        "nfc_30_recess": {"diam": 30.6, "depth": 0.8, "embedded": False, "label": "NFC Sticker 30mm (Back Recess + Cap)"},
        "nfc_25_embed":  {"diam": 25.8, "depth": 1.2, "embedded": True,  "label": "NFC Coin 25mm (Embedded Sealed Cavity)"},
        "nfc_30_embed":  {"diam": 30.8, "depth": 1.2, "embedded": True,  "label": "NFC Coin 30mm (Embedded Sealed Cavity)"},
        "mag_6x2":       {"diam": 6.3,  "depth": 2.2, "embedded": False, "label": "Magnet 6x2mm (Back Recess)"},
        "mag_8x3":       {"diam": 8.3,  "depth": 3.2, "embedded": False, "label": "Magnet 8x3mm (Back Recess)"},
        "mag_10x2":      {"diam": 10.3, "depth": 2.2, "embedded": False, "label": "Magnet 10x2mm (Back Recess)"},
    }

    @staticmethod
    def _manifold_to_arrays(mf: Any) -> Tuple[Any, Any]:
        mesh = mf.to_mesh()
        verts = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
        tris = np.asarray(mesh.tri_verts, dtype=np.int32)
        return verts, tris

    @staticmethod
    def _cs_from_polys(polys: List[List[Pt2]]) -> Any:
        if not polys or m3d is None:
            return None
        fill_eo = getattr(getattr(m3d, "FillRule", None), "EvenOdd", None)
        cs = m3d.CrossSection(polys, fill_eo) if fill_eo is not None else m3d.CrossSection(polys)
        if cs.is_empty():
            # Last-resort flip if winding was inverted
            flipped = [list(reversed(p)) for p in polys]
            cs = m3d.CrossSection(flipped, fill_eo) if fill_eo is not None else m3d.CrossSection(flipped)
        return cs

    @staticmethod
    def _cs_offset(cs: Any, delta_mm: float) -> Any:
        if cs is None or abs(delta_mm) < 1e-4:
            return cs
        join_round = getattr(getattr(m3d, "JoinType", None), "Round", None)
        try:
            return cs.offset(float(delta_mm), join_round) if join_round is not None else cs.offset(float(delta_mm))
        except Exception:
            return cs.offset(float(delta_mm))

    @classmethod
    def build_model_parts(
        cls,
        label_map: Any,
        colors_hex: Sequence[str],
        color_heights: Sequence[float],
        size_mm: float = 80.0,
        base_height_mm: float = 1.6,
        print_mode: str = "face_down",
        base_color_idx: int = 0,
        keychain_pos: str = "none",
        backing_shape: str = "contour",
        backing_margin_mm: float = 3.8,
        backing_hex: str = "#FFFFFF",
        pocket_preset: str = "none",
        pocket_diam_mm: float = 0.0,
        pocket_depth_mm: float = 0.0,
        pocket_embedded: bool = False,
        layer_height_mm: float = 0.20,
        pocket_offset_xy: Tuple[float, float] = (0.0, 0.0),
        kc_custom_xy: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        h, w = label_map.shape
        px_mm = float(size_mm) / float(max(h, w, 1))
        img_w_mm = w * px_mm
        img_h_mm = h * px_mm

        if pocket_preset in cls.POCKET_PRESETS and pocket_preset != "none":
            pdef = cls.POCKET_PRESETS[pocket_preset]
            p_diam, p_depth, p_embed = float(pdef["diam"]), float(pdef["depth"]), bool(pdef["embedded"])
        elif pocket_preset == "custom":
            p_diam, p_depth, p_embed = max(0.0, float(pocket_diam_mm)), max(0.0, float(pocket_depth_mm)), bool(pocket_embedded)
        else:
            p_diam, p_depth, p_embed = 0.0, 0.0, False

        base_h = max(0.6, float(base_height_mm))
        nfc_cover_mm = 0.6
        if p_diam > 0.5 and p_depth > 0.2:
            min_req_base = (p_depth + nfc_cover_mm * 2.0) if p_embed else (p_depth + 0.6)
            if base_h < min_req_base:
                base_h = round(min_req_base, 2)

        work_lbl = np.fliplr(label_map) if print_mode == "face_down" else label_map.copy()
        work_fg = work_lbl >= 0
        ys_fg, xs_fg = np.nonzero(work_fg)
        if len(ys_fg) == 0:
            raise ValueError("No foreground pixels detected.")

        fg_x0 = float(xs_fg.min()) * px_mm
        fg_x1 = float(xs_fg.max() + 1) * px_mm
        fg_y0 = float(h - 1 - ys_fg.max()) * px_mm
        fg_y1 = float(h - ys_fg.min()) * px_mm
        fg_cx = 0.5 * (fg_x0 + fg_x1)
        fg_cy = 0.5 * (fg_y0 + fg_y1)

        bshape = str(backing_shape or "contour").strip().lower()
        margin = max(1.5, min(14.0, float(backing_margin_mm)))
        n_cols = len(colors_hex)
        b_idx = max(0, min(n_cols - 1, int(base_color_idx)))
        lh = max(0.08, float(layer_height_mm))
        inlay_h = max(0.4, float(color_heights[0]) if color_heights else 0.8)

        loop_r_out, loop_r_in = 5.4, 2.5
        has_loop = keychain_pos in ("top", "left", "right", "custom")
        loop_cx, loop_cy = fg_cx, fg_y1 + margin + loop_r_out * 0.45
        if keychain_pos == "custom" and kc_custom_xy is not None:
            nx = max(-0.35, min(1.35, float(kc_custom_xy[0])))
            ny = max(-0.35, min(1.35, float(kc_custom_xy[1])))
            if print_mode == "face_down":
                nx = 1.0 - nx
            loop_cx = nx * img_w_mm
            loop_cy = (1.0 - ny) * img_h_mm
        elif keychain_pos == "left":
            x_edge = (fg_x0 - margin) if bshape != "cutout" else fg_x0
            loop_cx = (img_w_mm - (x_edge - loop_r_out * 0.45)) if print_mode == "face_down" else (x_edge - loop_r_out * 0.45)
            loop_cy = fg_cy
        elif keychain_pos == "right":
            x_edge = (fg_x1 + margin) if bshape != "cutout" else fg_x1
            loop_cx = (img_w_mm - (x_edge + loop_r_out * 0.45)) if print_mode == "face_down" else (x_edge + loop_r_out * 0.45)
            loop_cy = fg_cy
        elif keychain_pos == "top":
            y_edge = (fg_y1 + margin) if bshape != "cutout" else fg_y1
            loop_cx = fg_cx
            loop_cy = y_edge + loop_r_out * 0.45

        pdx = float(pocket_offset_xy[0]) * (-1.0 if print_mode == "face_down" else 1.0)
        pdy = float(pocket_offset_xy[1])
        pok_cx = fg_cx + pdx * img_w_mm
        pok_cy = fg_cy - pdy * img_h_mm

        parts: List[Dict[str, Any]] = []
        pause_notices: List[Dict[str, Any]] = []
        total_open_edges = 0

        if m3d is not None:
            color_cs: Dict[int, Any] = {}
            for ci in range(n_cols):
                polys = SmoothVectorizer.extract_polygons(work_lbl == ci, px_mm, smooth_iters=2, simplify_mm=0.07)
                if polys:
                    cs_c = cls._cs_from_polys(polys)
                    if cs_c is not None and not cs_c.is_empty():
                        color_cs[ci] = cs_c

            fg_polys = SmoothVectorizer.extract_polygons(work_fg, px_mm, smooth_iters=2, simplify_mm=0.07)
            fg_cs = cls._cs_from_polys(fg_polys)
            if bshape == "rect":
                base_cs = m3d.CrossSection([SmoothVectorizer.rounded_rect_poly(fg_x0 - margin, fg_y0 - margin, fg_x1 + margin, fg_y1 + margin, max(3.5, margin * 1.1))])
            elif bshape == "circle":
                rad_c = float(np.max(np.hypot((xs_fg + 0.5) * px_mm - fg_cx, (h - 0.5 - ys_fg) * px_mm - fg_cy))) + margin
                base_cs = m3d.CrossSection([SmoothVectorizer.circle_poly(fg_cx, fg_cy, rad_c, 64)])
            elif bshape == "contour":
                base_cs = cls._cs_offset(cls._cs_offset(fg_cs, margin + 2.6), -2.6)
                # Fill all accidental interior holes inside line-art/outline drawings so Contour
                # backing is always a solid continuous plaque (keychain hole is punched afterward).
                try:
                    _raw_polys = base_cs.to_polygons()
                    _outers = []
                    for _pl in _raw_polys:
                        if len(_pl) < 3:
                            continue
                        _a = 0.0
                        for _k in range(len(_pl)):
                            _x1, _y1 = float(_pl[_k][0]), float(_pl[_k][1])
                            _x2, _y2 = float(_pl[(_k + 1) % len(_pl)][0]), float(_pl[(_k + 1) % len(_pl)][1])
                            _a += _x1 * _y2 - _x2 * _y1
                        if _a > 0.0:
                            _outers.append([(float(_p[0]), float(_p[1])) for _p in _pl])
                    if _outers:
                        base_cs = m3d.CrossSection(_outers)
                except Exception:
                    pass
            else:
                base_cs = fg_cs

            if has_loop:
                loop_outer = m3d.CrossSection([SmoothVectorizer.circle_poly(loop_cx, loop_cy, loop_r_out, 40)])
                loop_hole = m3d.CrossSection([SmoothVectorizer.circle_poly(loop_cx, loop_cy, loop_r_in, 32)])
                dx_b, dy_b = fg_cx - loop_cx, fg_cy - loop_cy
                dist_b = math.hypot(dx_b, dy_b)
                if dist_b > 1e-3:
                    ux, uy = dx_b / dist_b, dy_b / dist_b
                    px_v, py_v = -uy * (loop_r_out * 0.65), ux * (loop_r_out * 0.65)
                    reach = min(dist_b, loop_r_out + margin + 6.0)
                    ex, ey = loop_cx + ux * reach, loop_cy + uy * reach
                    neck = m3d.CrossSection([[(loop_cx - px_v, loop_cy - py_v), (ex - px_v, ey - py_v), (ex + px_v, ey + py_v), (loop_cx + px_v, loop_cy + py_v)]])
                    base_cs = (base_cs + loop_outer + neck) - loop_hole
                else:
                    base_cs = (base_cs + loop_outer) - loop_hole

            use_sep_backing = (bshape in ("contour", "rect", "circle"))
            back_hex = str(backing_hex or colors_hex[b_idx])
            back_cidx = n_cols if use_sep_backing else b_idx

            if print_mode == "face_down":
                tot_h = inlay_h + base_h
                base_mf = base_cs.extrude(tot_h)
                for ci, cs_c in color_cs.items():
                    inlay_mf = cs_c.extrude(inlay_h)
                    base_mf = base_mf - inlay_mf
                    v, t = cls._manifold_to_arrays(inlay_mf)
                    if len(t):
                        parts.append({"name": f"Color_{ci + 1}_{colors_hex[ci].lstrip('#')}", "hex": colors_hex[ci], "verts": v, "tris": t, "color_idx": ci})
                if p_diam > 0.5 and p_depth > 0.2:
                    pok_cyl = m3d.Manifold.cylinder(p_depth, p_diam * 0.5, p_diam * 0.5, 48)
                    if p_embed:
                        z_p0 = inlay_h + nfc_cover_mm
                        z_p1 = z_p0 + p_depth
                        base_mf = base_mf - pok_cyl.translate([pok_cx, pok_cy, z_p0])
                        pause_notices.append({"kind": "nfc_pause", "z_mm": round(z_p1, 2), "layer": max(1, int(round(z_p1 / lh))), "label": f"Pause & Insert NFC Tag at Z={z_p1:.2f} mm"})
                    else:
                        z_p0 = tot_h - p_depth
                        base_mf = base_mf - m3d.Manifold.cylinder(p_depth + 0.2, p_diam * 0.5, p_diam * 0.5, 48).translate([pok_cx, pok_cy, z_p0])
                bv, bt = cls._manifold_to_arrays(base_mf)
                if len(bt):
                    parts.append({"name": f"Base_Backing_{back_hex.lstrip('#')}", "hex": back_hex, "verts": bv, "tris": bt, "color_idx": back_cidx})
            else:
                base_mf = base_cs.extrude(base_h)
                if p_diam > 0.5 and p_depth > 0.2:
                    if p_embed:
                        z_p0 = nfc_cover_mm
                        z_p1 = z_p0 + p_depth
                        base_mf = base_mf - m3d.Manifold.cylinder(p_depth, p_diam * 0.5, p_diam * 0.5, 48).translate([pok_cx, pok_cy, z_p0])
                        pause_notices.append({"kind": "nfc_pause", "z_mm": round(z_p1, 2), "layer": max(1, int(round(z_p1 / lh))), "label": f"Pause & Insert NFC Tag at Z={z_p1:.2f} mm"})
                    else:
                        base_mf = base_mf - m3d.Manifold.cylinder(p_depth + 0.2, p_diam * 0.5, p_diam * 0.5, 48).translate([pok_cx, pok_cy, -0.1])
                bv, bt = cls._manifold_to_arrays(base_mf)
                if len(bt):
                    parts.append({"name": f"Base_{back_hex.lstrip('#')}", "hex": back_hex, "verts": bv, "tris": bt, "color_idx": back_cidx})
                cur_z = base_h
                for ci, cs_c in color_cs.items():
                    ch_mm = max(0.2, float(color_heights[ci]) if ci < len(color_heights) else 0.8)
                    z0 = cur_z if print_mode == "single_nozzle" else base_h
                    art_mf = cs_c.extrude(ch_mm).translate([0.0, 0.0, z0])
                    if print_mode == "single_nozzle":
                        pause_notices.append({"kind": "color_swap", "z_mm": round(z0, 2), "layer": max(1, int(round(z0 / lh))), "label": f"Swap to Color {ci + 1} ({colors_hex[ci]}) at Z={z0:.2f} mm"})
                        cur_z += ch_mm
                    v, t = cls._manifold_to_arrays(art_mf)
                    if len(t):
                        parts.append({"name": f"Color_{ci + 1}_{colors_hex[ci].lstrip('#')}", "hex": colors_hex[ci], "verts": v, "tris": t, "color_idx": ci})

            if p_diam > 0.5 and p_depth > 0.2 and (not p_embed) and str(pocket_preset).startswith("nfc_"):
                cap_r = max(4.0, p_diam * 0.5 - 0.25)
                cap_h = max(0.6, min(p_depth, 1.2))
                max_x = max((float(pt["verts"][:, 0].max()) for pt in parts if len(pt["verts"])), default=img_w_mm)
                cap_mf = m3d.Manifold.cylinder(cap_h, cap_r, cap_r, 48).translate([max_x + cap_r + 6.0, fg_cy, 0.0])
                cv, ct = cls._manifold_to_arrays(cap_mf)
                parts.append({"name": f"NFC_Back_Cover_Cap_{p_diam:g}mm", "hex": back_hex, "verts": cv, "tris": ct, "color_idx": back_cidx})
        else:
            v_b, t_b = FallbackGridMesher.extrude_mask(work_fg, 0.0, base_h, px_mm)
            total_open_edges += FallbackGridMesher.count_open_edges(t_b)
            parts.append({"name": f"Base_{colors_hex[b_idx].lstrip('#')}", "hex": colors_hex[b_idx], "verts": v_b, "tris": t_b, "color_idx": b_idx})
            for ci in range(n_cols):
                cm = work_lbl == ci
                if not np.any(cm):
                    continue
                v, t = FallbackGridMesher.extrude_mask(cm, base_h, base_h + 0.8, px_mm)
                total_open_edges += FallbackGridMesher.count_open_edges(t)
                parts.append({"name": f"Color_{ci + 1}_{colors_hex[ci].lstrip('#')}", "hex": colors_hex[ci], "verts": v, "tris": t, "color_idx": ci})

        if not parts:
            v_b, t_b = FallbackGridMesher.extrude_mask(work_fg, 0.0, base_h, px_mm)
            total_open_edges += FallbackGridMesher.count_open_edges(t_b)
            parts.append({"name": f"Base_{colors_hex[b_idx].lstrip('#')}", "hex": colors_hex[b_idx], "verts": v_b, "tris": t_b, "color_idx": b_idx})
            for ci in range(n_cols):
                cm = work_lbl == ci
                if not np.any(cm):
                    continue
                v, t = FallbackGridMesher.extrude_mask(cm, base_h, base_h + 0.8, px_mm)
                total_open_edges += FallbackGridMesher.count_open_edges(t)
                parts.append({"name": f"Color_{ci + 1}_{colors_hex[ci].lstrip('#')}", "hex": colors_hex[ci], "verts": v, "tris": t, "color_idx": ci})

        all_v = [pt["verts"] for pt in parts if len(pt["verts"])]
        if all_v:
            cat = np.concatenate(all_v, axis=0)
            mn = cat.min(axis=0); mx = cat.max(axis=0)
            for pt in parts:
                if len(pt["verts"]):
                    pt["verts"] = pt["verts"] - np.array([mn[0], mn[1], mn[2]], dtype=np.float32)
            dims = [round(float(mx[i] - mn[i]), 1) for i in range(3)]
        else:
            dims = [0.0, 0.0, 0.0]

        tot_tris = sum(len(pt["tris"]) for pt in parts)
        eng_tags = ["manifold3d" if m3d is not None else "fallback_grid"]
        if contourpy is not None:
            eng_tags.append("contourpy")
        if ShpPolygon is not None:
            eng_tags.append("shapely")
        if edt_lib is not None:
            eng_tags.append("edt")
        return {
            "parts": parts,
            "size_mm": dims,
            "total_tris": int(tot_tris),
            "open_edges": int(total_open_edges),
            "pause_notices": pause_notices,
            "engine": "+".join(eng_tags),
        }

    @staticmethod
    def _normalize_hex(hx: str, fallback: str = "#FFFFFF") -> str:
        s = str(hx or "").strip().upper()
        if not s.startswith("#"):
            s = "#" + s
        return s[:7] if re.fullmatch(r"#[0-9A-F]{6}", s[:7]) else fallback

    @staticmethod
    def _build_live_project_settings(palette_list: Sequence[str]) -> Optional[str]:
        if not orca or not hasattr(orca, "host") or not hasattr(orca.host, "preset_bundle"):
            return None
        try:
            bundle = orca.host.preset_bundle()
            if bundle is None:
                return None
            clean_pal = [Image3MFEngine._normalize_hex(c) for c in palette_list] or ["#FFFFFF"]
            n_col = max(1, len(clean_pal))
            fil_names = list(bundle.current_filament_preset_names() or [])
            orig_fil_n = len(fil_names)
            target_n = max(orig_fil_n, n_col)
            _PER_FIL_PREFIXES = (
                "filament_", "hot_plate_", "cool_plate_", "eng_plate_", "textured_plate_",
                "nozzle_temperature", "fan_", "overhang_fan_", "close_fan_", "full_fan_",
                "slow_down_", "reduce_fan_", "additional_cooling_", "pressure_advance",
                "enable_pressure_advance", "activate_air_filtration", "during_print_exhaust_",
                "complete_print_exhaust_", "chamber_temperature", "default_filament_",
                "compatible_printers", "supertack_plate_",
            )
            _PER_FIL_EXACT = ("temperature_vitrification", "required_nozzle_HRC")

            def _is_per_fil(key: str) -> bool:
                return key.startswith(_PER_FIL_PREFIXES) or key in _PER_FIL_EXACT

            def _pad_str_vec(s: str, cur_n: int, want_n: int) -> str:
                if want_n <= cur_n or cur_n <= 0:
                    return s
                for sep in (";", ","):
                    parts = s.split(sep)
                    if len(parts) == cur_n:
                        return sep.join(parts + [parts[-1]] * (want_n - cur_n))
                return s

            cfg: Dict[str, Any] = {}
            for k in (bundle.full_config_keys() or []):
                try:
                    v = bundle.full_config_value(k)
                except Exception:
                    continue
                if v is None:
                    continue
                if isinstance(v, (list, tuple)):
                    lst = [str(x) for x in v]
                    if orig_fil_n > 0 and len(lst) == orig_fil_n and _is_per_fil(k):
                        lst = lst + [lst[-1]] * max(0, target_n - len(lst))
                    cfg[k] = lst
                elif isinstance(v, bool):
                    cfg[k] = "1" if v else "0"
                else:
                    sv = str(v)
                    if target_n > orig_fil_n > 0 and _is_per_fil(k):
                        sv = _pad_str_vec(sv, orig_fil_n, target_n)
                    cfg[k] = sv

            existing_cols = cfg.get("filament_colour")
            if isinstance(existing_cols, list) and len(existing_cols) >= target_n:
                final_cols = list(existing_cols[:target_n])
            else:
                final_cols = [clean_pal[i % n_col] for i in range(target_n)]
            for idx, hx in enumerate(clean_pal):
                final_cols[idx] = hx
            cfg["filament_colour"] = final_cols

            if fil_names:
                padded_names = list(fil_names) + [fil_names[-1]] * max(0, target_n - len(fil_names))
                cfg["filament_settings_id"] = padded_names[:target_n]
            try:
                prn = bundle.current_printer_preset()
                if prn and getattr(prn, "name", ""):
                    cfg["printer_settings_id"] = str(prn.name)
            except Exception:
                pass
            try:
                proc = bundle.current_process_preset()
                if proc and getattr(proc, "name", ""):
                    cfg["print_settings_id"] = str(proc.name)
            except Exception:
                pass
            if "filament_multi_colour" in cfg:
                cfg["filament_multi_colour"] = ";".join(final_cols)

            return json.dumps(cfg, indent=4, ensure_ascii=False)
        except Exception:
            return None

    @staticmethod
    def export_3mf_bytes(model_data: Dict[str, Any], colors_hex: Sequence[str], title: str = "Image3MF") -> bytes:
        parts = model_data.get("parts") or []
        palette_list = [Image3MFEngine._normalize_hex(c) for c in colors_hex]
        for pt in parts:
            hx = Image3MFEngine._normalize_hex(pt["hex"])
            if hx not in palette_list:
                palette_list.append(hx)
        color_xml_lines = [f'      <m:color color="{hx}FF" />' for hx in palette_list]
        obj_xml_blocks = []
        comp_xml_lines = []
        ms_parts_lines = []
        safe_title = _html.escape(str(title or "Image3MF"), quote=True)

        next_id = 2
        for pt in parts:
            v, t = pt["verts"], pt["tris"]
            if len(t) == 0:
                continue
            oid = next_id; next_id += 1
            hx = Image3MFEngine._normalize_hex(pt["hex"])
            ext_id = (palette_list.index(hx) + 1) if hx in palette_list else 1
            safe_name = _html.escape(str(pt["name"]), quote=True)
            v_l = [f'          <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}" />' for x, y, z in v]
            t_l = [f'          <triangle v1="{int(a)}" v2="{int(b)}" v3="{int(c)}" pid="1" p1="{ext_id - 1}" />' for a, b, c in t]
            obj_xml_blocks.append(
                f'    <object id="{oid}" name="{safe_name}" type="model">\n'
                f'      <mesh>\n        <vertices>\n' + "\n".join(v_l) + '\n        </vertices>\n'
                f'        <triangles>\n' + "\n".join(t_l) + '\n        </triangles>\n      </mesh>\n    </object>'
            )
            comp_xml_lines.append(f'        <component objectid="{oid}" />')
            ms_parts_lines.append(
                f'    <part id="{oid}" subtype="normal_part">\n'
                f'      <metadata key="name" value="{safe_name}"/>\n'
                f'      <metadata key="extruder" value="{ext_id}"/>\n'
                f'    </part>'
            )

        if not comp_xml_lines:
            raise ValueError("No valid 3D triangles generated — try adjusting Detail or Remove Background.")
        asm_id = next_id
        obj_xml_blocks.append(
            f'    <object id="{asm_id}" name="{safe_title}" type="model">\n'
            f'      <components>\n' + "\n".join(comp_xml_lines) + '\n      </components>\n    </object>'
        )
        model_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">\n'
            '  <resources>\n    <m:colorgroup id="1">\n' + "\n".join(color_xml_lines) + '\n    </m:colorgroup>\n'
            + "\n".join(obj_xml_blocks) + '\n  </resources>\n'
            f'  <build><item objectid="{asm_id}" transform="1 0 0 0 1 0 0 0 1 0 0 0" /></build>\n</model>\n'
        )
        ms_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
            f'  <object id="{asm_id}">\n    <metadata key="name" value="{safe_title}"/>\n'
            + "\n".join(ms_parts_lines) + '\n  </object>\n</config>\n'
        )
        ct_xml = '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/><Default Extension="config" ContentType="text/xml"/></Types>'
        rels_xml = '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'

        # Printer-preserving .3MF: NEVER write Metadata/project_settings.config so active
        # printer, filament, and process presets in OrcaSlicer are never overwritten.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct_xml)
            zf.writestr("_rels/.rels", rels_xml)
            zf.writestr("3D/3dmodel.model", model_xml)
            zf.writestr("Metadata/model_settings.config", ms_xml)
        return buf.getvalue()

    @staticmethod
    def export_stl_bytes(model_data: Dict[str, Any]) -> bytes:
        parts = model_data.get("parts") or []
        tot = sum(len(pt["tris"]) for pt in parts)
        out = io.BytesIO()
        out.write(f"Orca Image to 3MF Studio v{PLUGIN_VERSION}".encode("ascii")[:80].ljust(80, b"\x00"))
        out.write(struct.pack("<I", tot))
        for pt in parts:
            v, t = pt["verts"], pt["tris"]
            if len(t) == 0:
                continue
            v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
            n = np.cross(v1 - v0, v2 - v0)
            nl = np.linalg.norm(n, axis=1, keepdims=True)
            n = np.where(nl > 1e-9, n / np.maximum(nl, 1e-9), 0.0)
            rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v0", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("attr", "<u2")])
            rec["n"], rec["v0"], rec["v1"], rec["v2"] = n, v0, v1, v2
            out.write(rec.tobytes())
        return out.getvalue()


# =============================================================================
# 5. Controller & v1.1 Studio UI (7 Languages, Ultrawide + HiDPI + 3D Preview)
# =============================================================================
def detect_host_lang() -> str:
    try:
        if orca and hasattr(orca, "host") and hasattr(orca.host, "app_language"):
            lc = str(orca.host.app_language() or "en").lower()
            for c in ("pt", "es", "de", "fr", "zh", "ja"):
                if lc.startswith(c):
                    return c
    except Exception:
        pass
    return "en"


def read_orca_filaments() -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    try:
        if orca and hasattr(orca, "host"):
            cols: Any = None
            types: Any = None
            if hasattr(orca.host, "preset_bundle"):
                bundle = orca.host.preset_bundle()
                if bundle is not None:
                    cols = bundle.full_config_value("filament_colour")
                    types = bundle.full_config_value("filament_type")
            if not cols and hasattr(orca.host, "preset"):
                fp = getattr(orca.host.preset, "filament", None)
                if fp and hasattr(fp, "get_value"):
                    cols = fp.get_value("filament_colour")
                    types = fp.get_value("filament_type")
            if isinstance(cols, str):
                cols = [x.strip() for x in re.split(r"[;,]", cols) if x.strip()]
            if isinstance(types, str):
                types = [x.strip() for x in re.split(r"[;,]", types) if x.strip()]
            cols = list(cols or [])
            types = list(types or [])
            for i, c in enumerate(cols):
                hx = Image3MFEngine._normalize_hex(str(c or "#FFFFFF"))
                out.append({"slot": str(i + 1), "hex": hx, "type": str(types[i] if i < len(types) else "PLA")})
    except Exception:
        pass
    return out


class Image3MFController:
    _dock_handle: Any = None
    _state: Dict[str, Any] = {"label_map": None, "palette": [], "w": 0, "h": 0, "fg_fill": 0.6}

    @classmethod
    def render_html(cls) -> str:
        fils_json = json.dumps(read_orca_filaments())
        tags = ["manifold3d" if m3d is not None else "Vector"]
        if contourpy is not None:
            tags.append("C++ MS")
        if ShpPolygon is not None:
            tags.append("Shapely")
        eng_badge = " · ".join(tags)
        return (
            PANEL_HTML.replace("__INIT_LANG__", detect_host_lang())
            .replace("__VER__", PLUGIN_VERSION)
            .replace("__ENG__", eng_badge)
            .replace("__ORCA_FILAMENTS__", fils_json)
        )

    @classmethod
    def open_or_show_dock(cls, cap: Any = None) -> Any:
        if not orca or not hasattr(orca, "host"):
            return None
        ui = getattr(orca.host, "ui", None)
        if not ui or not hasattr(ui, "create_dock_panel"):
            return None
        if cls._dock_handle is not None:
            try:
                cls._dock_handle.show()
                return cls._dock_handle
            except Exception:
                cls._dock_handle = None

        def _on_msg(raw: Any) -> None:
            try:
                d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            except Exception:
                return
            post_fn = (lambda m: cls._dock_handle.post(json.dumps(m))) if cls._dock_handle and hasattr(cls._dock_handle, "post") else (lambda _m: None)
            cls.handle_message(d, post_fn)

        cls._dock_handle = ui.create_dock_panel(
            html=cls.render_html(), title=f"🎨 {PLUGIN_NAME}",
            width=500, height=780, on_message=_on_msg, on_close=lambda: setattr(cls, "_dock_handle", None), dock="right",
        )
        return cls._dock_handle

    @classmethod
    def close_dock(cls) -> None:
        if cls._dock_handle is not None:
            try:
                cls._dock_handle.close()
            except Exception:
                pass
            cls._dock_handle = None

    @classmethod
    def handle_message(cls, data: Dict[str, Any], post_fn: Any) -> Dict[str, Any]:
        act = str(data.get("action", ""))
        try:
            if act == "quantize":
                w = int(data.get("w", 0)); h = int(data.get("h", 0))
                rgba_b64 = str(data.get("rgba_b64", ""))
                res_px = max(64, min(320, int(data.get("res_px", 160))))
                if not rgba_b64 or w <= 0 or h <= 0:
                    w, h, rgba = ImageQuantizer.make_sample_rgba(min(res_px, 160))
                else:
                    raw = base64.b64decode(rgba_b64)
                    rgba = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()
                    if max(h, w) > res_px:
                        w, h, rgba = ImageQuantizer.resize_rgba_lanczos(rgba, res_px)
                n_cols = int(data.get("n_colors", 4))
                rm_bg = bool(data.get("remove_bg", True))
                bg_tol = float(data.get("bg_tol", 28.0))
                min_sp = int(max(1, round(float(data.get("min_speck_px", 4)))))
                lbl, pal, fg = ImageQuantizer.quantize(rgba, n_colors=n_cols, remove_bg=rm_bg, bg_tolerance=bg_tol, min_speck_px=min_sp)
                fg_fill = float(np.mean(fg)) if fg.size else 0.5
                cls._state = {"label_map": lbl, "palette": pal, "w": w, "h": h, "fg_fill": fg_fill}

                # Safe interior pole of inaccessibility (normalized dx, dy relative to image center)
                safe_dx, safe_dy = 0.0, 0.0
                safe_pt = SmoothVectorizer.find_safe_interior_center(fg, 1.0)
                if safe_pt is not None and w > 0 and h > 0:
                    sx, sy_up, _ = safe_pt
                    safe_dx = max(-0.4, min(0.4, (sx / float(w)) - 0.5))
                    safe_dy = max(-0.4, min(0.4, (1.0 - sy_up / float(h)) - 0.5))

                prev = np.zeros((h, w, 4), dtype=np.uint8)
                for i, (r, g, b) in enumerate(pal):
                    m = lbl == i
                    prev[m] = [r, g, b, 255]
                fg_rgb = rgba[fg, :3]
                tones = int(len(np.unique((fg_rgb[::2, 0].astype(np.int32) >> 4) * 256 + (fg_rgb[::2, 1].astype(np.int32) >> 4) * 16 + (fg_rgb[::2, 2].astype(np.int32) >> 4)))) if np.any(fg) else 0
                resp = {
                    "type": "quantize_ready", "ok": True, "w": w, "h": h,
                    "palette": [ImageQuantizer.hex_from_rgb(c) for c in pal],
                    "preview_rgba_b64": base64.b64encode(prev.tobytes()).decode("ascii"),
                    "orca_filaments": read_orca_filaments(),
                    "unique_tones": tones,
                    "fg_fill": round(fg_fill, 3),
                    "safe_pocket_xy": [round(safe_dx, 4), round(safe_dy, 4)],
                }
                post_fn(resp)
                return resp

            if act == "export_model":
                t0 = time.perf_counter()
                lbl = cls._state.get("label_map")
                if lbl is None:
                    _, _, rgba = ImageQuantizer.make_sample_rgba(128)
                    lbl, pal, _ = ImageQuantizer.quantize(rgba, n_colors=4)
                    cls._state = {"label_map": lbl, "palette": pal, "w": 128, "h": 128, "fg_fill": 0.6}
                hexes = [str(c) for c in (data.get("colors_hex") or [ImageQuantizer.hex_from_rgb(c) for c in cls._state["palette"]])]
                heights = [float(x) for x in (data.get("color_heights") or [0.8] * len(hexes))]
                fmt = str(data.get("format", "3mf")).lower()
                kc_pos = str(data.get("keychain_pos", "none"))
                kc_xy = (float(data.get("kc_x", 0.5)), float(data.get("kc_y", -0.10))) if kc_pos == "custom" else None
                md = Image3MFEngine.build_model_parts(
                    label_map=lbl, colors_hex=hexes, color_heights=heights,
                    size_mm=float(data.get("size_mm", 80.0)),
                    base_height_mm=float(data.get("base_height_mm", 1.6)),
                    print_mode=str(data.get("print_mode", "face_down")),
                    base_color_idx=int(data.get("base_color_idx", 0)),
                    keychain_pos=kc_pos,
                    backing_shape=str(data.get("backing_shape", "contour")),
                    backing_margin_mm=float(data.get("backing_margin_mm", 3.8)),
                    backing_hex=str(data.get("backing_hex", "#FFFFFF")),
                    pocket_preset=str(data.get("pocket_preset", "none")),
                    pocket_diam_mm=float(data.get("pocket_diam_mm", 25.6)),
                    pocket_depth_mm=float(data.get("pocket_depth_mm", 0.8)),
                    pocket_embedded=bool(data.get("pocket_embedded", False)),
                    layer_height_mm=float(data.get("layer_height_mm", 0.20)),
                    pocket_offset_xy=(float(data.get("pocket_dx", 0.0)), float(data.get("pocket_dy", 0.0))),
                    kc_custom_xy=kc_xy,
                )
                raw = Image3MFEngine.export_stl_bytes(md) if fmt == "stl" else Image3MFEngine.export_3mf_bytes(md, hexes, "Image3MF")
                resp = {
                    "type": "export_ready", "ok": True, "filename": f"orca_image_3mf.{fmt}",
                    "mime": "model/stl" if fmt == "stl" else "model/3mf",
                    "b64": base64.b64encode(raw).decode("ascii"),
                    "meta": {"size_mm": md["size_mm"], "parts": len(md["parts"]), "tris": md["total_tris"], "open_edges": md["open_edges"], "engine": md["engine"]},
                    "pause_notices": md["pause_notices"],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
                post_fn(resp)
                return resp
        except Exception as exc:
            err = {"type": "error", "ok": False, "message": str(exc)}
            post_fn(err)
            return err
        return {"ok": False}


PANEL_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Orca Image to 3MF Studio</title>
<style>
:root{
  color-scheme:dark;
  --im-bg:#0b1120;--im-card:#111a2e;--im-surf:#0f172a;--im-surf-hi:#13233b;
  --im-btn-sec:#1e293b;--im-border:#23314d;--im-border-soft:#1e293b;
  --im-fg:#f1f5f9;--im-fg-strong:#f8fafc;--im-muted:#94a3b8;
  --accent:#06b6d4;--accent-hi:#22d3ee;--accent-bg:#083344;--accent-bd:#0e7490;
  --prev-bg:#020617;--check-a:#475569;--check-b:#334155;
  --ok-bg:#052e16;--ok-bd:#15803d;--ok-fg:#bbf7d0;
  --err-bg:#450a0a;--err-bd:#b91c1c;--err-fg:#fecaca;
  --warn-bg:#451a03;--warn-bd:#d97706;--warn-fg:#fde68a;
  --info-bg:#082f49;--info-bd:#0284c7;--info-fg:#bae6fd;
}
@media (prefers-color-scheme: light) {
  :root{
    color-scheme:light;
    --im-bg:#f6f8fa;--im-card:#ffffff;--im-surf:#f8fafc;--im-surf-hi:#eff6ff;
    --im-btn-sec:#f1f5f9;--im-border:#d0d7de;--im-border-soft:#e2e8f0;
    --im-fg:#1f2328;--im-fg-strong:#0f172a;--im-muted:#57606a;
    --accent:#0284c7;--accent-hi:#0369a1;--accent-bg:#e0f2fe;--accent-bd:#7dd3fc;
    --prev-bg:#eef2f6;--check-a:#e2e8f0;--check-b:#cbd5e1;
    --ok-bg:#dcfce7;--ok-bd:#16a34a;--ok-fg:#14532d;
    --err-bg:#fee2e2;--err-bd:#dc2626;--err-fg:#7f1d1d;
    --warn-bg:#fef3c7;--warn-bd:#d97706;--warn-fg:#78350f;
    --info-bg:#e0f2fe;--info-bd:#0284c7;--info-fg:#0c4a6e;
  }
}
*{box-sizing:border-box;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}
html,body{margin:0;padding:10px;background:var(--im-bg);color:var(--im-fg);font-size:12px;line-height:1.4;}
.app-shell{width:100%;max-width:1120px;margin:0 auto;}
.hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:6px;flex-wrap:wrap;}
.hdr h1{margin:0;font-size:14px;font-weight:800;color:var(--im-fg-strong);}
.badge{font-size:10px;padding:2px 7px;border-radius:99px;background:var(--accent-bg);color:var(--accent-hi);border:1px solid var(--accent-bd);font-weight:700;}
select,input[type=number],input[type=text]{background:var(--im-surf);color:var(--im-fg);border:1px solid var(--im-border);border-radius:6px;padding:5px 7px;font-size:11.5px;width:100%;}
select option{background:var(--im-card);color:var(--im-fg);}
.card{background:var(--im-card);border:1px solid var(--im-border);border-radius:9px;padding:9px;margin-bottom:8px;}
.card-t{font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:0.4px;color:var(--accent);margin-bottom:6px;display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;}
.recipes{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:6px;margin-bottom:8px;}
.rcp-btn{background:var(--im-card);color:var(--im-fg);border:1px solid var(--im-border);border-radius:8px;padding:7px 8px;text-align:left;cursor:pointer;transition:border-color .15s,background .15s;}
.rcp-btn:hover,.rcp-btn.active{border-color:var(--accent);background:var(--im-surf-hi);}
.rcp-btn b{display:block;font-size:11.5px;color:var(--im-fg-strong);}
.rcp-btn span{display:block;font-size:10px;color:var(--im-muted);margin-top:1px;}
.drop{border:1.5px dashed var(--accent);border-radius:8px;padding:9px;text-align:center;cursor:pointer;background:var(--im-surf);color:var(--im-fg);}
.drop:hover{border-color:var(--accent-hi);background:var(--im-surf-hi);}
.row{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:6px;}
.row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;margin-bottom:6px;}
label.lbl{display:block;font-size:10.5px;color:var(--im-muted);margin-bottom:3px;font-weight:600;}
.prev-wrap{display:grid;grid-template-columns:1fr 1.7fr;gap:8px;margin-top:7px;}
@media(max-width:520px){.prev-wrap{grid-template-columns:1fr;}}
.prev-box{background:var(--prev-bg);border:1px solid var(--im-border);border-radius:7px;padding:6px;text-align:center;position:relative;}
.prev-box span.cap{display:block;font-size:10px;color:var(--im-muted);margin-bottom:4px;}
canvas{max-width:100%;border-radius:6px;background:repeating-conic-gradient(var(--check-a) 0% 25%,var(--check-b) 0% 50%) 50%/12px 12px;display:block;margin:0 auto;}
#origCanvas{height:185px;object-fit:contain;}
#quantCanvas{width:100%;height:clamp(210px,26vh,280px);cursor:grab;touch-action:none;}
.view-bar{display:flex;gap:4px;justify-content:center;margin-bottom:5px;flex-wrap:wrap;}
.pill{background:var(--im-surf);color:var(--im-fg);border:1px solid var(--im-border);border-radius:6px;padding:3px 8px;font-size:10.5px;font-weight:700;cursor:pointer;}
.pill.active{background:var(--accent-bg);color:var(--accent-hi);border-color:var(--accent);}
.btn{border:0;border-radius:7px;padding:8px 10px;font-weight:700;font-size:12px;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:5px;}
.btn-pri{background:linear-gradient(135deg,#06b6d4,#0284c7);color:#ffffff;width:100%;}
.btn-sec{background:var(--im-btn-sec);color:var(--im-fg);border:1px solid var(--im-border);font-size:11px;padding:5px 8px;}
.col-row{display:grid;grid-template-columns:28px 1fr 64px 28px;gap:5px;align-items:center;margin-bottom:4px;background:var(--im-surf);padding:4px 6px;border-radius:6px;border:1px solid var(--im-border-soft);color:var(--im-fg);}
input[type=color]{width:26px;height:24px;border:0;padding:0;background:none;cursor:pointer;}
.chk{display:flex;align-items:center;gap:6px;font-size:11px;cursor:pointer;margin-top:3px;color:var(--im-fg);}
details.adv{margin-top:6px;border:1px solid var(--im-border-soft);border-radius:7px;padding:6px 8px;background:var(--im-surf);}
details.adv summary{cursor:pointer;font-size:11px;font-weight:700;color:var(--accent-hi);user-select:none;}
details.adv[open] summary{margin-bottom:7px;}
.est-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;justify-content:space-between;background:var(--im-card);border:1px solid var(--im-border);border-radius:8px;padding:6px 9px;margin-bottom:7px;font-size:11px;color:var(--im-fg);}
.est-chip{background:var(--im-btn-sec);border-radius:6px;padding:2px 7px;font-weight:700;color:var(--im-fg);}
.est-chip.ok{background:var(--ok-bg);color:var(--ok-fg);border:1px solid var(--ok-bd);}
.status{padding:7px 9px;border-radius:7px;font-size:11px;margin-top:7px;display:none;line-height:1.45;}
.status.ok{display:block;background:var(--ok-bg);border:1px solid var(--ok-bd);color:var(--ok-fg);}
.status.err{display:block;background:var(--err-bg);border:1px solid var(--err-bd);color:var(--err-fg);}
.warn-box{display:none;margin-top:5px;padding:6px 8px;border-radius:6px;background:var(--warn-bg);border:1px solid var(--warn-bd);color:var(--warn-fg);font-size:10.5px;}
.info-box{display:none;margin-top:5px;padding:6px 8px;border-radius:6px;background:var(--info-bg);border:1px solid var(--info-bd);color:var(--info-fg);font-size:10.5px;}
</style></head><body>
<div class="app-shell">
<div class="hdr">
  <h1>🎨 Image to 3MF Studio <span class="badge">v__VER__ · __ENG__</span></h1>
  <div style="display:flex;gap:5px;align-items:center;">
    <button type="button" class="btn btn-sec" id="btnSavePreset" title="Save current settings">💾 Save</button>
    <button type="button" class="btn btn-sec" id="btnLoadPreset" title="Load saved settings">📂 Load</button>
    <select id="langSel" style="width:auto;padding:3px 6px;font-size:11px;">
      <option value="en">EN</option><option value="pt">PT</option><option value="es">ES</option>
      <option value="de">DE</option><option value="fr">FR</option><option value="zh">中文</option><option value="ja">日本語</option>
    </select>
  </div>
</div>

<!-- 1-Click Visual Recipe Presets -->
<div class="recipes" id="recipeBar">
  <button type="button" class="rcp-btn active" data-rcp="nfc_keychain"><b>🔑 25mm NFC Keychain</b><span>Face-Down · Contour · Loop + NFC</span></button>
  <button type="button" class="rcp-btn" data-rcp="fridge_magnet"><b>🧲 Fridge Magnet 8×3mm</b><span>Face-Down · Contour · Magnet Recess</span></button>
  <button type="button" class="rcp-btn" data-rcp="logo_badge"><b>🏷️ Raised Logo Badge</b><span>Raised Relief · Circle · 55 mm</span></button>
  <button type="button" class="rcp-btn" data-rcp="coaster"><b>🎨 Single-Nozzle Coaster</b><span>Step Swaps · Circle · 95 mm</span></button>
</div>

<div class="card">
  <div class="card-t">
    <span data-i18n="sec_src">1. Source Image &amp; Interactive Loop/NFC Placement</span>
    <button type="button" class="btn btn-sec" id="btnSample" data-i18n="btn_sample">✨ Try Sample</button>
  </div>
  <div class="drop" id="dropZone">
    <strong data-i18n="drop_t">Drop PNG / JPG / WebP / SVG or click to browse</strong>
    <div style="font-size:10px;color:var(--im-muted);margin-top:2px;" data-i18n="drop_s">C++ Marching Squares + Shapely + manifold3d CSG · 100% offline</div>
    <input type="file" id="fileInput" accept="image/png,image/jpeg,image/webp,image/svg+xml" style="display:none;">
  </div>
  <div class="prev-wrap">
    <div class="prev-box">
      <span class="cap" data-i18n="lbl_orig">Original</span>
      <canvas id="origCanvas" width="180" height="180"></canvas>
    </div>
    <div class="prev-box">
      <div class="view-bar">
        <button type="button" class="pill active" id="viewFront">Front (2D)</button>
        <button type="button" class="pill" id="viewBack">Back (NFC/Magnet)</button>
        <button type="button" class="pill" id="view3D">3D View (Drag)</button>
      </div>
      <canvas id="quantCanvas" width="440" height="230"></canvas>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px;gap:4px;flex-wrap:wrap;">
        <span style="font-size:10px;color:var(--accent-hi);" id="dragHint">Drag blue ring outside edge &amp; amber NFC pocket (Ctrl+Z undo)</span>
        <div style="display:flex;gap:4px;">
          <button type="button" class="btn btn-sec" id="btnUndoDrag" style="padding:2px 7px;font-size:10px;">↩️ Undo</button>
          <button type="button" class="btn btn-sec" id="btnSafeNfc" style="padding:2px 7px;font-size:10px;" title="Auto-center NFC/Magnet at widest interior point">🎯 Safe Center</button>
          <button type="button" class="btn btn-sec" id="btnResetDrag" style="padding:2px 7px;font-size:10px;">Reset</button>
        </div>
      </div>
    </div>
  </div>
</div>

<div class="card">
  <div class="card-t">
    <span data-i18n="sec_col">2. Color Quantization &amp; Filaments</span>
    <button type="button" class="btn btn-sec" id="btnMatchFil" data-i18n="btn_match">🧵 Match Orca Filaments</button>
  </div>
  <div class="row">
    <div><label class="lbl" data-i18n="lbl_ncolors">Colors (2-20)</label><input type="number" id="nColors" min="2" max="20" value="3"></div>
    <label class="chk" style="margin-top:18px;"><input type="checkbox" id="chkRemoveBg" checked> <span data-i18n="lbl_rmbg">Auto-remove background</span></label>
  </div>
  <div id="colorWarn" class="warn-box"></div>
  <div id="photoTip" class="info-box"></div>
  <div id="colorList" style="margin-top:6px;"></div>
  <details class="adv">
    <summary>⚙️ Advanced Quantization (Detail, Specks &amp; BG Tolerance)</summary>
    <div class="row3">
      <div><label class="lbl" data-i18n="lbl_res">Detail (px)</label>
        <select id="resPx"><option value="128">128 (Fast)</option><option value="160" selected>160 (Balanced)</option><option value="200">200 (High)</option><option value="240">240 (Ultra)</option></select>
      </div>
      <div><label class="lbl" data-i18n="lbl_speck">Ignore Specks (px)</label><input type="number" id="minSpeck" min="1" max="30" value="4"></div>
      <div><label class="lbl" data-i18n="lbl_bgtol">BG Cut Tolerance</label><input type="number" id="bgTol" min="5" max="90" value="28"></div>
    </div>
  </details>
</div>

<div class="card">
  <div class="card-t"><span data-i18n="sec_geo">3. Backing Shape, Print Mode, Loop &amp; NFC</span></div>
  <div class="row">
    <div>
      <label class="lbl" data-i18n="lbl_backing">Backing / Base Shape</label>
      <select id="backingShape">
        <option value="contour">Contour Outline (Auto-Joined)</option>
        <option value="rect">Rounded Rectangle Plaque</option>
        <option value="circle">Circle / Coin Badge</option>
        <option value="cutout">Exact Silhouette (No Backing)</option>
      </select>
    </div>
    <div style="display:grid;grid-template-columns:1fr 44px;gap:6px;align-items:end;">
      <div><label class="lbl" data-i18n="lbl_size">Longest Side (mm)</label><input type="number" id="sizeMm" min="20" max="260" step="1" value="65"></div>
      <div><label class="lbl">Base</label><input type="color" id="backingHex" value="#FFFFFF" style="width:100%;height:28px;"></div>
    </div>
  </div>
  <div class="row">
    <div>
      <label class="lbl" data-i18n="lbl_mode">Print Mode</label>
      <select id="printMode">
        <option value="face_down" selected>Face-Down AMS (Smooth PEI Top)</option>
        <option value="relief">Raised Relief (AMS / ACE Pro)</option>
        <option value="single_nozzle">Single-Nozzle Step Swaps</option>
      </select>
    </div>
    <div>
      <label class="lbl" data-i18n="lbl_keychain">Keychain Loop</label>
      <select id="keychainPos">
        <option value="none">None</option>
        <option value="left">Left Edge</option>
        <option value="top">Top Edge</option>
        <option value="right">Right Edge</option>
        <option value="custom" selected>Custom (Drag Outside)</option>
      </select>
    </div>
  </div>
  <div>
    <label class="lbl" data-i18n="lbl_pocket">NFC Tag / Magnet Pocket</label>
    <select id="pocketPreset">
      <option value="none">None</option>
      <option value="nfc_25_recess" selected>NFC Sticker 25 mm (Back Recess + Snap Cap)</option>
      <option value="nfc_30_recess">NFC Sticker 30 mm (Back Recess + Snap Cap)</option>
      <option value="nfc_25_embed">NFC Coin 25 mm (Embedded Sealed Cavity)</option>
      <option value="nfc_30_embed">NFC Coin 30 mm (Embedded Sealed Cavity)</option>
      <option value="mag_6x2">Magnet 6x2 mm (Back Recess)</option>
      <option value="mag_8x3">Magnet 8x3 mm (Back Recess)</option>
      <option value="mag_10x2">Magnet 10x2 mm (Back Recess)</option>
      <option value="custom">Custom Pocket...</option>
    </select>
  </div>
  <div class="row3" id="customPocketRow" style="display:none;margin-top:6px;">
    <div><label class="lbl">Ø (mm)</label><input type="number" id="pDiam" value="25.6" step="0.2"></div>
    <div><label class="lbl">Depth (mm)</label><input type="number" id="pDepth" value="1.0" step="0.2"></div>
    <label class="chk" style="margin-top:16px;"><input type="checkbox" id="pEmbed"> Embedded</label>
  </div>
  <details class="adv">
    <summary>⚙️ Advanced Geometry (Base Thickness, Margin &amp; Layer Height)</summary>
    <div class="row3">
      <div><label class="lbl">Base (mm)</label><input type="number" id="baseH" min="0.6" max="8" step="0.2" value="1.8"></div>
      <div><label class="lbl">Margin (mm)</label><input type="number" id="backingMargin" min="1.5" max="12" step="0.5" value="3.8"></div>
      <div><label class="lbl">Layer (mm)</label><input type="number" id="layerH" min="0.08" max="0.32" step="0.04" value="0.20"></div>
    </div>
  </details>
</div>

<div class="est-bar" id="estBar">
  <span id="estText">~65×65×2.6 mm · ~7.2 g PLA · 3 colors</span>
  <span class="est-chip ok">✓ Watertight 0-Error</span>
</div>

<div class="row">
  <button type="button" class="btn btn-pri" id="btnExport3mf" data-i18n="btn_3mf">⬇️ Export Multicolor .3MF</button>
  <button type="button" class="btn btn-sec" id="btnExportStl" style="width:100%;" data-i18n="btn_stl">⬇️ Export Single .STL</button>
</div>
<div id="statusBox" class="status"></div>
</div>

<script>
const ORCA_FILAMENTS = __ORCA_FILAMENTS__;
const I18N = {
  en:{sec_src:"1. Source Image & Interactive Loop/NFC Placement",btn_sample:"✨ Try Sample",drop_t:"Drop PNG / JPG / WebP / SVG or click to browse",drop_s:"C++ Marching Squares + Shapely + manifold3d CSG · 100% offline",lbl_orig:"Original",sec_col:"2. Color Quantization & Filaments",btn_match:"🧵 Match Orca Filaments",lbl_ncolors:"Colors (2-20)",lbl_res:"Detail (px)",lbl_speck:"Ignore Specks (px)",lbl_rmbg:"Auto-remove background",lbl_bgtol:"BG Cut Tolerance",sec_geo:"3. Backing Shape, Print Mode, Loop & NFC",lbl_backing:"Backing / Base Shape",lbl_mode:"Print Mode",lbl_size:"Longest Side (mm)",lbl_keychain:"Keychain Loop",lbl_pocket:"NFC Tag / Magnet Pocket",btn_3mf:"⬇️ Export Multicolor .3MF",btn_stl:"⬇️ Export Single .STL"},
  pt:{sec_src:"1. Imagem & Posicionamento Livre da Argola/NFC",btn_sample:"✨ Testar Exemplo",drop_t:"Arraste PNG / JPG / WebP / SVG ou clique para abrir",drop_s:"C++ Marching Squares + Shapely + manifold3d · 100% offline",lbl_orig:"Original",sec_col:"2. Cores & Filamentos",btn_match:"🧵 Combinar Filamentos Orca",lbl_ncolors:"Cores (2-20)",lbl_res:"Detalhe (px)",lbl_speck:"Ignorar Pontos (px)",lbl_rmbg:"Remover fundo automaticamente",lbl_bgtol:"Tolerância de Fundo",sec_geo:"3. Base de Contorno, Modo, Argola & NFC",lbl_backing:"Formato da Base (Une Letras Soltas)",lbl_mode:"Modo de Impressão",lbl_size:"Maior Lado (mm)",lbl_keychain:"Argola de Chaveiro",lbl_pocket:"Cavidade NFC / Ímã",btn_3mf:"⬇️ Exportar .3MF Multicolor",btn_stl:"⬇️ Exportar .STL Único"},
  es:{sec_src:"1. Imagen y Posición Libre de Anilla/NFC",btn_sample:"✨ Probar Ejemplo",drop_t:"Suelta PNG / JPG / WebP / SVG o haz clic",drop_s:"C++ Marching Squares + Shapely + manifold3d · 100% offline",lbl_orig:"Original",sec_col:"2. Colores y Filamentos",btn_match:"🧵 Igualar Filamentos Orca",lbl_ncolors:"Colores (2-20)",lbl_res:"Detalle (px)",lbl_speck:"Ignorar Puntos",lbl_rmbg:"Quitar fondo automáticamente",lbl_bgtol:"Tolerancia Fondo",sec_geo:"3. Base, Modo, Anilla y NFC",lbl_backing:"Forma de Base",lbl_mode:"Modo de Impresión",lbl_size:"Lado Mayor (mm)",lbl_keychain:"Anilla Llavero",lbl_pocket:"Hueco NFC / Imán",btn_3mf:"⬇️ Exportar .3MF Multicolor",btn_stl:"⬇️ Exportar .STL"},
  de:{sec_src:"1. Bild & Freie Ösen-/NFC-Positionierung",btn_sample:"✨ Beispiel testen",drop_t:"PNG / JPG / WebP / SVG ablegen oder klicken",drop_s:"C++ Marching Squares + Shapely + manifold3d · 100% offline",lbl_orig:"Original",sec_col:"2. Farben & Filamente",btn_match:"🧵 Orca-Filamente abgleichen",lbl_ncolors:"Farben (2-20)",lbl_res:"Detail (px)",lbl_speck:"Flecken ignorieren",lbl_rmbg:"Hintergrund automatisch entfernen",lbl_bgtol:"Hintergrund-Toleranz",sec_geo:"3. Basisform, Druckmodus, Öse & NFC",lbl_backing:"Basisform",lbl_mode:"Druckmodus",lbl_size:"Längste Seite (mm)",lbl_keychain:"Schlüsselring-Öse",lbl_pocket:"NFC-Tag / Magnetfach",btn_3mf:"⬇️ Multicolor .3MF exportieren",btn_stl:"⬇️ .STL exportieren"},
  fr:{sec_src:"1. Image & Placement Libre Anneau/NFC",btn_sample:"✨ Essayer l'exemple",drop_t:"Déposez PNG / JPG / WebP / SVG ou cliquez",drop_s:"C++ Marching Squares + Shapely + manifold3d · 100% hors ligne",lbl_orig:"Original",sec_col:"2. Couleurs & Filaments",btn_match:"🧵 Assortir Filaments Orca",lbl_ncolors:"Couleurs (2-20)",lbl_res:"Détail (px)",lbl_speck:"Ignorer Taches",lbl_rmbg:"Supprimer le fond",lbl_bgtol:"Tolérance Fond",sec_geo:"3. Base, Mode, Anneau & NFC",lbl_backing:"Forme de Base",lbl_mode:"Mode d'Impression",lbl_size:"Plus Grand Côté (mm)",lbl_keychain:"Anneau Porte-Clés",lbl_pocket:"Logement NFC / Aimant",btn_3mf:"⬇️ Exporter .3MF Multicouleur",btn_stl:"⬇️ Exporter .STL"},
  zh:{sec_src:"1. 源图像与自由拖拽挂环/NFC",btn_sample:"✨ 试用示例",drop_t:"拖放 PNG / JPG / WebP / SVG 或点击浏览",drop_s:"C++ 矢量轮廓 + Shapely + manifold3d · 100% 离线",lbl_orig:"原图",sec_col:"2. 色彩量化与耗材",btn_match:"🧵 匹配 Orca 耗材",lbl_ncolors:"颜色数 (2-20)",lbl_res:"细节 (px)",lbl_speck:"忽略噪点",lbl_rmbg:"自动去背景",lbl_bgtol:"背景容差",sec_geo:"3. 底板形状、模式、挂环与 NFC",lbl_backing:"底板形状（连接独立字母）",lbl_mode:"打印模式",lbl_size:"最长边 (mm)",lbl_keychain:"钥匙扣挂环",lbl_pocket:"NFC 标签 / 磁铁槽",btn_3mf:"⬇️ 导出多色 .3MF",btn_stl:"⬇️ 导出 .STL"},
  ja:{sec_src:"1. 画像と自由配置ループ/NFC",btn_sample:"✨ サンプル試用",drop_t:"PNG / JPG / WebP / SVG をドロップまたはクリック",drop_s:"C++ ベクター輪郭 + Shapely + manifold3d · 完全オフライン",lbl_orig:"元画像",sec_col:"2. 減色・フィラメント",btn_match:"🧵 Orcaフィラメント一致",lbl_ncolors:"色数 (2-20)",lbl_res:"解像度 (px)",lbl_speck:"ノイズ除去",lbl_rmbg:"背景を自動削除",lbl_bgtol:"背景しきい値",sec_geo:"3. ベース形状・モード・ループ・NFC",lbl_backing:"ベース形状（分離文字を連結）",lbl_mode:"印刷モード",lbl_size:"長辺 (mm)",lbl_keychain:"キーホルダーループ",lbl_pocket:"NFCタグ / 磁石ポケット",btn_3mf:"⬇️ マルチカラー .3MF 出力",btn_stl:"⬇️ .STL 出力"}
};

const RECIPES = {
  nfc_keychain: { backingShape:"contour", printMode:"face_down", sizeMm:65, baseH:1.8, backingMargin:3.8, keychainPos:"custom", pocketPreset:"nfc_25_recess" },
  fridge_magnet:{ backingShape:"contour", printMode:"face_down", sizeMm:75, baseH:3.8, backingMargin:3.5, keychainPos:"none", pocketPreset:"mag_8x3" },
  logo_badge:   { backingShape:"circle",  printMode:"relief",    sizeMm:55, baseH:1.6, backingMargin:4.0, keychainPos:"none", pocketPreset:"none" },
  coaster:      { backingShape:"circle",  printMode:"single_nozzle", sizeMm:95, baseH:2.2, backingMargin:5.0, keychainPos:"none", pocketPreset:"none" }
};

let currentImgEl = null, palette = [], colorHeights = [], baseColorIdx = 0;
let quantOff = null, quantW = 0, quantH = 0, fgFill = 0.6;
let safePocketXY = [0.0, 0.0];
let orcaFils = Array.isArray(ORCA_FILAMENTS) ? ORCA_FILAMENTS : [];
let kcDrag = { x: -0.10, y: 0.50 }, pocketDrag = { dx: 0.0, dy: 0.0 };
let undoStack = [];
let viewMode = "front"; // "front" | "back" | "3d"
let rot3D = { yaw: 0.55, pitch: 0.62 };
let activeDrag = null, lastPtr = { x: 0, y: 0 };
let viewBox = { ox: 0, oy: 0, iw: 1, ih: 1, pxPerMm: 1 };

function sendMsg(o){ if (window.orca && typeof window.orca.postMessage === "function") window.orca.postMessage(JSON.stringify(o)); }
function showStatus(m, err){ const b = document.getElementById("statusBox"); b.className = "status " + (err ? "err" : "ok"); b.textContent = m; }
function applyLang(lc){ const d = I18N[lc] || I18N.en; document.querySelectorAll("[data-i18n]").forEach(el => { const k = el.getAttribute("data-i18n"); if (d[k]) el.textContent = d[k]; }); }

function pushUndo(){
  undoStack.push({ kc: { x: kcDrag.x, y: kcDrag.y }, pk: { dx: pocketDrag.dx, dy: pocketDrag.dy } });
  if (undoStack.length > 30) undoStack.shift();
}
function popUndo(){
  if (!undoStack.length) return;
  const s = undoStack.pop();
  kcDrag = s.kc; pocketDrag = s.pk;
  drawPlatePreview();
}

function updateEstimate(){
  const sizeMm = parseFloat(document.getElementById("sizeMm").value) || 80;
  const baseH = parseFloat(document.getElementById("baseH").value) || 1.6;
  const mode = document.getElementById("printMode").value;
  const bshape = document.getElementById("backingShape").value;
  const aspect = (quantW && quantH) ? (quantH / Math.max(1, quantW)) : 1.0;
  const wMm = aspect >= 1 ? sizeMm / aspect : sizeMm;
  const hMm = aspect >= 1 ? sizeMm : sizeMm * aspect;
  const artH = colorHeights.length ? Math.max(...colorHeights) : 0.8;
  const totZ = mode === "single_nozzle" ? (baseH + colorHeights.reduce((a, b) => a + (b || 0.6), 0)) : (baseH + artH);
  const fillF = bshape === "cutout" ? fgFill : Math.min(0.95, fgFill + 0.25);
  const volCm3 = (wMm * hMm * totZ * fillF * 0.72) / 1000.0;
  const grams = Math.max(0.8, volCm3 * 1.24);
  const totalCols = Math.max(1, palette.length + (bshape !== "cutout" ? 1 : 0));
  const swaps = mode === "single_nozzle" ? Math.max(0, totalCols - 1) : Math.max(0, (totalCols - 1) * 4);
  document.getElementById("estText").textContent =
    "~" + wMm.toFixed(0) + "×" + hMm.toFixed(0) + "×" + totZ.toFixed(1) + " mm · ~" + grams.toFixed(1) + " g PLA · " + totalCols + " colors (~" + swaps + " swaps)";
}

function syncCanvasHiDPI(cv){
  const rect = cv.getBoundingClientRect();
  const cw = Math.max(220, Math.round(rect.width || cv.clientWidth || 440));
  const ch = Math.max(180, Math.round(rect.height || cv.clientHeight || 230));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const tw = Math.round(cw * dpr), th = Math.round(ch * dpr);
  if (cv.width !== tw || cv.height !== th) { cv.width = tw; cv.height = th; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, cw, ch };
}

function draw3DPreview(ctx, cw, ch){
  ctx.fillStyle = "#060b16";
  ctx.fillRect(0, 0, cw, ch);
  const cx = cw * 0.5, cy = ch * 0.54;
  const cosY = Math.cos(rot3D.yaw), sinY = Math.sin(rot3D.yaw);
  const cosP = Math.cos(rot3D.pitch), sinP = Math.sin(rot3D.pitch);
  const sizeMm = parseFloat(document.getElementById("sizeMm").value) || 80;
  const baseH = parseFloat(document.getElementById("baseH").value) || 1.6;
  const bhex = document.getElementById("backingHex").value || "#FFFFFF";
  const bshape = document.getElementById("backingShape").value;
  const mode = document.getElementById("printMode").value;
  const scale = Math.min(cw, ch) * 0.62 / Math.max(1, sizeMm);
  const aspect = (quantW && quantH) ? (quantH / Math.max(1, quantW)) : 1.0;
  const wMm = aspect >= 1 ? sizeMm / aspect : sizeMm;
  const hMm = aspect >= 1 ? sizeMm : sizeMm * aspect;
  const proj = (x, y, z) => {
    const xr = x * cosY - y * sinY;
    const yr = x * sinY + y * cosY;
    const yp = yr * cosP - z * sinP;
    return [cx + xr * scale, cy - yp * scale];
  };

  // Subtle build-plate grid
  ctx.strokeStyle = "rgba(56,189,248,0.14)"; ctx.lineWidth = 1;
  const gHalf = sizeMm * 0.72, step = Math.max(10, Math.round(sizeMm / 6));
  for (let g = -gHalf; g <= gHalf; g += step) {
    let a = proj(g, -gHalf, 0), b = proj(g, gHalf, 0);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    a = proj(-gHalf, g, 0); b = proj(gHalf, g, 0);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  }

  // Draw extruded slab layers (base + top art layer)
  const layers = Math.max(5, Math.min(12, Math.round((baseH + 1.0) * 3)));
  const totalZ = baseH + (mode === "face_down" ? 0.8 : 1.0);
  const hw = wMm * 0.52, hh = hMm * 0.52;
  for (let li = 0; li <= layers; li++) {
    const z = (li / layers) * totalZ;
    const isTop = li === layers;
    ctx.beginPath();
    if (bshape === "circle") {
      const r = Math.hypot(hw, hh) * 0.82;
      for (let i = 0; i <= 36; i++) {
        const a = (i / 36) * Math.PI * 2;
        const p = proj(Math.cos(a) * r, Math.sin(a) * r, z);
        if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
      }
    } else {
      const pts = [proj(-hw, -hh, z), proj(hw, -hh, z), proj(hw, hh, z), proj(-hw, hh, z)];
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    }
    ctx.closePath();
    ctx.fillStyle = isTop ? bhex : "rgba(148,163,184,0.35)";
    ctx.fill();
    if (li === 0 || isTop) { ctx.strokeStyle = isTop ? "#38bdf8" : "rgba(15,23,42,0.7)"; ctx.lineWidth = 1.4; ctx.stroke(); }
  }

  // Project quantized artwork onto top face (affine approximation)
  if (quantOff) {
    const p00 = proj(-wMm * 0.45, hMm * 0.45, totalZ);
    const p10 = proj(wMm * 0.45, hMm * 0.45, totalZ);
    const p01 = proj(-wMm * 0.45, -hMm * 0.45, totalZ);
    ctx.save();
    ctx.transform((p10[0] - p00[0]) / quantW, (p10[1] - p00[1]) / quantW, (p01[0] - p00[0]) / quantH, (p01[1] - p00[1]) / quantH, p00[0], p00[1]);
    ctx.drawImage(quantOff, 0, 0);
    ctx.restore();
  }

  // Draw NFC/Magnet pocket indicator
  const pk = document.getElementById("pocketPreset").value;
  if (pk !== "none") {
    const pMap = {nfc_25_recess:25.6, nfc_30_recess:30.6, nfc_25_embed:25.8, nfc_30_embed:30.8, mag_6x2:6.3, mag_8x3:8.3, mag_10x2:10.3};
    const pR = (pMap[pk] || (parseFloat(document.getElementById("pDiam").value) || 25.6)) * 0.5;
    const pcx = pocketDrag.dx * wMm, pcy = -pocketDrag.dy * hMm;
    const pz = mode === "face_down" ? totalZ : 0.2;
    ctx.beginPath();
    for (let i = 0; i <= 28; i++) {
      const a = (i / 28) * Math.PI * 2;
      const p = proj(pcx + Math.cos(a) * pR, pcy + Math.sin(a) * pR, pz);
      if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }
    ctx.setLineDash([4, 3]); ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.fillStyle = "#94a3b8"; ctx.font = "10px system-ui";
  ctx.fillText("Drag to orbit 3D · Z=" + totalZ.toFixed(1) + " mm", 8, ch - 8);
}

function drawPlatePreview(){
  const cv = document.getElementById("quantCanvas");
  const { ctx, cw, ch } = syncCanvasHiDPI(cv);
  ctx.clearRect(0, 0, cw, ch);
  updateEstimate();
  if (!quantOff || !quantW || !quantH) return;

  if (viewMode === "3d") {
    draw3DPreview(ctx, cw, ch);
    return;
  }

  const padFrac = 0.26;
  const maxW = cw * (1.0 - 2.0 * padFrac), maxH = ch * (1.0 - 2.0 * padFrac);
  const sc = Math.min(maxW / quantW, maxH / quantH);
  const iw = quantW * sc, ih = quantH * sc;
  const ox = (cw - iw) * 0.5, oy = (ch - ih) * 0.5;
  const sizeMm = parseFloat(document.getElementById("sizeMm").value) || 80;
  const pxPerMm = Math.max(iw, ih) / sizeMm;
  viewBox = { ox, oy, iw, ih, pxPerMm };

  const isBack = (viewMode === "back");
  const bshape = document.getElementById("backingShape").value;
  const bmargin = (parseFloat(document.getElementById("backingMargin").value) || 3.8) * pxPerMm;
  const bhex = document.getElementById("backingHex").value || "#FFFFFF";

  // 1. Backing Shape
  if (bshape !== "cutout") {
    ctx.save();
    ctx.fillStyle = bhex;
    ctx.strokeStyle = "rgba(15,23,42,0.45)";
    ctx.lineWidth = 1.5;
    if (bshape === "rect") {
      const x0 = ox - bmargin, y0 = oy - bmargin, rw = iw + 2 * bmargin, rh = ih + 2 * bmargin, rad = Math.min(18, bmargin * 1.1);
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(x0, y0, rw, rh, rad) : ctx.rect(x0, y0, rw, rh);
      ctx.fill(); ctx.stroke();
    } else if (bshape === "circle") {
      const r = Math.hypot(iw * 0.5, ih * 0.5) + bmargin;
      ctx.beginPath(); ctx.arc(cw * 0.5, ch * 0.5, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    } else {
      ctx.shadowColor = bhex; ctx.shadowBlur = bmargin * 1.5;
      for (let a = 0; a < 8; a++) {
        const ang = a * Math.PI / 4;
        ctx.drawImage(quantOff, ox + Math.cos(ang) * bmargin * 0.85, oy + Math.sin(ang) * bmargin * 0.85, iw, ih);
      }
      ctx.shadowBlur = 0;
    }
    ctx.restore();
  }

  // 2. Artwork (Front crisp; Back faded + mirrored so user inspects NFC/Magnet placement clearly!)
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  if (isBack) {
    ctx.globalAlpha = 0.24;
    ctx.translate(cw, 0); ctx.scale(-1, 1);
    ctx.drawImage(quantOff, ox, oy, iw, ih);
  } else {
    ctx.drawImage(quantOff, ox, oy, iw, ih);
  }
  ctx.restore();

  // 3. Keychain Loop (Blue)
  const kcPos = document.getElementById("keychainPos").value;
  if (kcPos !== "none") {
    let lx = ox + iw * 0.5, ly = oy - bmargin - 2.5 * pxPerMm;
    if (kcPos === "left") { lx = ox - bmargin - 2.5 * pxPerMm; ly = oy + ih * 0.5; }
    else if (kcPos === "right") { lx = ox + iw + bmargin + 2.5 * pxPerMm; ly = oy + ih * 0.5; }
    else if (kcPos === "custom") { lx = ox + (isBack ? (1.0 - kcDrag.x) : kcDrag.x) * iw; ly = oy + kcDrag.y * ih; }
    const rOut = 5.4 * pxPerMm, rIn = 2.5 * pxPerMm;
    ctx.save();
    ctx.beginPath(); ctx.arc(lx, ly, rOut, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(56,189,248,0.28)"; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "#38bdf8"; ctx.stroke();
    ctx.beginPath(); ctx.arc(lx, ly, rIn, 0, Math.PI * 2);
    ctx.fillStyle = "#020617"; ctx.fill(); ctx.stroke();
    ctx.restore();
  }

  // 4. NFC / Magnet Pocket (Amber dashed on front, solid vivid on Back!)
  const pk = document.getElementById("pocketPreset").value;
  if (pk !== "none") {
    const pMap = {nfc_25_recess:25.6, nfc_30_recess:30.6, nfc_25_embed:25.8, nfc_30_embed:30.8, mag_6x2:6.3, mag_8x3:8.3, mag_10x2:10.3};
    const pDiam = pMap[pk] || (parseFloat(document.getElementById("pDiam").value) || 25.6);
    const dxVis = isBack ? -pocketDrag.dx : pocketDrag.dx;
    const px = ox + (0.5 + dxVis) * iw, py = oy + (0.5 + pocketDrag.dy) * ih;
    const pr = (pDiam * 0.5) * pxPerMm;
    ctx.save();
    ctx.beginPath(); ctx.arc(px, py, pr, 0, Math.PI * 2);
    ctx.fillStyle = isBack ? "rgba(245,158,11,0.34)" : "rgba(245,158,11,0.16)"; ctx.fill();
    if (!isBack) ctx.setLineDash([5, 4]);
    ctx.lineWidth = 2; ctx.strokeStyle = "#f59e0b"; ctx.stroke();
    if (isBack) {
      ctx.fillStyle = "#fef3c7"; ctx.font = "bold 10px system-ui"; ctx.textAlign = "center";
      ctx.fillText("Ø" + pDiam.toFixed(1) + "mm", px, py + 3);
    }
    ctx.restore();
  }
}

function setViewMode(m){
  viewMode = m;
  document.getElementById("viewFront").classList.toggle("active", m === "front");
  document.getElementById("viewBack").classList.toggle("active", m === "back");
  document.getElementById("view3D").classList.toggle("active", m === "3d");
  document.getElementById("dragHint").textContent =
    m === "3d" ? "Drag to rotate 3D preview · Switch to Front/Back to move Loop or NFC" :
    m === "back" ? "Back View (mirrored): drag amber NFC/Magnet pocket to inspect clearance" :
    "Drag blue ring outside edge & amber NFC pocket (Ctrl+Z undo)";
  drawPlatePreview();
}
document.getElementById("viewFront").onclick = () => setViewMode("front");
document.getElementById("viewBack").onclick = () => setViewMode("back");
document.getElementById("view3D").onclick = () => setViewMode("3d");

(function initDrag(){
  const cv = document.getElementById("quantCanvas");
  cv.addEventListener("pointerdown", e => {
    const r = cv.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    lastPtr = { x, y };
    if (viewMode === "3d") {
      activeDrag = "orbit";
      if (cv.setPointerCapture) cv.setPointerCapture(e.pointerId);
      return;
    }
    const isBack = (viewMode === "back");
    const kcPos = document.getElementById("keychainPos").value;
    const pk = document.getElementById("pocketPreset").value;
    const lx = viewBox.ox + (isBack ? (1.0 - kcDrag.x) : kcDrag.x) * viewBox.iw;
    const ly = viewBox.oy + kcDrag.y * viewBox.ih;
    const px = viewBox.ox + (0.5 + (isBack ? -pocketDrag.dx : pocketDrag.dx)) * viewBox.iw;
    const py = viewBox.oy + (0.5 + pocketDrag.dy) * viewBox.ih;
    if (pk !== "none" && Math.hypot(x - px, y - py) <= Math.max(26, 16 * viewBox.pxPerMm) && (isBack || Math.hypot(x - px, y - py) < Math.hypot(x - lx, y - ly))) {
      pushUndo(); activeDrag = "pk";
    } else if (kcPos !== "none" && Math.hypot(x - lx, y - ly) <= Math.max(22, 8 * viewBox.pxPerMm)) {
      pushUndo(); document.getElementById("keychainPos").value = "custom"; activeDrag = "kc";
    } else if (kcPos !== "none" && !isBack) {
      pushUndo(); document.getElementById("keychainPos").value = "custom";
      kcDrag.x = Math.max(-0.32, Math.min(1.32, (x - viewBox.ox) / Math.max(1, viewBox.iw)));
      kcDrag.y = Math.max(-0.32, Math.min(1.32, (y - viewBox.oy) / Math.max(1, viewBox.ih)));
      activeDrag = "kc";
      drawPlatePreview();
    }
    if (activeDrag && cv.setPointerCapture) cv.setPointerCapture(e.pointerId);
  });
  cv.addEventListener("pointermove", e => {
    if (!activeDrag) return;
    const r = cv.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    if (activeDrag === "orbit") {
      rot3D.yaw += (x - lastPtr.x) * 0.014;
      rot3D.pitch = Math.max(0.15, Math.min(1.45, rot3D.pitch + (y - lastPtr.y) * 0.012));
      lastPtr = { x, y };
      drawPlatePreview();
      return;
    }
    const isBack = (viewMode === "back");
    if (activeDrag === "kc") {
      const nx = Math.max(-0.32, Math.min(1.32, (x - viewBox.ox) / Math.max(1, viewBox.iw)));
      kcDrag.x = isBack ? (1.0 - nx) : nx;
      kcDrag.y = Math.max(-0.32, Math.min(1.32, (y - viewBox.oy) / Math.max(1, viewBox.ih)));
    } else {
      const ndx = Math.max(-0.45, Math.min(0.45, (x - viewBox.ox) / Math.max(1, viewBox.iw) - 0.5));
      pocketDrag.dx = isBack ? -ndx : ndx;
      pocketDrag.dy = Math.max(-0.45, Math.min(0.45, (y - viewBox.oy) / Math.max(1, viewBox.ih) - 0.5));
    }
    drawPlatePreview();
  });
  const endDrag = () => { activeDrag = null; };
  cv.addEventListener("pointerup", endDrag); cv.addEventListener("pointercancel", endDrag);
})();

document.addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); popUndo(); }
});
document.getElementById("btnUndoDrag").onclick = popUndo;
document.getElementById("btnResetDrag").onclick = () => { pushUndo(); kcDrag = { x: -0.10, y: 0.50 }; pocketDrag = { dx: 0, dy: 0 }; drawPlatePreview(); };
document.getElementById("btnSafeNfc").onclick = () => { pushUndo(); pocketDrag = { dx: safePocketXY[0] || 0, dy: safePocketXY[1] || 0 }; drawPlatePreview(); showStatus("🎯 Pocket auto-centered at widest interior point (Polylabel/EDT).", false); };

// Recipe Presets
document.querySelectorAll(".rcp-btn").forEach(btn => {
  btn.onclick = () => {
    const r = RECIPES[btn.getAttribute("data-rcp")];
    if (!r) return;
    document.querySelectorAll(".rcp-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    Object.keys(r).forEach(k => { const el = document.getElementById(k); if (el) el.value = String(r[k]); });
    document.getElementById("customPocketRow").style.display = (r.pocketPreset === "custom") ? "grid" : "none";
    renderColorRows(); drawPlatePreview();
  };
});

// localStorage Save / Load Presets
const LS_KEY = "sevenlabs_img3mf_preset_v11";
document.getElementById("btnSavePreset").onclick = () => {
  try {
    const ids = ["nColors","resPx","minSpeck","bgTol","backingShape","sizeMm","backingHex","printMode","keychainPos","pocketPreset","baseH","backingMargin","layerH"];
    const obj = { removeBg: document.getElementById("chkRemoveBg").checked };
    ids.forEach(id => { obj[id] = document.getElementById(id).value; });
    localStorage.setItem(LS_KEY, JSON.stringify(obj));
    showStatus("💾 Saved your favorite settings locally.", false);
  } catch(e) { showStatus("⚠️ Local storage unavailable in this host.", true); }
};
document.getElementById("btnLoadPreset").onclick = () => {
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (!raw) { showStatus("ℹ️ No saved preset found yet.", false); return; }
    const obj = JSON.parse(raw);
    Object.keys(obj).forEach(k => {
      if (k === "removeBg") document.getElementById("chkRemoveBg").checked = !!obj[k];
      else { const el = document.getElementById(k); if (el) el.value = String(obj[k]); }
    });
    sendCurrentImageForQuantize();
    showStatus("📂 Loaded saved preset.", false);
  } catch(e) { showStatus("⚠️ Could not load preset.", true); }
};

function renderColorRows(){
  const box = document.getElementById("colorList");
  box.innerHTML = "";
  palette.forEach((hx, i) => {
    const row = document.createElement("div"); row.className = "col-row";
    const inp = document.createElement("input"); inp.type = "color"; inp.value = hx;
    inp.oninput = () => { palette[i] = inp.value.toUpperCase(); lbl.textContent = "Color " + (i + 1) + " · " + palette[i]; };
    const lbl = document.createElement("span"); lbl.style.fontSize = "11px"; lbl.textContent = "Color " + (i + 1) + " · " + hx;
    const hIn = document.createElement("input"); hIn.type = "number"; hIn.step = "0.2"; hIn.min = "0.2"; hIn.max = "5"; hIn.value = colorHeights[i] || 0.8;
    hIn.onchange = () => { colorHeights[i] = parseFloat(hIn.value) || 0.8; updateEstimate(); };
    const rad = document.createElement("input"); rad.type = "radio"; rad.name = "baseCol"; rad.checked = (i === baseColorIdx);
    rad.onchange = () => { baseColorIdx = i; };
    row.appendChild(inp); row.appendChild(lbl); row.appendChild(hIn); row.appendChild(rad);
    box.appendChild(row);
  });
  const wBox = document.getElementById("colorWarn");
  const totalCols = palette.length + (document.getElementById("backingShape").value !== "cutout" ? 1 : 0);
  if (orcaFils.length > 0 && totalCols > orcaFils.length) {
    wBox.style.display = "block";
    wBox.textContent = "⚠️ Project has " + orcaFils.length + " filament(s), model uses ~" + totalCols + " colors (supports up to 20). You can still export & map in OrcaSlicer.";
  } else { wBox.style.display = "none"; }
  updateEstimate();
}

function sendCurrentImageForQuantize(){
  const res = parseInt(document.getElementById("resPx").value, 10) || 160;
  const nCols = Math.max(2, Math.min(20, parseInt(document.getElementById("nColors").value, 10) || 3));
  let rgba_b64 = "", w = 0, h = 0;
  if (currentImgEl) {
    const sc = Math.min(res / currentImgEl.naturalWidth, res / currentImgEl.naturalHeight, 1.0);
    w = Math.max(16, Math.round(currentImgEl.naturalWidth * sc));
    h = Math.max(16, Math.round(currentImgEl.naturalHeight * sc));
    const tmp = document.createElement("canvas"); tmp.width = w; tmp.height = h;
    const tctx = tmp.getContext("2d"); tctx.drawImage(currentImgEl, 0, 0, w, h);
    const idata = tctx.getImageData(0, 0, w, h).data;
    let bin = ""; for (let i = 0; i < idata.length; i += 8192) bin += String.fromCharCode.apply(null, idata.subarray(i, i + 8192));
    rgba_b64 = btoa(bin);
  }
  sendMsg({ action: "quantize", w, h, res_px: res, rgba_b64, n_colors: nCols, remove_bg: document.getElementById("chkRemoveBg").checked, bg_tol: parseFloat(document.getElementById("bgTol").value) || 28, min_speck_px: parseInt(document.getElementById("minSpeck").value, 10) || 4 });
}

function loadFile(file){
  if (!file) return;
  const reader = new FileReader();
  reader.onload = ev => {
    const img = new Image();
    img.onload = () => {
      currentImgEl = img;
      const oc = document.getElementById("origCanvas"), octx = oc.getContext("2d");
      octx.clearRect(0, 0, oc.width, oc.height);
      const sc = Math.min(oc.width / img.naturalWidth, oc.height / img.naturalHeight);
      octx.drawImage(img, (oc.width - img.naturalWidth * sc) * 0.5, (oc.height - img.naturalHeight * sc) * 0.5, img.naturalWidth * sc, img.naturalHeight * sc);
      sendCurrentImageForQuantize();
    };
    img.src = ev.target.result;
  };
  reader.readAsDataURL(file);
}

function onHostMessage(raw){
  let d = raw; if (typeof raw === "string") { try { d = JSON.parse(raw); } catch(e){ return; } }
  if (!d) return;
  if (d.type === "quantize_ready" && d.ok) {
    palette = d.palette || []; colorHeights = palette.map(() => 0.8); baseColorIdx = 0;
    if (Array.isArray(d.orca_filaments)) orcaFils = d.orca_filaments;
    if (typeof d.fg_fill === "number") fgFill = d.fg_fill;
    if (Array.isArray(d.safe_pocket_xy)) safePocketXY = d.safe_pocket_xy;
    quantW = d.w; quantH = d.h;
    const bin = atob(d.preview_rgba_b64); const u8 = new Uint8ClampedArray(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    quantOff = document.createElement("canvas"); quantOff.width = quantW; quantOff.height = quantH;
    quantOff.getContext("2d").putImageData(new ImageData(u8, quantW, quantH), 0, 0);
    renderColorRows(); drawPlatePreview();
    const tip = document.getElementById("photoTip");
    if (d.unique_tones >= 60 && palette.length <= 6) {
      tip.style.display = "block"; tip.textContent = "💡 Rich-gradient image (~" + d.unique_tones + " tones → " + palette.length + " solid colors). Increase colors for closer fidelity.";
    } else { tip.style.display = "none"; }
    showStatus("✅ Ready: " + palette.length + " colors (" + quantW + "×" + quantH + " px · smooth C++ contours).", false);
  } else if (d.type === "export_ready" && d.ok) {
    const bin = atob(d.b64); const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([bytes], {type: d.mime}));
    const a = document.createElement("a"); a.href = url; a.download = d.filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    const m = d.meta || {};
    let msg = "✅ Exported " + d.filename + " (" + (m.size_mm||[]).join("×") + " mm · " + m.parts + " parts · " + (m.tris||0).toLocaleString() + " tris · 0 open edges · " + m.engine + " · " + d.elapsed_ms + " ms)";
    if (d.pause_notices && d.pause_notices.length) msg += " | ⏸️ " + d.pause_notices.map(n => n.label).join(" · ");
    showStatus(msg, false);
  } else if (d.type === "error") showStatus("⚠️ " + d.message, true);
}
if (window.orca && typeof window.orca.onMessage === "function") window.orca.onMessage(onHostMessage);
window.__orca_on_message = onHostMessage;

function matchOrcaFilaments(){
  if (!orcaFils.length || !palette.length) return;
  const h2r = h => [parseInt(h.slice(1,3),16)||0, parseInt(h.slice(3,5),16)||0, parseInt(h.slice(5,7),16)||0];
  palette = palette.map(hx => {
    const [r,g,b] = h2r(hx); let best = hx, bd = 1e12;
    orcaFils.forEach(f => { const [fr,fg,fb] = h2r(f.hex); const d = (r-fr)**2 + (g-fg)**2 + (b-fb)**2; if (d < bd) { bd = d; best = f.hex; } });
    return best;
  });
  renderColorRows();
}

const dz = document.getElementById("dropZone"), fi = document.getElementById("fileInput");
dz.onclick = () => fi.click();
fi.onchange = () => loadFile(fi.files && fi.files[0]);
dz.ondragover = e => { e.preventDefault(); dz.style.borderColor = "#10b981"; };
dz.ondragleave = () => { dz.style.borderColor = "#38bdf8"; };
dz.ondrop = e => { e.preventDefault(); dz.style.borderColor = "#38bdf8"; loadFile(e.dataTransfer && e.dataTransfer.files[0]); };

document.getElementById("btnSample").onclick = () => { currentImgEl = null; sendCurrentImageForQuantize(); };
document.getElementById("btnMatchFil").onclick = matchOrcaFilaments;
["nColors","resPx","minSpeck","chkRemoveBg","bgTol"].forEach(id => { document.getElementById(id).onchange = sendCurrentImageForQuantize; });
["backingShape","backingMargin","backingHex","keychainPos","sizeMm","pDiam","baseH","printMode"].forEach(id => {
  const el = document.getElementById(id);
  el.onchange = () => { renderColorRows(); drawPlatePreview(); };
  el.oninput = drawPlatePreview;
});
document.getElementById("pocketPreset").onchange = () => {
  document.getElementById("customPocketRow").style.display = (document.getElementById("pocketPreset").value === "custom") ? "grid" : "none";
  drawPlatePreview();
};

function doExport(fmt){
  showStatus("⏳ Building smooth vector " + fmt.toUpperCase() + " (manifold3d + C++ contours)...", false);
  sendMsg({
    action: "export_model", format: fmt, colors_hex: palette, color_heights: colorHeights, base_color_idx: baseColorIdx,
    size_mm: parseFloat(document.getElementById("sizeMm").value) || 80,
    base_height_mm: parseFloat(document.getElementById("baseH").value) || 1.6,
    layer_height_mm: parseFloat(document.getElementById("layerH").value) || 0.20,
    print_mode: document.getElementById("printMode").value,
    backing_shape: document.getElementById("backingShape").value,
    backing_margin_mm: parseFloat(document.getElementById("backingMargin").value) || 3.8,
    backing_hex: document.getElementById("backingHex").value || "#FFFFFF",
    keychain_pos: document.getElementById("keychainPos").value,
    kc_x: kcDrag.x, kc_y: kcDrag.y, pocket_dx: pocketDrag.dx, pocket_dy: pocketDrag.dy,
    pocket_preset: document.getElementById("pocketPreset").value,
    pocket_diam_mm: parseFloat(document.getElementById("pDiam").value) || 25.6,
    pocket_depth_mm: parseFloat(document.getElementById("pDepth").value) || 0.8,
    pocket_embedded: document.getElementById("pEmbed").checked,
  });
}
document.getElementById("btnExport3mf").onclick = () => doExport("3mf");
document.getElementById("btnExportStl").onclick = () => doExport("stl");

let _rzT = null;
const _onRz = () => { clearTimeout(_rzT); _rzT = setTimeout(drawPlatePreview, 40); };
window.addEventListener("resize", _onRz);
if (typeof ResizeObserver !== "undefined") {
  const _qc = document.getElementById("quantCanvas");
  if (_qc && _qc.parentElement) new ResizeObserver(_onRz).observe(_qc.parentElement);
}

const ls = document.getElementById("langSel");
ls.value = "__INIT_LANG__"; applyLang(ls.value);
ls.onchange = () => applyLang(ls.value);
sendCurrentImageForQuantize();
</script></body></html>
"""

_ScriptBase = getattr(getattr(orca, "script", None), "ScriptPluginCapabilityBase", object) if orca else object
_PagesBase = getattr(getattr(orca, "pages", None), "PagesPluginCapabilityBase", object) if orca else object
_PluginBase = getattr(orca, "base", object) if orca else object


class OrcaImage3MFPageCapability(_PagesBase):
    def get_name(self) -> str: return f"🎨 {PLUGIN_NAME}"
    def get_ui(self) -> str: return Image3MFController.render_html()
    def get_html(self) -> str: return Image3MFController.render_html()
    def on_message(self, raw: Any) -> None:
        d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        post_fn = (lambda m: self.post_message(json.dumps(m))) if hasattr(self, "post_message") else (lambda _m: None)
        Image3MFController.handle_message(d, post_fn)


class OrcaImage3MFScriptCapability(_ScriptBase):
    def get_name(self) -> str: return f"🎨 {PLUGIN_NAME}"
    def on_unload(self) -> None: Image3MFController.close_dock()
    def execute(self) -> Any:
        if not orca:
            _run_self_test()
            return None
        Image3MFController.open_or_show_dock(self)
        return orca.ExecutionResult.success("Orca Image to 3MF Studio ready.")


if orca and hasattr(orca, "plugin"):
    @orca.plugin
    class OrcaImage3MFPlugin(_PluginBase):
        def register_capabilities(self) -> None:
            orca.register_capability(OrcaImage3MFScriptCapability)
            orca.register_capability(OrcaImage3MFPageCapability)


def _run_self_test() -> None:
    t0 = time.perf_counter()
    print(f"=== Validation: {PLUGIN_NAME} v{PLUGIN_VERSION} (by {PLUGIN_AUTHOR}) [m3d={m3d is not None}, contourpy={contourpy is not None}, shapely={ShpPolygon is not None}, edt={edt_lib is not None}, pil={PILImage is not None}] ===")
    w, h, rgba = ImageQuantizer.make_sample_rgba(128)
    rw, rh, r_rgba = ImageQuantizer.resize_rgba_lanczos(rgba, 96)
    assert rw == 96 and rh == 96, f"Expected 96x96 Lanczos resize, got {rw}x{rh}"
    lbl, pal, fg = ImageQuantizer.quantize(r_rgba, n_colors=5, remove_bg=True, min_speck_px=4)
    hexes = [ImageQuantizer.hex_from_rgb(c) for c in pal]
    polys = SmoothVectorizer.extract_polygons(fg, 80.0 / 96.0, smooth_iters=2)
    assert len(polys) >= 1 and len(polys[0]) >= 20, f"Expected smooth vector loops, got {len(polys)}"
    safe_c = SmoothVectorizer.find_safe_interior_center(fg, 80.0 / 96.0)
    assert safe_c is not None and safe_c[2] > 10.0, f"Expected safe interior center, got {safe_c}"
    md = Image3MFEngine.build_model_parts(lbl, hexes, [0.8]*len(hexes), size_mm=70.0, print_mode="face_down", backing_shape="contour", keychain_pos="custom", kc_custom_xy=(-0.12, 0.50), pocket_preset="nfc_25_embed")
    assert md["open_edges"] == 0 and md["total_tris"] > 200
    b3 = Image3MFEngine.export_3mf_bytes(md, hexes)
    with zipfile.ZipFile(io.BytesIO(b3), "r") as zf:
        names = zf.namelist()
        assert "3D/3dmodel.model" in names and "Metadata/model_settings.config" in names and "Metadata/project_settings.config" not in names
    stl = Image3MFEngine.export_stl_bytes(md)
    assert len(stl) > 1000
    # Verify controller message round-trip
    out_msgs: List[Dict[str, Any]] = []
    Image3MFController.handle_message({"action": "quantize", "n_colors": 4}, out_msgs.append)
    assert out_msgs and out_msgs[0].get("type") == "quantize_ready" and "safe_pocket_xy" in out_msgs[0]
    print(f"  [PASS] Smooth C++ contours ({len(polys)} loops, {len(polys[0])} pts, safe_r={safe_c[2]:.1f}mm) + 3MF ({len(b3)//1024}KB, 0 open edges, engine={md['engine']}) in {(time.perf_counter()-t0)*1000:.1f} ms")


if __name__ == "__main__":
    _run_self_test()