"""Chessboard localisation and perspective correction with OpenCV.

Pipeline
--------
1. ``find_board_corners``: edge / threshold maps -> contours -> the largest
   convex quadrilateral is taken as the board outline.
2. ``warp_board``: a homography maps those four corners to a square image.
3. ``refine_grid``: the board outline found in step 1 may include a wooden
   frame. Gradient projection profiles of the warped image are searched for
   the 9 equally spaced grid lines of the playing area; the corners are
   tightened to those lines and the board is warped again.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return the 4 points ordered top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    ordered = np.array([tl, tr, br, bl], dtype=np.float32)
    if len({tuple(p) for p in ordered}) < 4:
        # Degenerate case (e.g. a board rotated ~45 deg): fall back to angle sort.
        c = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        ordered = pts[np.argsort(ang)]  # starts roughly at the left, goes clockwise
        start = np.argmin(ordered.sum(axis=1))
        ordered = np.roll(ordered, -start, axis=0)
    return ordered


def _edge_maps(gray: np.ndarray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(blur))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    canny = cv2.Canny(blur, lo, max(hi, lo + 30))
    kernel = np.ones((3, 3), np.uint8)
    yield cv2.dilate(canny, kernel, iterations=2)
    yield cv2.Canny(blur, 30, 100)
    thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 5)
    yield cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield otsu
    yield 255 - otsu


def _quad_score(quad: np.ndarray, img_area: float) -> float:
    area = cv2.contourArea(quad)
    if area < 0.08 * img_area:
        return -1.0
    q = order_corners(quad)
    sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    if min(sides) < 1:
        return -1.0
    ratio = min(sides) / max(sides)
    if ratio < 0.35:  # too elongated to be a (tilted) chessboard
        return -1.0
    return area * (0.5 + 0.5 * ratio)


def _line_intersection(p1, p2, p3, p4):
    d = (p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0])
    if abs(d) < 1e-9:
        return None
    a = p1[0] * p2[1] - p1[1] * p2[0]
    b = p3[0] * p4[1] - p3[1] * p4[0]
    return np.array([(a * (p3[0] - p4[0]) - (p1[0] - p2[0]) * b) / d,
                     (a * (p3[1] - p4[1]) - (p1[1] - p2[1]) * b) / d], np.float32)


def quad_from_longest_sides(hull: np.ndarray) -> Optional[np.ndarray]:
    """Quadrilateral from the 4 longest sides of a simplified convex hull.

    Robust to a clipped corner (it becomes a short extra side whose
    neighbours are extended until they meet) and to short protrusions.
    """
    peri = cv2.arcLength(hull, True)
    poly = cv2.approxPolyDP(hull, 0.006 * peri, True).reshape(-1, 2).astype(np.float32)
    n = len(poly)
    if n < 4:
        return None
    lengths = [np.linalg.norm(poly[(i + 1) % n] - poly[i]) for i in range(n)]
    keep = sorted(sorted(range(n), key=lambda i: -lengths[i])[:4])
    sides = [(poly[i], poly[(i + 1) % n]) for i in keep]
    pts = []
    for j in range(4):
        a, b = sides[j], sides[(j + 1) % 4]
        p = _line_intersection(a[0], a[1], b[0], b[1])
        if p is None:
            return None
        pts.append(p)
    quad = np.array(pts, np.float32)
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return None
    return quad


def _candidate_quads(gray: np.ndarray):
    """Yield convex quadrilaterals that may outline the board."""
    img_area = float(gray.shape[0] * gray.shape[1])
    maps = list(_edge_maps(gray))
    # Texture blob: a chessboard is a dense patch of edges. Closing fills the
    # squares, opening deletes thin clutter (lines, cables) touching the board.
    k = max(9, int(min(gray.shape) / 22)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 20, 60)
    blob = cv2.morphologyEx(cv2.dilate(edges, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, kernel)
    blob = cv2.morphologyEx(blob, cv2.MORPH_OPEN, kernel)
    maps.insert(0, blob)
    for edges in maps:
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
        for cnt in contours:
            if cv2.contourArea(cnt) < 0.05 * img_area:
                continue
            hull = cv2.convexHull(cnt)
            q = quad_from_longest_sides(hull)
            if q is not None and _quad_score(q, img_area) > 0:
                h_, w_ = gray.shape
                if q[:, 0].min() > -0.1 * w_ and q[:, 0].max() < 1.1 * w_ and                         q[:, 1].min() > -0.1 * h_ and q[:, 1].max() < 1.1 * h_:
                    yield q
            for src in (hull, cnt):
                peri = cv2.arcLength(src, True)
                for eps in (0.01, 0.02, 0.035, 0.05):
                    approx = cv2.approxPolyDP(src, eps * peri, True)
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        x, y, bw, bh = cv2.boundingRect(approx)
                        if bw * bh > 0.98 * img_area:
                            break
                        q = approx.reshape(4, 2).astype(np.float32)
                        if _quad_score(q, img_area) > 0:
                            yield q
                        break


def _dedupe(quads, tol: float):
    kept = []
    for q in quads:
        oq = order_corners(q)
        if all(np.abs(oq - k).max() > tol for k in kept):
            kept.append(oq)
    return kept


def checker_consistency(warped: np.ndarray) -> float:
    """How well the 64 cells alternate light/dark like a chessboard (0..1).

    Each cell's colour is read from its four corner patches (pieces usually
    sit in the middle). 1.0 means every cell is on the expected side of the
    light/dark threshold; 0.0 means no better than chance.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    size = gray.shape[0]
    c = size / 8.0
    p = max(1, int(c * 0.2))
    vals = np.empty((8, 8), np.float32)
    for r in range(8):
        for col in range(8):
            y0, x0, y1, x1 = int(r * c), int(col * c), int((r + 1) * c), int((col + 1) * c)
            patches = [gray[y0:y0 + p, x0:x0 + p], gray[y0:y0 + p, x1 - p:x1],
                       gray[y1 - p:y1, x0:x0 + p], gray[y1 - p:y1, x1 - p:x1]]
            vals[r, col] = np.median(np.concatenate([q.ravel() for q in patches]))
    parity = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(bool)
    thr = (np.median(vals[parity]) + np.median(vals[~parity])) / 2
    agree = float(((vals > thr) == parity).mean())
    agree = max(agree, 1 - agree)
    contrast = abs(float(np.median(vals[parity]) - np.median(vals[~parity])))
    if contrast < 12:
        return 0.0
    return (agree - 0.5) * 2


def grid_fit(image: np.ndarray, corners: np.ndarray, size: int = 320, margin: float = 0.1):
    """Warp a candidate (plus a margin around it) and fit the 8x8 grid.

    The margin lets the fitted grid grow beyond a candidate that clipped the
    board, as well as shrink inside one that included a frame.
    Returns (score, refined_corners).
    """
    m = margin * size
    src = order_corners(corners)
    dst = np.array([[m, m], [size - 1 - m, m], [size - 1 - m, size - 1 - m], [m, size - 1 - m]],
                   dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, H, (size, size), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT)
    (x0, y0, x1, y1), score = _fit_grid(warped, outer=True)
    inner = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    pts = cv2.perspectiveTransform(inner.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(4, 2)
    refined = order_corners(pts)
    rw, _ = warp_board(image, refined, 256)
    return score * checker_consistency(rw) ** 2, refined


def _crossing_score(gray: np.ndarray, H_inv: np.ndarray) -> float:
    """Evidence that the 8x8 unit grid mapped by ``H_inv`` sits on a chessboard (0..1).

    At each of the 49 inner grid crossings two dark and two light squares meet
    in an X. The four squares are sampled next to the crossing, and the signed
    contrast must alternate with the checker pattern. A grid that has slipped
    by one square puts 7 crossings on the printed border, where there is no X.
    Averaged with the same test on all 64 squares (see `_neighbour_score`), so
    the outer ring of squares counts too.
    """
    i, j = np.meshgrid(np.arange(1, 8), np.arange(1, 8))
    base = np.stack([i.ravel(), j.ravel()], 1).astype(np.float32)
    d = 0.22
    offs = np.array([[-d, -d], [d, d], [d, -d], [-d, d]], np.float32)
    pts = cv2.perspectiveTransform((base[:, None] + offs[None]).reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    h, w = gray.shape
    inside = (pts[:, 0] >= 0) & (pts[:, 1] >= 0) & (pts[:, 0] <= w - 1) & (pts[:, 1] <= h - 1)
    xy = np.clip(np.rint(pts), 0, [w - 1, h - 1]).astype(int)
    v = gray[xy[:, 1], xy[:, 0]].astype(np.float32).reshape(-1, 4)
    # The darker square of the light pair must still beat the lighter one of the dark pair.
    lo1, hi1 = v[:, :2].min(1), v[:, :2].max(1)
    lo2, hi2 = v[:, 2:].min(1), v[:, 2:].max(1)
    sign = np.where(lo1 - hi2 > 8, 1.0, np.where(lo2 - hi1 > 8, -1.0, 0.0))
    sign[~inside.reshape(-1, 4).all(1)] = 0.0
    parity = np.where(base.sum(1) % 2 == 0, 1.0, -1.0)
    return (float(abs((sign * parity).mean())) + _neighbour_score(gray, H_inv)) / 2


def _neighbour_score(gray: np.ndarray, H_inv: np.ndarray) -> float:
    """Share of the 112 side-by-side square pairs that differ as a chessboard's do (0..1).

    Only neighbours are compared, so glare or shadow across the board is harmless.
    """
    off = np.array([[0.15, 0.15], [0.85, 0.15], [0.15, 0.85], [0.85, 0.85], [0.5, 0.85]], np.float32)
    c, r = np.meshgrid(np.arange(8), np.arange(8))
    cells = np.stack([c.ravel(), r.ravel()], 1).astype(np.float32)
    pts = cv2.perspectiveTransform((cells[:, None] + off[None]).reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    h, w = gray.shape
    inside = (pts[:, 0] >= 0) & (pts[:, 1] >= 0) & (pts[:, 0] <= w - 1) & (pts[:, 1] <= h - 1)
    xy = np.clip(np.rint(pts), 0, [w - 1, h - 1]).astype(int)
    v = np.median(gray[xy[:, 1], xy[:, 0]].astype(np.float32).reshape(64, -1), axis=1).reshape(8, 8)
    v[~inside.reshape(64, -1).all(1).reshape(8, 8)] = np.nan
    v = v * np.where((c + r) % 2 == 0, 1.0, -1.0)  # neighbours now add up to their difference
    pairs = np.concatenate([(v[:, 1:] + v[:, :-1]).ravel(), (v[1:] + v[:-1]).ravel()])
    votes = np.where(np.isnan(pairs) | (np.abs(pairs) < 8), 0.0, np.sign(pairs))
    return float(abs(votes.mean()))


def _unit_to_image(corners: np.ndarray) -> np.ndarray:
    unit = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)
    return cv2.getPerspectiveTransform(unit, np.asarray(corners, np.float32))


def _snap_to_crossings(gray: np.ndarray, H_inv: np.ndarray) -> np.ndarray:
    """Re-fit the grid homography to the exact square crossings (sub-pixel, RANSAC)."""
    i, j = np.meshgrid(np.arange(1, 8), np.arange(1, 8))
    base = np.stack([i.ravel(), j.ravel()], 1).astype(np.float32)
    pts = cv2.perspectiveTransform(base.reshape(-1, 1, 2), H_inv)
    grid = pts.reshape(7, 7, 2)
    cell = min(np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
               np.linalg.norm(np.diff(grid, axis=1), axis=2).min())
    h, w = gray.shape
    win = int(max(2, min(12, cell * 0.22)))
    p = pts.reshape(-1, 2)
    ok = ((p > win + 2) & (p < np.array([w, h]) - win - 3)).all(1)
    if cell < 8 or ok.sum() < 16:
        return H_inv
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.02)
    sub = cv2.cornerSubPix(gray, pts[ok].astype(np.float32).copy(), (win, win), (-1, -1), crit)
    H, mask = cv2.findHomography(base[ok].reshape(-1, 1, 2), sub, cv2.RANSAC, max(1.0, 0.04 * cell))
    if H is None or int(mask.sum()) < 14:
        return H_inv
    return H


def align_grid(gray: np.ndarray, corners: np.ndarray) -> Tuple[float, np.ndarray]:
    """Correct a grid that slipped by a square or two, then sharpen it.

    Returns (crossing score, corners).
    """
    H_inv = _unit_to_image(order_corners(corners))
    best = (_crossing_score(gray, H_inv), H_inv)
    for _ in range(3):
        start = best[0]
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                T = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)
                H = best[1] @ T
                if _crossing_score(gray, H) > max(0.2, 0.6 * best[0]):
                    H = _snap_to_crossings(gray, H)
                s = _crossing_score(gray, H)
                if s > best[0] + 1e-6:
                    best = (s, H)
        if best[0] <= start:
            break
    for _ in range(2):  # sharpen: same squares, exact positions
        H = _snap_to_crossings(gray, best[1])
        s = _crossing_score(gray, H)
        if s >= best[0] - 0.05:
            best = (max(s, best[0]), H)
    unit = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32).reshape(-1, 1, 2)
    return best[0], cv2.perspectiveTransform(unit, best[1]).reshape(4, 2).astype(np.float32)


def find_crossings(gray: np.ndarray, max_points: int = 160) -> Tuple[np.ndarray, np.ndarray]:
    """Points where two dark and two light squares meet (N x 2, strongest first).

    Also returns the light/dark pattern around each point as N x 16 values of +-1.

    Saddle points of the brightness are kept if a small circle around them
    reads dark-light-dark-light with opposite sides alike.
    """
    g = cv2.GaussianBlur(gray, (0, 0), 1.6).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    gxx, gxy = cv2.Sobel(gx, cv2.CV_32F, 1, 0), cv2.Sobel(gx, cv2.CV_32F, 0, 1)
    gyy = cv2.Sobel(gy, cv2.CV_32F, 0, 1)
    saddle = np.maximum(gxy * gxy - gxx * gyy, 0)
    peak = (saddle >= cv2.dilate(saddle, np.ones((9, 9), np.uint8))) & (saddle > 0.004 * saddle.max())
    r = 7
    peak[:r + 1], peak[-r - 1:], peak[:, :r + 1], peak[:, -r - 1:] = False, False, False, False
    ys, xs = np.nonzero(peak)
    if not len(xs):
        return np.empty((0, 2), np.float32), np.empty((0, 16), np.float32)
    order = np.argsort(-saddle[ys, xs])[:1500]
    xs, ys = xs[order], ys[order]
    a = np.arange(16) * np.pi / 8
    ring = g[np.rint(ys[:, None] + r * np.sin(a)).astype(int), np.rint(xs[:, None] + r * np.cos(a)).astype(int)]
    lo, hi = ring.min(1, keepdims=True), ring.max(1, keepdims=True)
    bright = ring > (lo + hi) / 2
    changes = (bright != np.roll(bright, 1, axis=1)).sum(1)
    symmetric = (bright == np.roll(bright, 8, axis=1)).mean(1)
    ok = (changes == 4) & (symmetric >= 0.7) & ((hi - lo).ravel() > 18)
    pattern = np.where(bright, 1.0, -1.0).astype(np.float32)
    return np.stack([xs[ok], ys[ok]], 1).astype(np.float32)[:max_points], pattern[ok][:max_points]


def _grow_lattice(pts: np.ndarray, alike: np.ndarray, seed: dict) -> Tuple[dict, Optional[np.ndarray]]:
    """Extend a seed {(i, j): point index} to neighbouring crossings, refitting as it grows.

    ``alike[p, q]`` > 0 if two crossings have the same light/dark pattern. On a
    chessboard the pattern flips at every step along a grid line.
    """
    nodes, H = dict(seed), None
    root = seed[(0, 0)]
    for _ in range(12):
        src = np.array(list(nodes), np.float32)
        H, _ = cv2.findHomography(src.reshape(-1, 1, 2), pts[list(nodes.values())].reshape(-1, 1, 2), 0)
        if H is None:
            return nodes, None
        i0, j0 = src.min(0).astype(int) - 1
        i1, j1 = src.max(0).astype(int) + 1
        want = np.array([(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)], np.float32)
        pred = cv2.perspectiveTransform(want.reshape(-1, 1, 2), H).reshape(-1, 2)
        step = np.minimum(
            np.linalg.norm(cv2.perspectiveTransform((want + [1, 0]).astype(np.float32).reshape(-1, 1, 2), H).reshape(-1, 2) - pred, axis=1),
            np.linalg.norm(cv2.perspectiveTransform((want + [0, 1]).astype(np.float32).reshape(-1, 1, 2), H).reshape(-1, 2) - pred, axis=1))
        dist = np.linalg.norm(pts[None] - pred[:, None], axis=2)
        flip = np.where(want.sum(1).astype(int) % 2 == 0, 1.0, -1.0)
        dist[flip[:, None] * alike[root][None] <= 0] = np.inf
        near = dist.argmin(1)
        new = {}
        for k, (i, j) in enumerate(want.astype(int)):
            if dist[k, near[k]] < 0.2 * step[k] and near[k] not in new.values():
                new[(int(i), int(j))] = int(near[k])
        if len(new) < 4 or new == nodes:
            break
        nodes = new
    return nodes, H


def board_from_crossings(gray: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
    """Find the board from its inner square crossings alone; no outline needed.

    Returns (score, corners), where the score is comparable to `align_grid`'s.
    """
    pts, pattern = find_crossings(gray)
    if len(pts) < 12:
        return 0.0, None
    d = np.linalg.norm(pts[None] - pts[:, None], axis=2)
    np.fill_diagonal(d, np.inf)
    alike = pattern @ pattern.T
    best_nodes, best_H = {}, None
    for p in range(min(len(pts), 60)):
        nb = [q for q in np.argsort(d[p])[:14] if alike[p, q] < 0][:6]
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                u, v = pts[nb[a]] - pts[p], pts[nb[b]] - pts[p]
                lu, lv = np.linalg.norm(u), np.linalg.norm(v)
                if abs(u[0] * v[1] - u[1] * v[0]) < 0.35 * lu * lv or max(lu, lv) > 3 * min(lu, lv):
                    continue
                q = pts[p] + u + v
                k = int(np.argmin(np.linalg.norm(pts - q, axis=1)))
                if np.linalg.norm(pts[k] - q) > 0.25 * min(lu, lv) or k in (p, nb[a], nb[b]) or alike[p, k] <= 0:
                    continue
                nodes, H = _grow_lattice(pts, alike, {(0, 0): p, (1, 0): int(nb[a]), (0, 1): int(nb[b]), (1, 1): k})
                if H is not None and len(nodes) > len(best_nodes):
                    best_nodes, best_H = nodes, H
        if len(best_nodes) >= 40:
            break
    if best_H is None or len(best_nodes) < 12:
        return 0.0, None
    # Slide the 7x7 window of crossings over the lattice; the true board has an X at each.
    ij = np.array(list(best_nodes))
    best = (-1.0, None)
    for i0 in range(ij[:, 0].min() - 3, ij[:, 0].max() + 1):
        for j0 in range(ij[:, 1].min() - 3, ij[:, 1].max() + 1):
            H = best_H @ np.array([[1, 0, i0 - 1], [0, 1, j0 - 1], [0, 0, 1]], np.float64)
            s = _crossing_score(gray, H)
            if s > best[0]:
                best = (s, H)
    unit = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32).reshape(-1, 1, 2)
    return align_grid(gray, cv2.perspectiveTransform(unit, best[1]).reshape(4, 2))


def find_board_corners(image: np.ndarray, max_dim: int = 900, refine: bool = True) -> Optional[np.ndarray]:
    """Locate the 8x8 playing area. Returns 4x2 float32 corners (TL,TR,BR,BL) or None.

    Every candidate quadrilateral is warped to a square and scored by how well
    its gradient profile matches 7 equally spaced inner grid lines per axis;
    the best-scoring candidate (tightened to its fitted grid) wins.
    """
    h, w = image.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    small = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    cands = _dedupe(_candidate_quads(gray), tol=0.01 * max(gray.shape))
    cross, corners = board_from_crossings(gray) if refine else (0.0, None)
    if cross >= 0.6:
        return order_corners(corners / scale)
    if not cands:
        return order_corners(corners / scale) if cross >= 0.35 else None
    best, best_score = None, -1.0
    ranked = []
    for q in cands[:25]:
        if refine:
            score, refined = grid_fit(small, q)
            # Second pass from the refined corners sharpens the fit.
            for _ in range(2):
                score2, refined2 = grid_fit(small, refined)
                if score2 < score:
                    break
                score, refined = score2, refined2
        else:
            score, refined = _quad_score(q, gray.size), q
        ranked.append((score, refined))
        if score > best_score:
            best, best_score = refined, score
    if refine:
        # Edges alone can lock onto a printed border, one square off. Check the
        # leading candidates against the 49 square crossings and realign them.
        ranked.sort(key=lambda t: -t[0])
        aligned = [align_grid(gray, r) for _, r in ranked[:6]] + [(cross, corners)]
        cross, corners = max(aligned, key=lambda t: t[0])
        if cross >= 0.35:
            best = corners
    return order_corners(best / scale)


def warp_board(image: np.ndarray, corners: np.ndarray, size: int = 640) -> Tuple[np.ndarray, np.ndarray]:
    """Perspective-correct the board to a ``size`` x ``size`` top-down image."""
    src = order_corners(corners)
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, H, (size, size), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, H


def _best_grid(profile: np.ndarray, size: int, outer: bool = False) -> Tuple[float, float, float]:
    """Search (start, spacing) maximising the mean profile on the 7 inner grid lines.

    With ``outer`` the two board edges count as lines too (9 lines), which
    stops the grid sliding by one square when the image has a margin.
    Exhaustive over spacing (0.5 px steps) and start (1 px steps), vectorised
    per spacing. Score is normalised by the profile mean, so it is comparable
    between candidates.
    """
    n = len(profile)
    padded = np.pad(profile, 2, mode="edge")
    smooth = np.max(np.stack([padded[i:i + n] for i in range(5)]), axis=0)  # +-2 px tolerance
    norm = float(profile.mean()) + 1e-6
    best = (0.0, size / 8.0, -1.0)
    k = np.arange(0, 9) if outer else np.arange(1, 8)
    for spacing in np.arange(size / 8.0 * 0.55, size / 8.0 + 0.01, 0.5):
        starts = np.arange(0, size - 8 * spacing + 0.01, 1.0)
        if len(starts) == 0:
            continue
        idx = np.clip(np.rint(starts[:, None] + spacing * k[None, :]).astype(int), 0, n - 1)
        vals = smooth[idx]
        # Mean, penalised by the weakest line, so one strong edge can't fake a grid.
        scores = (vals.mean(axis=1) + vals.min(axis=1)) / (2 * norm)
        i = int(np.argmax(scores))
        if scores[i] > best[2]:
            best = (float(starts[i]), float(spacing), float(scores[i]))
    return best


def _fit_grid(warped: np.ndarray, outer: bool = False):
    size = warped.shape[0]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # A high percentile across the perpendicular axis: robust to pieces covering
    # part of a line, yet the board's outer edge (contrasting on roughly half
    # its length) still registers.
    col_profile = np.percentile(gx, 60, axis=0)
    row_profile = np.percentile(gy, 60, axis=1)
    sx, px, scx = _best_grid(col_profile, size, outer)
    sy, py, scy = _best_grid(row_profile, size, outer)
    return (sx, sy, sx + 8 * px, sy + 8 * py), min(scx, scy)


def refine_grid(warped: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (x0, y0, x1, y1) of the 8x8 playing area inside a warped board image."""
    return _fit_grid(warped)[0]


def detect_and_warp(image: np.ndarray, size: int = 640, corners: Optional[np.ndarray] = None,
                    refine: bool = True):
    """Full board localisation. Returns (warped, corners) or (None, None).

    If ``corners`` is given (manual override) they are used as-is.
    """
    if corners is None:
        corners = find_board_corners(image, refine=refine)
        if corners is None:
            return None, None
    corners = order_corners(corners)
    warped, _ = warp_board(image, corners, size)
    return warped, corners


def light_square_parity(warped: np.ndarray) -> Optional[bool]:
    """True if the bottom-right cell of the warped image is a light square.

    Uses the median brightness of each cell (robust to pieces) and compares
    the two colour classes of the checkerboard.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    size = gray.shape[0]
    c = size / 8.0
    even, odd = [], []
    m = int(c * 0.15)
    for r in range(8):
        for col in range(8):
            cell = gray[int(r * c) + m:int((r + 1) * c) - m, int(col * c) + m:int((col + 1) * c) - m]
            (even if (r + col) % 2 == 0 else odd).append(float(np.median(cell)))
    e, o = float(np.median(even)), float(np.median(odd))
    if abs(e - o) < 8:  # not enough contrast to decide
        return None
    return e > o  # cell (7,7) has even parity
