"""Kontur noktalarini CAD primitiflerine indirger (temiz, sade cikti).

Amac: nokta-yigini polyline yerine gercek CAD varliklari uretmek:
- Duz kenarlar  -> tek LINE (aci + uzunluk)
- Yuvarlaklar   -> ARC / CIRCLE
- Oval          -> ELLIPSE
- Digerleri     -> SPLINE (serbest egri, temiz)

Butun hesaplar mm-uzayinda yapilir; tolerans mm cinsindendir (kullaniciya anlamli).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


# ----------------------------------------------------------------- primitifler
@dataclass
class Line:
    p1: tuple[float, float]
    p2: tuple[float, float]


@dataclass
class Arc:
    center: tuple[float, float]
    radius: float
    start_angle: float  # derece
    end_angle: float    # derece; fark işaretli yönü taşır (+CCW / -CW)


@dataclass
class Circle:
    center: tuple[float, float]
    radius: float


@dataclass
class Ellipse:
    center: tuple[float, float]
    major_axis: tuple[float, float]  # merkezden buyuk-eksen ucuna vektor (yari-buyuk)
    ratio: float                     # yari-kucuk / yari-buyuk
    start_param: float = 0.0
    end_param: float = 2 * math.pi


@dataclass
class Spline:
    points: np.ndarray  # Nx2


@dataclass
class CubicBezier:
    p0: tuple[float, float]
    p1: tuple[float, float]
    p2: tuple[float, float]
    p3: tuple[float, float]


Primitive = Line | Arc | Circle | Ellipse | Spline | CubicBezier


def _primitive_ends(primitive: Primitive):
    if isinstance(primitive, Line):
        return np.asarray(primitive.p1, float), np.asarray(primitive.p2, float)
    if isinstance(primitive, CubicBezier):
        return np.asarray(primitive.p0, float), np.asarray(primitive.p3, float)
    if isinstance(primitive, Spline) and len(primitive.points) >= 2:
        return (np.asarray(primitive.points[0], float),
                np.asarray(primitive.points[-1], float))
    if isinstance(primitive, Arc):
        angles = np.radians([primitive.start_angle, primitive.end_angle])
        points = np.column_stack([
            primitive.center[0] + primitive.radius*np.cos(angles),
            primitive.center[1] + primitive.radius*np.sin(angles)])
        return points[0], points[1]
    return None


def close_primitive_chain(
    primitives: list[Primitive], max_gap: float = float("inf")
) -> list[Primitive]:
    """Sıralı CAD elemanlarını mikro LINE köprüleriyle kesin kapalı yapar.

    Birbirinden bağımsız daire uydurmaları aynı kaynak düğüm çevresinde
    toleransın iki katına kadar farklı uç verebilir. Bu boşluğu gizlemek yerine
    ölçülen kısa bir doğruyla kapatmak lazer/CAM için C0 sürekliliği garanti eder.
    Beklenmedik büyük bir boşlukta boş liste dönerek adayın reddedilmesini sağlar.
    """
    if len(primitives) <= 1:
        return list(primitives)
    if any(isinstance(item, (Circle, Ellipse)) for item in primitives):
        return list(primitives)
    output: list[Primitive] = []
    for index, current in enumerate(primitives):
        output.append(current)
        next_item = primitives[(index+1) % len(primitives)]
        ends, next_ends = _primitive_ends(current), _primitive_ends(next_item)
        if ends is None or next_ends is None:
            continue
        gap = float(np.linalg.norm(ends[1]-next_ends[0]))
        if gap > max_gap:
            return []
        if gap > 1e-7:
            output.append(Line(tuple(map(float, ends[1])),
                               tuple(map(float, next_ends[0]))))
    return output


# ----------------------------------------------------------------- yardimcilar
def _fit_circle_kasa(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Kasa (cebirsel en-kucuk-kareler) daire uydurma.

    Returns: (cx, cy, r, maks_artik). Dogrusal/dejenere durumda r cok buyuk olur.
    """
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([x, y, np.ones(len(x))])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx = sol[0] / 2.0
    cy = sol[1] / 2.0
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return cx, cy, float("inf"), float("inf")
    r = math.sqrt(r2)
    resid = np.abs(np.hypot(x - cx, y - cy) - r)
    return cx, cy, r, float(resid.max())


def _line_residual(pts: np.ndarray) -> float:
    """Uc noktalardan gecen dogruya en buyuk dik uzaklik."""
    p0 = pts[0]
    p1 = pts[-1]
    d = p1 - p0
    L = math.hypot(d[0], d[1])
    if L < 1e-9:
        return float(np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1]).max())
    n = np.array([-d[1], d[0]]) / L
    dist = np.abs((pts - p0) @ n)
    return float(dist.max())


def _angle_span(pts: np.ndarray, cx: float, cy: float) -> float:
    """Nokta dizisinin merkez etrafinda taradigi toplam aci (derece, isaretli mutlak)."""
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    d = np.diff(ang)
    d = (d + np.pi) % (2 * np.pi) - np.pi  # [-pi,pi] sar
    return abs(math.degrees(d.sum()))


def _covers_full_circle(pts: np.ndarray, cx: float, cy: float, max_gap_deg=40.0) -> bool:
    """Noktalar merkez etrafinda ~360 kapsiyor mu (bosluk yok)."""
    ang = np.sort(np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)))
    gaps = np.diff(ang)
    wrap = 360.0 - (ang[-1] - ang[0])
    max_gap = max(gaps.max() if len(gaps) else 0.0, wrap)
    return max_gap < max_gap_deg


def _ellipse_residual(pts: np.ndarray, ellipse) -> float:
    """Noktalarin elipse yaklasik geometrik uzakligi (maks)."""
    (ex, ey), (w, h), angle = ellipse
    a = max(w, h) / 2.0
    b = min(w, h) / 2.0
    if a < 1e-9 or b < 1e-9:
        return float("inf")
    th = math.radians(angle if w >= h else angle + 90.0)
    c, s = math.cos(-th), math.sin(-th)
    dx = pts[:, 0] - ex
    dy = pts[:, 1] - ey
    xr = dx * c - dy * s
    yr = dx * s + dy * c
    nr = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)  # ~1 elips uzerinde
    return float((np.abs(nr - 1.0) * b).max())


def _covers_full_ellipse(pts: np.ndarray, ellipse, max_gap_deg: float = 65.0) -> bool:
    """Kısmi kavisleri veya birkaç gürültü noktasını tam elips sanmayı önler."""
    (cx, cy), (w, h), angle = ellipse
    if min(w, h) <= 1e-9:
        return False
    centered = pts - np.array([cx, cy])
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    x = centered[:, 0]*c + centered[:, 1]*s
    y = -centered[:, 0]*s + centered[:, 1]*c
    angles = np.mod(np.degrees(np.arctan2(y/(h/2), x/(w/2))), 360.0)
    ordered = np.sort(angles)
    gaps = np.diff(np.r_[ordered, ordered[0]+360.0])
    bbox = np.ptp(pts, axis=0)
    plausible = max(w, h) <= max(float(np.hypot(*bbox))*1.5, 1e-6)
    return plausible and float(gaps.max()) <= max_gap_deg


def _rotate_start(pts: np.ndarray, tol: float) -> np.ndarray:
    """Konturu en uzun DUZ kenarin ORTASINDAN baslat.

    Boylece seam (baslangic/bitis eki) bir duz kenara duser; kose YAYLARI
    ortadan bolunmez (yumusak kosede bolunmus yay -> kucuk cizgi parcaciklari
    sorununu engeller). Bolunuen duz kenar iki esdogrusal parca olur, wrap
    birlestirme ile tekrar tek cizgiye iner.
    """
    if len(pts) < 4:
        return pts
    approx = cv2.approxPolyDP(pts.astype(np.float32), max(tol, 0.5), True).reshape(-1, 2)
    if len(approx) < 2:
        return pts
    best_mid = None
    best_len = -1.0
    for k in range(len(approx)):
        a = approx[k]
        b = approx[(k + 1) % len(approx)]
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L > best_len:
            best_len = L
            best_mid = (a + b) / 2.0
    if best_mid is None:
        return pts
    i = int(np.argmin(np.hypot(pts[:, 0] - best_mid[0], pts[:, 1] - best_mid[1])))
    return np.roll(pts, -i, axis=0)


# ----------------------------------------------------------------- ana motor
def fit_contour(
    points: np.ndarray,
    tol: float = 0.3,
    angle_tol: float = 8.0,
    min_arc_angle: float = 15.0,
    min_arc_radius: float = 2.0,
) -> list[Primitive]:
    """Tek konturu primitif listesine indirge.

    Args:
        points: Nx2 mm koordinat (kapali kontur).
        tol: uydurma toleransi (mm) — maks sapma bu esigin altinda olmali.
        angle_tol: esdogrusal cizgi birlestirme aci esigi (derece).
        min_arc_angle: bir yayin kabul edilmesi icin min taradigi aci (derece).
        min_arc_radius: yaricapi bundan kucuk yaylar KOSE sayilir (mm), cizgiye duser.
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n < 3:
        return [Spline(pts)] if n >= 2 else []

    # 1) tum-kontur DAIRE
    cx, cy, r, res = _fit_circle_kasa(pts)
    if res < tol and r < 1e6 and _covers_full_circle(pts, cx, cy):
        return [Circle((cx, cy), r)]

    # 2) tum-kontur ELIPS
    if n >= 5:
        try:
            ell = cv2.fitEllipse(pts.astype(np.float32))
            (ex, ey), (w, h), angle = ell
            ratio = min(w, h) / max(w, h) if max(w, h) > 0 else 1.0
            if (_ellipse_residual(pts, ell) < tol and ratio < 0.92
                    and _covers_full_ellipse(pts, ell)):
                a = max(w, h) / 2.0
                th = math.radians(angle if w >= h else angle + 90.0)
                major = (a * math.cos(th), a * math.sin(th))
                return [Ellipse((ex, ey), major, min(w, h) / max(w, h))]
        except cv2.error:
            pass

    # 3) cizgi / yay / serbest ayristirma
    pts = _rotate_start(pts, tol)
    ring = np.vstack([pts, pts[0]])  # halkayi kapat: son segment tam baslangicta biter
    prims = _segment_lines_arcs(ring, tol, min_arc_angle, min_arc_radius)
    prims = _merge_collinear(prims, angle_tol)
    prims = _absorb_tangent_lines(prims, tol)
    prims = _snap_line_corners(prims, tol)
    if len(prims) > 16:
        v1 = pts - np.roll(pts, 3, axis=0)
        v2 = np.roll(pts, -3, axis=0) - pts
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
        cosine = np.divide(np.sum(v1*v2, axis=1), denom,
                           out=np.ones(len(pts)), where=denom > 1e-9)
        sharp = int(np.count_nonzero(cosine < math.cos(math.radians(50))))
        if sharp < 8:
            from .curve_fitting import fit as fit_beziers
            curves = fit_beziers(np.vstack([pts, pts[0]]), max(tol, 0.05))
            if curves and len(curves) < len(prims):
                return [CubicBezier(c.p0, c.p1, c.p2, c.p3) for c in curves]
    return prims


def _absorb_tangent_lines(prims: list[Primitive], tol: float) -> list[Primitive]:
    """Bir yaya TEGET, her iki ucu da yay cemberinde olan kisa cizgileri yaya kat.

    Greedy line/arc, yayin teget baslangicini kisa cizgi olarak koparir. Iki ucu
    da yay cemberinde (~tol) olan cizgi = yayin parcasi -> cizgiyi sil, yayi uzat.
    Uzun teget kenarlarin UZAK ucu cemberde olmadigi icin dokunulmaz.
    """
    if len(prims) < 2:
        return prims
    # tegetin uydurma hatasi tol'u asabilir; ayirt edici ucurum buyuk oldugu icin
    # (kisa teget ~1-2mm, uzun kenarin uzak ucu on-larca mm) genis esik guvenli.
    tol2 = max(4.0 * tol, 2.0)

    def on_circle(pt, arc):
        cx, cy = arc.center
        return abs(math.hypot(pt[0] - cx, pt[1] - cy) - arc.radius) < tol2

    changed = True
    while changed and len(prims) >= 2:
        changed = False
        m = len(prims)
        for k in range(m):
            L = prims[k]
            if not isinstance(L, Line):
                continue
            for nb in (k - 1, k + 1):
                A = prims[nb % m]
                if not isinstance(A, Arc):
                    continue
                if not (on_circle(L.p1, A) and on_circle(L.p2, A)):
                    continue
                cx, cy = A.center
                ps = (cx + A.radius * math.cos(math.radians(A.start_angle)),
                      cy + A.radius * math.sin(math.radians(A.start_angle)))
                pe = (cx + A.radius * math.cos(math.radians(A.end_angle)),
                      cy + A.radius * math.sin(math.radians(A.end_angle)))
                # cizginin yaya degen ucu hangisi, uzak ucu hangisi?
                d1s = math.hypot(L.p1[0] - ps[0], L.p1[1] - ps[1])
                d1e = math.hypot(L.p1[0] - pe[0], L.p1[1] - pe[1])
                d2s = math.hypot(L.p2[0] - ps[0], L.p2[1] - ps[1])
                d2e = math.hypot(L.p2[0] - pe[0], L.p2[1] - pe[1])
                # yaya en yakin (uc,uc) eslesmesini bul
                near_start = min(d1s, d2s) < min(d1e, d2e)
                far = L.p2 if (d1s < d2s if near_start else d1e < d2e) else L.p1
                ang = math.degrees(math.atan2(far[1] - cy, far[0] - cx))
                if near_start:
                    prims[nb % m] = Arc(A.center, A.radius, ang, A.end_angle)
                else:
                    prims[nb % m] = Arc(A.center, A.radius, A.start_angle, ang)
                prims.pop(k)
                changed = True
                break
            if changed:
                break
    return prims


def _make_arc(seg: np.ndarray, cx: float, cy: float, r: float) -> Arc:
    """Nokta sırasını koruyan işaretli ARC üret.

    DXF'in bağımsız ARC varlığı yalnız CCW olsa da iç modelin yolu CW olabilir.
    Yönü burada kaybetmek komşu Bézier/LINE elemanları arasında hayalet bağlantı
    çizgileri oluşturuyordu. DXF yazıcısı işareti bulge yönüne dönüştürür.
    """
    a0 = math.degrees(math.atan2(seg[0][1] - cy, seg[0][0] - cx))
    ang = np.arctan2(seg[:, 1] - cy, seg[:, 0] - cx)
    d = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
    signed_span = math.degrees(float(d.sum()))
    return Arc((cx, cy), r, a0, a0 + signed_span)


def _segment_lines_arcs(pts, tol, min_arc_angle, min_arc_radius=2.0) -> list[Primitive]:
    """Acgozlu: her noktadan en uzun cizgi VE en uzun yayi buyut, cok kapsayani sec."""
    n = len(pts)
    prims: list[Primitive] = []
    i = 0
    while i < n - 1:
        # --- cizgi buyut
        j_line = i + 1
        while j_line + 1 < n and _line_residual(pts[i : j_line + 2]) <= tol:
            j_line += 1
        line_span = j_line - i

        # --- yay buyut (en az 5 nokta)
        arc = None
        arc_end = i
        if n - i >= 5:
            j = i + 4
            while j < n:
                cxj, cyj, rj, resj = _fit_circle_kasa(pts[i : j + 1])
                if resj > tol or rj > 1e5:
                    break
                arc = (cxj, cyj, rj)
                arc_end = j
                j += 1
        arc_span = arc_end - i

        use_arc = False
        if arc is not None and arc_span > line_span:
            cxj, cyj, rj = arc
            span_degrees = _angle_span(pts[i : arc_end + 1], cxj, cyj)
            span_ok = span_degrees >= min_arc_angle
            # Toleranstan daha az kavislenen dev yarıçaplı "yay" aslında
            # ölçüsel olarak düz çizgidir; ARC yazmak CAD sınır kutusunu patlatır.
            half_angle = min(math.radians(span_degrees) / 2.0, math.pi)
            sagitta = rj * (1.0 - math.cos(half_angle))
            curvature_significant = sagitta > max(tol * 0.75, 0.01)
            # kucuk yaricapli "yay" aslinda keskin kose -> cizgiye birak
            if span_ok and curvature_significant and rj >= min_arc_radius:
                use_arc = True

        if use_arc:
            cxj, cyj, rj = arc
            prims.append(_make_arc(pts[i : arc_end + 1], cxj, cyj, rj))
            i = arc_end
        else:
            prims.append(Line(tuple(pts[i]), tuple(pts[j_line])))
            i = j_line

    return prims


def _merge_collinear(prims: list[Primitive], angle_tol: float) -> list[Primitive]:
    """Ardisik esdogrusal LINE'lari tek cizgiye birlestir (aci esigi)."""
    if not prims:
        return prims

    def line_dir(ln: Line):
        d = np.array(ln.p2) - np.array(ln.p1)
        return math.degrees(math.atan2(d[1], d[0]))

    out: list[Primitive] = [prims[0]]
    for p in prims[1:]:
        prev = out[-1]
        if isinstance(prev, Line) and isinstance(p, Line):
            diff = abs((line_dir(prev) - line_dir(p) + 180) % 360 - 180)
            if diff < angle_tol:
                out[-1] = Line(prev.p1, p.p2)  # uzat
                continue
        out.append(p)
    # wrap: son ile ilk esdogrusal cizgi ise birlestir
    if len(out) >= 2 and isinstance(out[0], Line) and isinstance(out[-1], Line):
        diff = abs((line_dir(out[-1]) - line_dir(out[0]) + 180) % 360 - 180)
        if diff < angle_tol:
            out[0] = Line(out[-1].p1, out[0].p2)
            out.pop()
    return out


def _snap_line_corners(prims: list[Primitive], tol: float) -> list[Primitive]:
    """Komşu doğruları matematiksel kesişimde birleştir; piksel bevelini kaldır."""
    if len(prims) < 2:
        return prims
    output = list(prims)
    limit = max(4.0*tol, 0.25)
    for i in range(len(output)):
        j = (i+1) % len(output)
        first, second = output[i], output[j]
        if not isinstance(first, Line) or not isinstance(second, Line):
            continue
        p = np.asarray(first.p1, float)
        r = np.asarray(first.p2, float)-p
        q = np.asarray(second.p1, float)
        s = np.asarray(second.p2, float)-q
        cross = r[0]*s[1]-r[1]*s[0]
        if abs(cross) < 1e-10:
            continue
        qp = q-p
        t = (qp[0]*s[1]-qp[1]*s[0])/cross
        intersection = p+t*r
        if (np.linalg.norm(intersection-np.asarray(first.p2)) <= limit and
                np.linalg.norm(intersection-np.asarray(second.p1)) <= limit):
            corner = tuple(map(float, intersection))
            output[i] = Line(first.p1, corner)
            output[j] = Line(corner, second.p2)
    return output


def sample_primitive(prim: Primitive, step: float = 1.0) -> np.ndarray:
    """Primitifi cizim/onizleme icin nokta dizisine ornekle (mm uzayi).

    step: yaklasik ornekleme adimi (mm).
    """
    if isinstance(prim, Line):
        return np.array([prim.p1, prim.p2])
    if isinstance(prim, Circle):
        n = max(24, int(2 * math.pi * prim.radius / step))
        t = np.linspace(0, 2 * math.pi, n)
        return np.column_stack([
            prim.center[0] + prim.radius * np.cos(t),
            prim.center[1] + prim.radius * np.sin(t),
        ])
    if isinstance(prim, Arc):
        a0 = math.radians(prim.start_angle)
        a1 = math.radians(prim.end_angle)
        n = max(8, abs(int(prim.radius * (a1 - a0) / step)))
        t = np.linspace(a0, a1, n)
        return np.column_stack([
            prim.center[0] + prim.radius * np.cos(t),
            prim.center[1] + prim.radius * np.sin(t),
        ])
    if isinstance(prim, Ellipse):
        a = math.hypot(*prim.major_axis)
        b = a * prim.ratio
        th = math.atan2(prim.major_axis[1], prim.major_axis[0])
        n = max(32, int(2 * math.pi * a / step))
        t = np.linspace(prim.start_param, prim.end_param, n)
        c, s = math.cos(th), math.sin(th)
        ex = a * np.cos(t)
        ey = b * np.sin(t)
        return np.column_stack([
            prim.center[0] + ex * c - ey * s,
            prim.center[1] + ex * s + ey * c,
        ])
    if isinstance(prim, Spline):
        return np.asarray(prim.points, dtype=float)
    if isinstance(prim, CubicBezier):
        from .curve_fitting import Cubic, evaluate
        length = sum(np.linalg.norm(np.asarray(b)-np.asarray(a)) for a, b in
                     [(prim.p0, prim.p1), (prim.p1, prim.p2), (prim.p2, prim.p3)])
        return evaluate(Cubic(prim.p0, prim.p1, prim.p2, prim.p3),
                        np.linspace(0.0, 1.0, max(8, int(length/step))))
    return np.zeros((0, 2))


def fit_contours(
    contours, tol=0.3, angle_tol=8.0, min_arc_angle=15.0, min_arc_radius=2.0
) -> list[list[Primitive]]:
    """Kontur listesini (Contour dataclass) primitif listelerine cevir."""
    result = []
    for c in contours:
        result.append(
            fit_contour(c.points, tol, angle_tol, min_arc_angle, min_arc_radius)
        )
    return result


def _verification_samples(primitives: list[Primitive], step: float) -> np.ndarray:
    """Hausdorff yaklaşımı için bütün primitifleri uzunluk boyunca örnekler."""
    chunks = []
    for primitive in primitives:
        if isinstance(primitive, Line):
            length = math.dist(primitive.p1, primitive.p2)
            count = max(2, min(512, int(math.ceil(length / step)) + 1))
            chunks.append(np.linspace(primitive.p1, primitive.p2, count))
        else:
            points = sample_primitive(primitive, step)
            if len(points) > 3000:
                indexes = np.linspace(0, len(points) - 1, 3000).astype(int)
                points = points[indexes]
            if len(points):
                chunks.append(points)
    return np.vstack(chunks) if chunks else np.zeros((0, 2), dtype=float)


def primitive_deviation(points: np.ndarray, primitives: list[Primitive], tol: float) -> float:
    """Kaynak↔çıktı simetrik en büyük yakın-nokta sapması (mm)."""
    from scipy.spatial import cKDTree

    source = np.asarray(points, dtype=float)
    if not len(source) or not primitives:
        return float("inf")
    # Toleransın yaklaşık üçte biri örnekleme aralığıdır; hesap yükünü sınırla.
    step = max(float(tol) / 3.5, 0.005)
    # Kaynak da bir polylinedır; yalnız köşe örnekleriyle KDTree kurmak doğru
    # çizgi/daireyi iki raster örneği arasındaki boşluk yüzünden cezalandırır.
    dense_source = []
    ring = np.vstack([source, source[0]])
    for start, end in zip(ring, ring[1:]):
        count = max(2, min(48, int(math.ceil(np.linalg.norm(end-start) / step)) + 1))
        dense_source.append(np.linspace(start, end, count)[:-1])
    source = np.vstack(dense_source) if dense_source else source
    generated = _verification_samples(primitives, step)
    if not len(generated):
        return float("inf")
    if len(source) > 3000:
        source = source[np.linspace(0, len(source) - 1, 3000).astype(int)]
    forward = cKDTree(generated).query(source, k=1, workers=1)[0]
    backward = cKDTree(source).query(generated, k=1, workers=1)[0]
    return float(max(np.max(forward), np.max(backward)))


def _rdp_lines(points: np.ndarray, epsilon: float) -> list[Primitive]:
    approx = cv2.approxPolyDP(
        np.asarray(points, dtype=np.float32), float(epsilon), True
    ).reshape(-1, 2)
    if len(approx) < 3:
        return []
    return [
        Line(tuple(map(float, approx[i])),
             tuple(map(float, approx[(i + 1) % len(approx)])))
        for i in range(len(approx))
    ]


def fit_contour_verified(
    points: np.ndarray,
    tol: float = 0.3,
    angle_tol: float = 5.0,
    min_arc_angle: float = 10.0,
    min_arc_radius: float = 0.25,
    source_resolution: float = 0.0,
) -> tuple[list[Primitive], float, str]:
    """En sade adayı seçer ve ölçüsel sapmayı bağımsız olarak doğrular.

    Üç farklı temsil yarışır: yerel LINE/ARC/CIRCLE tanıma, global kübik
    Bézier uydurma ve RDP doğru parçaları. Toleransı sağlayan en az elemanlı
    aday kazanır. Hiçbiri sağlamazsa giderek sıkılaşan polyline güvenli düşüşü
    kullanılır.
    """
    source = np.asarray(points, dtype=float)
    tolerance = max(float(tol), 0.005)
    recognition_tolerance = max(
        tolerance, max(float(source_resolution), 0.0) * 0.80)
    legacy_cad = fit_contour(
        source, recognition_tolerance, angle_tol,
        min_arc_angle, min_arc_radius)
    max_chain_gap = max(
        recognition_tolerance*3.0, max(float(source_resolution), 0.0)*2.1)
    closed_legacy = close_primitive_chain(legacy_cad, max_chain_gap)
    if closed_legacy:
        legacy_cad = closed_legacy

    # Tam analitik şekiller her global parçalamadan daha üstündür.
    if (len(legacy_cad) == 1
            and isinstance(legacy_cad[0], (Circle, Ellipse))):
        deviation = primitive_deviation(source, legacy_cad, tolerance)
        if deviation <= recognition_tolerance*1.08:
            return legacy_cad, deviation, "global-analytic"

    # Ana motor: bütün uygun segmentleri bir graf üzerinde birlikte optimize et.
    try:
        from .global_fitting import fit_global
        global_candidate = fit_global(source, recognition_tolerance)
    except Exception:
        global_candidate = []
    if global_candidate:
        global_candidate = close_primitive_chain(
            global_candidate, max_chain_gap)
    if global_candidate:
        deviation = primitive_deviation(source, global_candidate, tolerance)
        if deviation <= recognition_tolerance*1.08:
            return global_candidate, deviation, "global-mdl"

    # Aşağıdakiler yalnız global model geçerli çözüm bulamazsa emniyet ağıdır.
    candidates: list[tuple[str, list[Primitive]]] = [
        ("legacy-cad", legacy_cad),
    ]
    if len(source) >= 4:
        from .curve_fitting import fit as fit_beziers
        bezier_source = _rotate_start(source, tolerance)
        curves = fit_beziers(
            np.vstack([bezier_source, bezier_source[0]]),
            max(tolerance, 0.004))
        if curves:
            candidates.append((
                "bezier",
                [CubicBezier(c.p0, c.p1, c.p2, c.p3) for c in curves],
            ))
        lines = _rdp_lines(source, max(tolerance * 0.65, 0.004))
        if lines:
            candidates.append(("polyline", lines))

    priority = {"legacy-cad": 0, "bezier": 1, "polyline": 2}
    # En az elemanlı adayı önce doğrula; ilk geçen zaten maliyet optimumudur.
    for name, candidate in sorted(
            candidates, key=lambda item: (len(item[1]), priority[item[0]])):
        candidate = close_primitive_chain(candidate, max_chain_gap)
        if not candidate:
            continue
        deviation = primitive_deviation(source, candidate, tolerance)
        limit = (
            recognition_tolerance if name == "legacy-cad" else tolerance) * 1.08
        if deviation <= limit:
            return candidate, deviation, name

    # Kesin güvenli düşüş: epsilon küçüldükçe orijinal örneklere yaklaşır.
    best = candidates[0][1]
    best_dev = primitive_deviation(source, best, tolerance)
    for factor in (0.4, 0.2, 0.1, 0.0):
        if factor:
            fallback = _rdp_lines(source, max(tolerance * factor, 0.001))
        else:
            fallback = [
                Line(tuple(map(float, source[i])),
                     tuple(map(float, source[(i + 1) % len(source)])))
                for i in range(len(source))
            ]
        deviation = primitive_deviation(source, fallback, tolerance)
        if deviation < best_dev:
            best, best_dev = fallback, deviation
        if deviation <= tolerance * 1.08:
            return fallback, deviation, "safe-polyline"
    return best, best_dev, "safe-polyline"


def primitives_to_segments(primitives):
    """Fit primitiflerini ortak belge segmentlerine dönüştürür."""
    from .model import ArcSegment, BezierSegment, EllipseSegment, LineSegment
    result = []
    for prim in primitives:
        if isinstance(prim, Line):
            result.append(LineSegment(prim.p1, prim.p2))
        elif isinstance(prim, Arc):
            a1, a2 = math.radians(prim.start_angle), math.radians(prim.end_angle)
            start = (prim.center[0] + prim.radius * math.cos(a1),
                     prim.center[1] + prim.radius * math.sin(a1))
            end = (prim.center[0] + prim.radius * math.cos(a2),
                   prim.center[1] + prim.radius * math.sin(a2))
            result.append(ArcSegment(start, end, prim.center, prim.radius,
                                     prim.start_angle, prim.end_angle))
        elif isinstance(prim, Circle):
            point = (prim.center[0] + prim.radius, prim.center[1])
            result.append(ArcSegment(point, point, prim.center, prim.radius, 0.0, 360.0))
        elif isinstance(prim, Ellipse):
            result.append(EllipseSegment(prim.center, prim.major_axis, prim.ratio,
                                         prim.start_param, prim.end_param))
        elif isinstance(prim, CubicBezier):
            result.append(BezierSegment(prim.p0, prim.p1, prim.p2, prim.p3))
        elif isinstance(prim, Spline) and len(prim.points) >= 2:
            from .curve_fitting import fit as fit_beziers
            for curve in fit_beziers(np.asarray(prim.points), 0.1):
                result.append(BezierSegment(curve.p0, curve.p1, curve.p2, curve.p3))
    return result
