"""Kapalı konturu global minimum-maliyetli CAD elemanlarına ayırır.

Kontur, uygun LINE/ARC/CUBIC adaylarının kenar olduğu yönlü çevrimsiz bir grafa
dönüştürülür. Dinamik programlama toleransı sağlayan en düşük açıklama
maliyetini bulur. Böylece yerel açgözlü kararların sonraki segmentleri bozması
ve aynı düzlüğün gereksiz parçalara ayrılması önlenir.
"""
from __future__ import annotations

import math

import numpy as np


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-12 else np.array([1.0, 0.0])


def _clean_closed(points: np.ndarray) -> np.ndarray:
    source = np.asarray(points, dtype=float)
    if len(source) > 1 and np.allclose(source[0], source[-1]):
        source = source[:-1]
    if not len(source):
        return source
    keep = np.r_[True, np.linalg.norm(np.diff(source, axis=0), axis=1) > 1e-9]
    return source[keep]


def _resample_closed(points: np.ndarray, tol: float, max_nodes: int = 96) -> np.ndarray:
    """Yay-uzunluğu örnekleriyle birlikte geometrik özellik noktalarını korur."""
    source = _clean_closed(points)
    if len(source) < 4:
        return source
    if len(source) <= max_nodes:
        return source
    ring = np.vstack([source, source[0]])
    lengths = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    perimeter = float(lengths.sum())
    if perimeter <= 1e-9:
        return source

    # Düzlük↔yay geçişi teğet süreklidir; yalnız köşe açısına bakılırsa gözden
    # kaçar. Ayrık eğrilik değişiminin tepeleri ayrıca zorunlu aday olarak tutulur.
    radius = max(1, min(3, len(source)//100))
    before = source-np.roll(source, radius, axis=0)
    after = np.roll(source, -radius, axis=0)-source
    local_scale = np.maximum(
        (np.linalg.norm(before, axis=1)+np.linalg.norm(after, axis=1))*0.5,
        1e-9)
    cosine = np.sum(before*after, axis=1)/np.maximum(
        np.linalg.norm(before, axis=1)*np.linalg.norm(after, axis=1), 1e-12)
    turn = np.arccos(np.clip(cosine, -1.0, 1.0))
    curvature = turn/local_scale
    curvature_change = np.abs(
        curvature-0.5*(np.roll(curvature, radius)+np.roll(curvature, -radius)))
    feature_score = np.degrees(turn + 4.0*curvature_change*local_scale)

    feature_budget = min(max_nodes//6, 20)
    suppression = max(1, len(source)//max_nodes)
    features: list[int] = []
    for index in np.argsort(feature_score)[::-1]:
        def cyclic(other):
            return min(
                (int(index) - other) % len(source),
                (other - int(index)) % len(source),
            )

        if all(cyclic(other) > suppression for other in features):
            features.append(int(index))
        if len(features) >= feature_budget:
            break

    expanded_features = {
        (index+offset) % len(source)
        for index in features for offset in (-radius, 0, radius)
    }
    features = sorted(expanded_features)
    uniform_budget = max(12, max_nodes-len(features))
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    distances = np.linspace(0.0, perimeter, uniform_budget, endpoint=False)
    uniform = np.searchsorted(cumulative, distances, side="right")-1
    selected = sorted(set(features) | {int(i) % len(source) for i in uniform})
    if len(selected) > max_nodes:
        feature_set = set(features)
        remaining = [i for i in selected if i not in feature_set]
        take = max_nodes-len(feature_set)
        remaining = [
            remaining[i] for i in np.linspace(
                0, len(remaining)-1, max(take, 0)).astype(int)
        ] if take > 0 and remaining else []
        selected = sorted(feature_set | set(remaining))
    return source[selected]


def _corner_scores(points: np.ndarray) -> np.ndarray:
    """Çok ölçekli dönüş açısı; pikseller yerine yay sıralamasında çalışır."""
    count = len(points)
    scores = np.zeros(count, dtype=float)
    base = max(2, min(5, count//48))
    for radius in sorted({base, min(base*2, max(2, count//8))}):
        before = points-np.roll(points, radius, axis=0)
        after = np.roll(points, -radius, axis=0)-points
        denominator = np.linalg.norm(before, axis=1)*np.linalg.norm(after, axis=1)
        cosine = np.divide(
            np.sum(before*after, axis=1), denominator,
            out=np.ones(count), where=denominator > 1e-12)
        angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        scores = np.maximum(scores, angles)
    return scores


def _corner_indices(points: np.ndarray) -> list[int]:
    count = len(points)
    if count < 8:
        return list(range(count))
    scores = _corner_scores(points)
    radius = max(2, count//64)
    candidates = [
        index for index, score in enumerate(scores)
        if score >= 52.0
        and score >= max(scores[(index-radius) % count],
                         scores[(index+radius) % count])
    ]
    # Yakın köşe adaylarından yalnız güçlüsünü bırak.
    selected: list[int] = []
    for index in sorted(candidates, key=lambda i: scores[i], reverse=True):
        def cyclic_distance(other):
            return min(
                (index - other) % count,
                (other - index) % count,
            )

        if all(cyclic_distance(other) > radius for other in selected):
            selected.append(index)
    selected = sorted(selected[:64])

    # Tamamen yumuşak kapalı eğride dört dikiş, tek bir kapalı kübiğin
    # katlanmasını engeller. Az köşeli biçimlerde en uzak dikişlerle tamamla.
    desired = 4
    if len(selected) < desired:
        if not selected:
            selected = [int(np.argmin(scores))]
        while len(selected) < desired:
            available = [i for i in range(count) if i not in selected]
            best = max(
                available,
                key=lambda i: min(
                    min((i-j) % count, (j-i) % count) for j in selected))
            selected.append(best)
        selected.sort()
    return selected


def _line_candidate(data: np.ndarray, tol: float, fit):
    start, end = data[0], data[-1]
    direction = end-start
    length = float(np.linalg.norm(direction))
    if length <= 1e-10:
        return None
    normal = np.array([-direction[1], direction[0]])/length
    error = float(np.max(np.abs((data-start)@normal)))
    if error > tol:
        return None
    # Geriye kıvrılan bir eğri aynı sonsuz doğru üzerinde olsa da LINE değildir.
    projection = (data-start)@direction/(length*length)
    if float(projection.min()) < -0.02 or float(projection.max()) > 1.02:
        return None
    return fit.Line(tuple(start), tuple(end)), error, 1.0


def _arc_candidate(data: np.ndarray, tol: float, fit):
    if len(data) < 5:
        return None
    # Uç noktaları tam geçen çember kullanılır. Serbest least-squares çember
    # daha düşük ortalama hata verse de komşu CAD elemanları arasında mikrogap
    # bırakabilir; kesim geometrisinde C0 süreklilik daha değerlidir.
    chord = data[-1]-data[0]
    chord_length = float(np.linalg.norm(chord))
    if chord_length <= 1e-10:
        return None
    normal = np.array([-chord[1], chord[0]])/chord_length
    middle_index = int(np.argmax(np.abs((data-data[0])@normal)))
    a, b, c = data[0], data[middle_index], data[-1]
    determinant = 2.0*(
        a[0]*(b[1]-c[1]) + b[0]*(c[1]-a[1])
        + c[0]*(a[1]-b[1]))
    if abs(determinant) <= 1e-10:
        return None
    a2, b2, c2 = np.dot(a, a), np.dot(b, b), np.dot(c, c)
    cx = (
        a2*(b[1]-c[1]) + b2*(c[1]-a[1])
        + c2*(a[1]-b[1]))/determinant
    cy = (
        a2*(c[0]-b[0]) + b2*(a[0]-c[0])
        + c2*(b[0]-a[0]))/determinant
    radius = float(np.linalg.norm(a-np.array([cx, cy])))
    error = float(np.max(np.abs(
        np.linalg.norm(data-np.array([cx, cy]), axis=1)-radius)))
    if (not np.isfinite(radius) or radius > 1e5
            or radius < max(tol*0.5, 1e-5) or error > tol):
        return None
    angles = np.unwrap(np.arctan2(data[:, 1]-cy, data[:, 0]-cx))
    delta = np.diff(angles)
    total = float(angles[-1]-angles[0])
    if abs(math.degrees(total)) < 7.0 or abs(math.degrees(total)) > 350.0:
        return None
    direction = 1.0 if total >= 0 else -1.0
    if np.count_nonzero(delta*direction < -math.radians(0.5)) > max(1, len(delta)//12):
        return None
    sagitta = radius-math.sqrt(
        max(radius*radius-(chord_length*0.5)**2, 0.0))
    if sagitta <= max(tol*0.25, 1e-5):
        return None
    return fit._make_arc(data, cx, cy, radius), float(error), 1.02


def _cubic_candidate(data: np.ndarray, tol: float, fit):
    if len(data) < 4:
        return None
    chord_lengths = np.linalg.norm(np.diff(data, axis=0), axis=1)
    parameters = np.r_[0.0, np.cumsum(chord_lengths)]
    if parameters[-1] <= 1e-10:
        return None
    parameters /= parameters[-1]
    t = parameters
    u = 1.0-t
    b0, b1, b2, b3 = u**3, 3*u*u*t, 3*u*t*t, t**3
    rhs = data-b0[:, None]*data[0]-b3[:, None]*data[-1]
    matrix = np.column_stack([b1, b2])
    controls, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
    p1, p2 = controls
    curve = fit.CubicBezier(
        tuple(data[0]), tuple(p1), tuple(p2), tuple(data[-1]))
    generated = (
        b0[:, None]*data[0] + b1[:, None]*p1
        + b2[:, None]*p2 + b3[:, None]*data[-1])
    error = float(np.max(np.linalg.norm(generated-data, axis=1)))
    if error > tol:
        return None
    chord = max(float(np.linalg.norm(data[-1]-data[0])), tol)
    control_length = (
        np.linalg.norm(p1-data[0])
        + np.linalg.norm(p2-p1)
        + np.linalg.norm(data[-1]-p2))
    if control_length > chord*8.0:
        return None
    return curve, error, 1.10


def _best_piece(data: np.ndarray, tol: float, fit):
    if len(data) == 2:
        return fit.Line(tuple(data[0]), tuple(data[1])), 0.0, 1.0
    line = _line_candidate(data, tol, fit)
    if line is not None:
        return line
    arc = _arc_candidate(data, tol, fit)
    if arc is not None:
        return arc
    return _cubic_candidate(data, tol, fit)


def _fit_open_span(points: np.ndarray, tol: float, fit) -> list:
    count = len(points)
    costs = np.full(count, np.inf)
    parents = np.full(count, -1, dtype=int)
    chosen = [None]*count
    costs[0] = 0.0
    for end in range(1, count):
        for start in range(end-1, -1, -1):
            if not np.isfinite(costs[start]):
                continue
            candidate = _best_piece(points[start:end+1], tol, fit)
            if candidate is None:
                continue
            primitive, error, type_cost = candidate
            # Bir eleman farkı her zaman küçük hata farkından daha önemlidir.
            edge_cost = type_cost + 0.04*(error/max(tol, 1e-9))**2
            total = costs[start]+edge_cost
            if total < costs[end]-1e-12:
                costs[end] = total
                parents[end] = start
                chosen[end] = primitive
    if parents[-1] < 0:
        return []
    result = []
    cursor = count-1
    while cursor > 0:
        result.append(chosen[cursor])
        cursor = int(parents[cursor])
    result.reverse()
    return result


def fit_global(points: np.ndarray, tol: float) -> list:
    """Tolerans altında global minimum-maliyetli kapalı CAD modeli."""
    from . import fitting as fit

    sampled = _resample_closed(points, tol)
    if len(sampled) < 3:
        return []
    corners = _corner_indices(sampled)
    result = []
    for index, start in enumerate(corners):
        end = corners[(index+1) % len(corners)]
        if end <= start:
            span = np.vstack([sampled[start:], sampled[:end+1]])
        else:
            span = sampled[start:end+1]
        primitives = _fit_open_span(span, tol, fit)
        if not primitives:
            return []
        result.extend(primitives)
    # Yapay kapalı-eğri dikişleri düz bir kenarın ortasına düşebilir; DP
    # spanları ayrı çözdüğü için oluşan eşdoğrusal parçaları tekrar birleştir.
    return fit._merge_collinear(result, 1.0)
