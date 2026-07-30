"""Hata sınırlı, adaptif kübik Bézier uydurma."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Cubic:
    p0: tuple[float, float]
    p1: tuple[float, float]
    p2: tuple[float, float]
    p3: tuple[float, float]

def _unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-12 else np.array([1.0, 0.0])

def evaluate(curve: Cubic, values):
    t = np.asarray(values, dtype=float)
    u = 1.0 - t
    p0, p1, p2, p3 = map(np.asarray, (curve.p0, curve.p1, curve.p2, curve.p3))
    return (u[:, None]**3*p0 + 3*u[:, None]**2*t[:, None]*p1 +
            3*u[:, None]*t[:, None]**2*p2 + t[:, None]**3*p3)


def _derivatives(curve: Cubic, values):
    """Kübik eğrinin birinci ve ikinci türevlerini birlikte hesaplar."""
    t = np.asarray(values, dtype=float)
    u = 1.0 - t
    p0, p1, p2, p3 = map(np.asarray, (curve.p0, curve.p1, curve.p2, curve.p3))
    first = (
        3*u[:, None]**2*(p1-p0)
        + 6*u[:, None]*t[:, None]*(p2-p1)
        + 3*t[:, None]**2*(p3-p2)
    )
    second = (
        6*u[:, None]*(p2-2*p1+p0)
        + 6*t[:, None]*(p3-2*p2+p1)
    )
    return first, second

def _parameters(points):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    values = np.r_[0.0, np.cumsum(lengths)]
    return values / values[-1] if values[-1] > 1e-12 else values

def _generate(points, params, left, right):
    p0, p3 = points[0], points[-1]
    matrix = np.zeros((len(points), 2, 2))
    for i, u in enumerate(params):
        matrix[i, 0] = left * (3*(1-u)**2*u)
        matrix[i, 1] = right * (3*(1-u)*u**2)
    c = np.zeros((2, 2))
    x = np.zeros(2)
    for i, u in enumerate(params):
        base = p0*((1-u)**3 + 3*(1-u)**2*u) + p3*(u**3 + 3*(1-u)*u**2)
        c += matrix[i].T @ matrix[i]
        x += matrix[i].T @ (points[i] - base)
    try:
        alpha = np.linalg.solve(c, x)
    except np.linalg.LinAlgError:
        alpha = np.zeros(2)
    chord = float(np.linalg.norm(p3-p0))
    if min(alpha) < chord*1e-3:
        alpha[:] = chord/3.0
    return Cubic(tuple(p0), tuple(p0+left*alpha[0]),
                 tuple(p3+right*alpha[1]), tuple(p3))


def _reparameterize(points, curve, params):
    """Newton–Raphson ile her örneğin eğri üzerindeki en yakın parametresini bulur."""
    q = evaluate(curve, params)
    q1, q2 = _derivatives(curve, params)
    delta = q - points
    numerator = np.sum(delta*q1, axis=1)
    denominator = np.sum(q1*q1, axis=1) + np.sum(delta*q2, axis=1)
    update = np.divide(
        numerator, denominator, out=np.zeros_like(numerator),
        where=np.abs(denominator) > 1e-12)
    refined = np.clip(params-update, 0.0, 1.0)
    # Parametre sırası bozulursa eğri kendi üzerine katlanabilir.
    refined[0], refined[-1] = 0.0, 1.0
    if np.any(np.diff(refined) <= 0):
        return params
    return refined

def fit(points: np.ndarray, max_error: float, max_depth: int = 20) -> list[Cubic]:
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return []
    def recurse(data, left, right, depth):
        if len(data) == 2:
            distance = np.linalg.norm(data[1]-data[0])/3.0
            return [Cubic(tuple(data[0]), tuple(data[0]+left*distance),
                          tuple(data[1]+right*distance), tuple(data[1]))]
        params = _parameters(data)
        curve = _generate(data, params, left, right)
        errors = np.sum((evaluate(curve, params)-data)**2, axis=1)
        split = int(np.argmax(errors))
        error = float(np.sqrt(errors[split]))
        if error <= max_error or depth >= max_depth:
            return [curve]
        # Schneider FitCurves yaklaşımındaki yeniden-parametreleme, özellikle
        # yazı/logolardaki uzun yumuşak eğrileri gereksiz yere bölmeyi engeller.
        if error <= max_error*6.0:
            for _ in range(5):
                params = _reparameterize(data, curve, params)
                curve = _generate(data, params, left, right)
                errors = np.sum((evaluate(curve, params)-data)**2, axis=1)
                split = int(np.argmax(errors))
                error = float(np.sqrt(errors[split]))
                if error <= max_error:
                    return [curve]
        split = max(1, min(len(data)-2, split))
        center = _unit(data[split-1]-data[split+1])
        return (recurse(data[:split+1], left, center, depth+1) +
                recurse(data[split:], -center, right, depth+1))
    return recurse(pts, _unit(pts[1]-pts[0]), _unit(pts[-2]-pts[-1]), 0)
