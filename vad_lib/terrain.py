"""Sentetik Ay arazisi üretimi ve iniş güvenliği etiketleri.

Fikir: Gerçek simülasyon (Isaac Sim, Gazebo...) gelene kadar mantığı öğrenmek için
küçük, hızlı ve tamamen tekrarlanabilir bir arazi üretici. Görüntü, gizli harita
(yükseklik, kaya, krater) üzerinden *ışıklandırma ile* çizilir. Etiket ise görüntüden
değil gizli haritalardan hesaplanır. Böylece model görüntüden "gizli tehlikeyi tahmin
etmeyi" öğrenmek zorunda kalır, tıpkı gerçek bir kamerada olduğu gibi.
"""
from __future__ import annotations

import numpy as np

from . import GRID, IMG_SIZE

# Tehlike ağırlıkları ve normalizasyon sabitleri (F0.2: güvenlik tanımı)
W_SLOPE, W_ROCK, W_CRATER = 0.45, 0.35, 0.20
SLOPE_REF = 0.40        # bu eğim "tamamen tehlikeli" sayılır
ROCK_REF = 0.12         # hücrenin bu oranı kayayla kaplıysa "tamamen tehlikeli"
SAFE_THRESHOLD = 0.30   # hücre tehlikesi bunun altındaysa "güvenli iniş yeri"


def fractal_noise(rng: np.random.Generator, size: int, beta: float = 3.2) -> np.ndarray:
    """1/f^beta spektrumlu gürültü üretir (doğal arazi benzeri), [0, 1] aralığında."""
    fx = np.fft.fftfreq(size)[:, None]
    fy = np.fft.fftfreq(size)[None, :]
    radius = np.sqrt(fx**2 + fy**2)
    radius[0, 0] = 1.0
    spectrum = (rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size)))
    spectrum = spectrum / radius ** (beta / 2)
    spectrum[0, 0] = 0
    field = np.real(np.fft.ifft2(spectrum))
    field -= field.min()
    return field / (field.max() + 1e-9)


def _disk(yy: np.ndarray, xx: np.ndarray, cy: float, cx: float, radius: float) -> np.ndarray:
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2


def make_scene(rng: np.random.Generator, size: int = IMG_SIZE) -> dict:
    """Tek bir arazi sahnesi üretir.

    Dönen sözlük: image (H,W,3), height, slope, rock_mask, crater_mask, light.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    height = fractal_noise(rng, size) * rng.uniform(1.5, 6.0)

    # Kraterler: çanak + kenar yükselti
    crater_mask = np.zeros((size, size), bool)
    for _ in range(rng.integers(0, 5)):
        cy, cx = rng.uniform(0, size, 2)
        r = rng.uniform(5, 17)
        depth = rng.uniform(1.0, 2.6) * r / 10 * 2.0
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        bowl = -depth * np.clip(1 - (dist / r) ** 2, 0, None)
        rim = 0.35 * depth * np.exp(-(((dist - r) / (0.18 * r)) ** 2))
        height += bowl + rim
        crater_mask |= dist <= 1.15 * r

    # Kayalar: küçük sert tümsekler
    rock_mask = np.zeros((size, size), bool)
    for _ in range(rng.integers(0, 28)):
        cy, cx = rng.uniform(0, size, 2)
        r = rng.uniform(1.2, 3.2)
        disk = _disk(yy, xx, cy, cx, r)
        height += disk * rng.uniform(1.5, 3.0)
        rock_mask |= disk

    gy, gx = np.gradient(height)
    slope = np.sqrt(gx**2 + gy**2)

    # Düşük açılı Güneş: eğim gölgelenmeyi belirler
    azimuth = rng.uniform(0, 2 * np.pi)
    light = np.array([np.cos(azimuth), np.sin(azimuth)], dtype=np.float32)
    strength = rng.uniform(0.35, 0.8)
    shade = 0.5 + strength * (gx * light[0] + gy * light[1]) / 1.2
    albedo = 0.85 + 0.15 * fractal_noise(rng, size, beta=1.2)
    gray = np.clip(shade * albedo, 0, 1)
    gray += rng.normal(0, 0.03, gray.shape)  # sensör gürültüsü
    gray = np.clip(gray, 0, 1).astype(np.float32)
    image = np.repeat(gray[..., None], 3, axis=2)

    return {
        "image": image, "height": height.astype(np.float32), "slope": slope.astype(np.float32),
        "rock_mask": rock_mask, "crater_mask": crater_mask, "light": light,
    }


def cell_hazards(scene: dict, grid: int = GRID) -> np.ndarray:
    """Her hücre için [0, ~1] tehlike puanı (düşük = güvenli). Şekil: (grid*grid,)."""
    size = scene["slope"].shape[0]
    step = size // grid
    out = np.zeros(grid * grid, np.float32)
    for r in range(grid):
        for c in range(grid):
            sl = (slice(r * step, (r + 1) * step), slice(c * step, (c + 1) * step))
            slope_term = min(scene["slope"][sl].mean() / SLOPE_REF, 1.0)
            rock_term = min(scene["rock_mask"][sl].mean() / ROCK_REF, 1.0)
            crater_term = scene["crater_mask"][sl].mean()
            out[r * grid + c] = W_SLOPE * slope_term + W_ROCK * rock_term + W_CRATER * crater_term
    return out


def make_dataset(n: int, seed: int, grid: int = GRID, size: int = IMG_SIZE):
    """n örnek üretir. Dönen: X (n,3,H,W) float32, hazards (n,grid²), y (n,) en güvenli hücre."""
    rng = np.random.default_rng(seed)
    images = np.zeros((n, 3, size, size), np.float32)
    hazards = np.zeros((n, grid * grid), np.float32)
    for i in range(n):
        scene = make_scene(rng, size)
        images[i] = scene["image"].transpose(2, 0, 1)
        hazards[i] = cell_hazards(scene, grid)
    return images, hazards, hazards.argmin(1).astype(np.int64)
