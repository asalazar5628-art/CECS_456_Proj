"""Synthetic 'field-like' perturbations of the controlled PlantVillage test images.

PlantVillage photos are taken indoors: one detached leaf, centred, on a plain
grey background, even lighting.  Field photos differ mainly in background
clutter, lighting / shadows, focus, scale and camera quality.  We do not have
labelled field photos of these diseases, so we approximate each factor with a
deterministic transform and re-measure the models on the SAME test leaves.
These are stress tests, not a substitute for a real field dataset (e.g.
PlantDoc, Singh et al. 2020).
"""
import numpy as np
from scipy import ndimage
from PIL import Image, ImageEnhance, ImageFilter


def leaf_mask(img):
    """Rough leaf/background mask: the background is low-saturation grey."""
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    m = hsv[..., 1] > 0.18                                  # leaf tissue is saturated, shadows are not
    mask = Image.fromarray((m * 255).astype(np.uint8))
    mask = mask.filter(ImageFilter.MedianFilter(7)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    m = ndimage.binary_fill_holes(np.asarray(mask) > 127)  # keep lesions inside the leaf
    return Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))


def cluttered_background(size, rng):
    """Blotchy foliage / soil-coloured background (blurred random blobs)."""
    w, h = size
    palette = np.array([[60, 90, 40], [90, 120, 50], [110, 85, 60], [70, 60, 45],
                        [140, 150, 90], [40, 60, 30], [160, 140, 110]], dtype=np.float32)
    small = palette[rng.integers(0, len(palette), size=(h // 16, w // 16))]
    bg = Image.fromarray(small.astype(np.uint8)).resize(size, Image.BILINEAR)
    noise = rng.normal(0, 18, size=(h, w, 3))
    bg = np.clip(np.asarray(bg, dtype=np.float32) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(bg).filter(ImageFilter.GaussianBlur(2))


def background(img, rng):
    return Image.composite(img, cluttered_background(img.size, rng), leaf_mask(img))


def blur(img, rng):
    return img.filter(ImageFilter.GaussianBlur(2.5))   # out of focus / motion


def lighting(img, rng):
    """Uneven sunlight: overall brightness change plus a hard shadow gradient."""
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.55, 1.45))
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape[:2]
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    proj = (np.cos(ang) * (xx - w / 2) + np.sin(ang) * (yy - h / 2)) / (w / 2)
    shade = np.where(proj > 0, 0.55, 1.0)[..., None]       # half the image in shadow
    return Image.fromarray(np.clip(a * shade, 0, 255).astype(np.uint8))


def camera(img, rng):
    """Low-quality phone camera: sensor noise + heavy JPEG compression."""
    import io
    a = np.asarray(img, dtype=np.float32) + rng.normal(0, 12, size=(img.size[1], img.size[0], 3))
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=15); buf.seek(0)
    return Image.open(buf).convert("RGB")


def scale(img, rng):
    """Leaf seen from further away: shrink it and place it on a cluttered scene."""
    w, h = img.size
    s = rng.uniform(0.45, 0.65)
    small = img.resize((int(w * s), int(h * s)), Image.BILINEAR)
    m = leaf_mask(small)
    canvas = cluttered_background((w, h), rng)
    x, y = rng.integers(0, w - small.size[0]), rng.integers(0, h - small.size[1])
    canvas.paste(small, (int(x), int(y)), m)
    return canvas


def combined(img, rng):
    """Everything at once: clutter + lighting + blur + camera."""
    return camera(blur(lighting(background(img, rng), rng), rng), rng)


SHIFTS = {"clean": None, "background": background, "lighting": lighting, "blur": blur,
          "camera": camera, "scale": scale, "combined": combined}
