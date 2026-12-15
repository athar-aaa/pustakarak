# Fungsi preprocessing dan matching, sama dengan yang ada di notebook Colab.
import cv2
import numpy as np

MAX_SIDE = 1600
RATIO = 0.75
MIN_INLIER = 12


def perkecil(img, max_side=MAX_SIDE):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def ke_abu(img, clahe=True):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray


def ekstrak(gray, metode='sift'):
    if metode == 'sift':
        kps, desc = cv2.SIFT_create().detectAndCompute(gray, None)
        pts = np.float32([k.pt for k in kps]).reshape(-1, 2)
        return {'pts': pts, 'desc': desc, 'size': gray.shape[::-1]}
    pad = 32
    big = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=int(np.median(gray)))
    mask = np.zeros(big.shape, np.uint8)
    mask[pad:-pad, pad:-pad] = 255
    orb = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    kps, desc = orb.detectAndCompute(big, mask)
    pts = np.float32([k.pt for k in kps]).reshape(-1, 2) - pad
    return {'pts': pts, 'desc': desc, 'size': gray.shape[::-1]}


def ratio_test(ref, scene, ratio=RATIO):
    if ref['desc'] is None or scene['desc'] is None or len(ref['desc']) < 2 or len(scene['desc']) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    norm = cv2.NORM_L2 if ref['desc'].dtype == np.float32 else cv2.NORM_HAMMING
    pairs = cv2.BFMatcher(norm).knnMatch(ref['desc'], scene['desc'], k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    src = np.float32([ref['pts'][m.queryIdx] for m in good]).reshape(-1, 2)
    dst = np.float32([scene['pts'][m.trainIdx] for m in good]).reshape(-1, 2)
    return src, dst


def kotak_wajar(H, ref_size, scene_size):
    w, h = ref_size
    poly = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    if not np.all(np.isfinite(poly)) or np.linalg.det(H[:2, :2]) <= 0:
        return False, poly
    if not cv2.isContourConvex(poly.reshape(-1, 1, 2)):
        return False, poly
    area = cv2.contourArea(poly)
    sw, sh = scene_size
    if not (0.0005 * sw * sh < area < 0.6 * sw * sh):
        return False, poly
    sisi = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
    lebar, tinggi = (sisi[0] + sisi[2]) / 2, (sisi[1] + sisi[3]) / 2
    rasio_ref = h / w
    if not (rasio_ref / 4 <= tinggi / max(lebar, 1e-6) <= rasio_ref * 4):
        return False, poly
    if max(sisi[0], sisi[2]) > 3 * min(sisi[0], sisi[2]) or max(sisi[1], sisi[3]) > 3 * min(sisi[1], sisi[3]):
        return False, poly
    return True, poly


def cocokkan(ref, scene):
    src, dst = ratio_test(ref, scene)
    hasil = {'good': len(src), 'inlier': 0, 'found': False, 'poly': None, 'src': src, 'dst': dst, 'mask': None,
             'galat': None}
    if len(src) < 4:
        return hasil
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0, maxIters=2000, confidence=0.995)
    if H is None:
        return hasil
    mask = mask.ravel().astype(bool)
    ok, poly = kotak_wajar(H, ref['size'], scene['size'])
    proyeksi = cv2.perspectiveTransform(src[mask].reshape(-1, 1, 2), H).reshape(-1, 2)
    galat = float(np.linalg.norm(proyeksi - dst[mask], axis=1).mean()) if mask.any() else None
    hasil.update(inlier=int(mask.sum()), mask=mask, poly=poly, galat=galat)
    hasil['found'] = ok and mask.sum() >= MIN_INLIER
    return hasil


def audit(model, fitur_rak, metode='sift'):
    # semua buku dicari; satu lokasi hanya untuk satu buku (inlier terbanyak menang)
    hasil = {i: cocokkan(m[metode], fitur_rak) for i, m in model.items()}
    terpakai = []
    for i in sorted(hasil, key=lambda i: -hasil[i]['inlier']):
        r = hasil[i]
        if not r['found']:
            continue
        cx, cy = r['poly'].mean(0)
        if any(cv2.pointPolygonTest(p.reshape(-1, 1, 2), (float(cx), float(cy)), False) >= 0 for p in terpakai):
            r['found'] = False
            continue
        terpakai.append(r['poly'].astype(np.float32))
    return hasil


def tandai(img, poly, label=None):
    out = (img * 0.45).astype(np.uint8)
    if poly is None:
        return out
    p = np.int32(poly)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [p], 255)
    out[mask > 0] = img[mask > 0]
    cv2.polylines(out, [p], True, (0, 200, 255), 4, cv2.LINE_AA)
    if label:
        x, y = p[:, 0].min(), max(30, p[:, 1].min() - 12)
        cv2.putText(out, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)
    return out


def gambar_match(spine, scene_img, h, maks=80):
    tinggi = scene_img.shape[0]
    s = tinggi / spine.shape[0]
    ref = cv2.resize(spine, None, fx=s, fy=s)
    canvas = np.hstack([ref, np.full((tinggi, 20, 3), 245, np.uint8), scene_img])
    geser = ref.shape[1] + 20
    if h['mask'] is None:
        return canvas
    rng = np.random.default_rng(0)
    for inlier, warna in ((False, (80, 80, 230)), (True, (60, 190, 60))):
        idx = np.where(h['mask'] == inlier)[0]
        for i in rng.permutation(idx)[:maks]:
            a = (int(h['src'][i][0] * s), int(h['src'][i][1] * s))
            b = (int(h['dst'][i][0] + geser), int(h['dst'][i][1]))
            cv2.line(canvas, a, b, warna, 1, cv2.LINE_AA)
    if h['found']:
        cv2.polylines(canvas, [(h['poly'] + [geser, 0]).astype(np.int32)], True, (0, 200, 255), 3)
    return canvas


def posisi(poly, lebar):
    cx = float(np.mean(poly[:, 0])) / lebar
    return 'sisi kiri' if cx < 0.36 else ('bagian tengah' if cx < 0.64 else 'sisi kanan')
