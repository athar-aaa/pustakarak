# Segmentasi punggung buku (v3), sama dengan di notebook Colab.
import cv2
import numpy as np

from rak import ke_abu


def sudut(lines):
    return np.degrees(np.arctan2(lines[:, 3] - lines[:, 1], lines[:, 2] - lines[:, 0])) % 180


def panjang(lines):
    return np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])


def beda_sudut(a, b):
    d = np.abs(a - b) % 180
    return np.minimum(d, 180 - d)


def hough(edges):
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=int(min(edges.shape) * 0.04), maxLineGap=10)
    return np.zeros((0, 4), np.float32) if lines is None else lines.reshape(-1, 4).astype(np.float32)


def canny(gray):
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)


def auto_canny(gray, valid):
    # ambang Canny ikut median kecerahan, jadi foto redup tetap dapat tepi
    b = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(b[valid > 0]))
    lo = min(max(10, int(0.67 * med)), 30)
    hi = min(max(int(1.33 * med), 2 * lo), 90)
    return cv2.Canny(b, lo, hi)


def arah_dominan(ang, ln, pusat, rentang):
    d = ((ang - pusat + 90) % 180) - 90
    m = np.abs(d) <= rentang
    if m.sum() < 3:
        return None
    hist, bins = np.histogram(d[m], bins=int(4 * rentang), range=(-rentang, rentang), weights=ln[m])
    hist = np.convolve(hist, np.ones(3) / 3, mode='same')
    i = int(np.argmax(hist))
    pilih = m & (np.abs(d - (bins[i] + bins[i + 1]) / 2) <= 1.5)
    return float((pusat + np.average(d[pilih], weights=ln[pilih])) % 180)


def titik_hilang(lines, N):
    if len(lines) < 6:
        return None
    p1 = np.c_[lines[:, :2], np.ones(len(lines))] @ N.T
    p2 = np.c_[lines[:, 2:], np.ones(len(lines))] @ N.T
    L = np.cross(p1, p2)
    L /= np.linalg.norm(L[:, :2], axis=1, keepdims=True) + 1e-12
    w = panjang(lines)
    return np.linalg.svd(L * (w / w.max())[:, None])[2][-1]


def affine_lurus(arah_v, arah_h):
    dv = np.array([np.cos(np.radians(arah_v)), np.sin(np.radians(arah_v))])
    dh = np.array([np.cos(np.radians(arah_h)), np.sin(np.radians(arah_h))])
    dv = -dv if dv[1] < 0 else dv
    dh = -dh if dh[0] < 0 else dh
    M = np.eye(3)
    M[:2, :2] = np.linalg.inv(np.c_[dh, dv])
    return M


def homografi_wajar(H, w, h):
    q = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ H.T
    if np.any(q[:, 2] <= 0.2) or np.any(q[:, 2] >= 5):
        return False
    pts = (q[:, :2] / q[:, 2:]).astype(np.float32)
    return 0.4 * w * h <= cv2.contourArea(pts) <= 2.5 * w * h and cv2.isContourConvex(pts.reshape(-1, 1, 2))


def rektifikasi(gray, lines):
    h, w = gray.shape
    ang, ln = sudut(lines), panjang(lines)
    arah_v = arah_dominan(ang, ln, 90, 50)
    if arah_v is None:
        return np.eye(3), 'tanpa'
    arah_h = arah_dominan(ang, ln, (arah_v + 90) % 180, 30) or (arah_v + 90) % 180

    # coba homografi dari dua titik hilang (untuk foto miring)
    s = 2 / max(w, h)
    N = np.array([[s, 0, -w * s / 2], [0, s, -h * s / 2], [0, 0, 1]])
    fv = lines[beda_sudut(ang, arah_v) <= 5]
    fh = lines[(beda_sudut(ang, arah_h) <= 5) & (ln >= 0.15 * w)]
    vv, vh = titik_hilang(fv, N), titik_hilang(fh, N)
    if vv is not None and vh is not None:
        l_inf = np.cross(vv, vh)
        if abs(l_inf[2]) > 1e-9:
            l_inf = l_inf / l_inf[2]
            if 0.02 < np.linalg.norm(l_inf[:2]) < 0.6:
                Hp = np.eye(3)
                Hp[2] = l_inf
                H = np.linalg.inv(N) @ Hp @ N
                if homografi_wajar(H, w, h):
                    p1 = cv2.perspectiveTransform(lines[:, :2].reshape(-1, 1, 2), H).reshape(-1, 2)
                    p2 = cv2.perspectiveTransform(lines[:, 2:].reshape(-1, 1, 2), H).reshape(-1, 2)
                    L2 = np.c_[p1, p2]
                    a2, l2 = sudut(L2), panjang(L2)
                    v2 = arah_dominan(a2, l2, arah_v, 15) or arah_v
                    h2 = arah_dominan(a2, l2, arah_h, 15) or arah_h
                    return affine_lurus(v2, h2) @ H, 'homografi'
    return affine_lurus(arah_v, arah_h), 'affine'


def muat_kanvas(H, w, h, max_side=1600):
    c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    x0, y0 = c.min(0)
    x1, y1 = c.max(0)
    s = min(1.0, max_side / max(x1 - x0, y1 - y0))
    T = np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1]])
    return T @ H, (int(np.ceil((x1 - x0) * s)), int(np.ceil((y1 - y0) * s)))


def peta_tepi(gray, valid, arah):
    # arah='v' -> tepi garis vertikal, arah='h' -> tepi garis horizontal
    e = auto_canny(gray, valid)
    g = gray.astype(np.float32)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    if arah == 'v':
        e[gx <= 1.2 * gy] = 0
    else:
        e[gy <= 1.2 * gx] = 0
    e[cv2.erode(valid, np.ones((9, 9), np.uint8)) == 0] = 0
    return e


def cari_papan(htepi, vtepi, valid):
    h, w = htepi.shape
    e = cv2.dilate(htepi, np.ones((9, 1), np.uint8))
    prof = (e > 0).sum(1) / np.maximum((valid > 0).sum(1), 1)
    prof[(valid > 0).sum(1) < 0.3 * w] = 0
    ve = cv2.dilate(vtepi, np.ones((1, 3), np.uint8)) > 0

    def kepadatan(y0, y1):
        roi = ve[max(0, y0):max(1, min(h, y1))]
        return float(roi.any(0).mean()) if roi.size else 0.0

    papan = []
    for y in range(2, h - 2):
        if prof[y] < 0.25 or prof[y] != prof[y - 2:y + 3].max():
            continue
        atas = kepadatan(y - int(0.06 * h), y - 4)       # di atas papan ada buku
        bawah = kepadatan(y + 4, y + int(0.03 * h))      # muka papan polos
        if atas >= 0.25 and bawah < 0.5 * atas and (not papan or y - papan[-1] >= 0.05 * h):
            papan.append(float(y))
    return papan


def cari_tiang(lines, papan, w, h):
    ang = sudut(lines)
    V = lines[np.abs(ang - 90) <= 6]
    tiang = []
    if len(V) == 0:
        return tiang
    xs = (V[:, 0] + V[:, 2]) / 2
    ya, yb = np.minimum(V[:, 1], V[:, 3]), np.maximum(V[:, 1], V[:, 3])
    urut = np.argsort(xs)
    grup = [[urut[0]]]
    for a, b in zip(urut[:-1], urut[1:]):
        if xs[b] - xs[a] > 0.006 * w:
            grup.append([])
        grup[-1].append(b)
    for g in grup:
        x, atas, bawah = np.mean(xs[g]), ya[g].min(), yb[g].max()
        lewat_papan = any(atas < y - 0.04 * h and bawah > y + 0.04 * h for y in papan)
        if (lewat_papan or bawah - atas >= 0.9 * h) and (x < 0.3 * w or x > 0.7 * w):
            tiang.append(float(x))
    return tiang


def puncak(sinyal, ambang, jarak):
    # puncak lokal di atas ambang, lalu NMS: dalam jarak `jarak` hanya yang tertinggi
    p = [i for i in range(1, len(sinyal) - 1)
         if sinyal[i] >= ambang and sinyal[i] >= sinyal[i - 1] and sinyal[i] >= sinyal[i + 1]]
    p.sort(key=lambda i: -sinyal[i])
    kept = []
    for i in p:
        if all(abs(i - k) >= jarak for k in kept):
            kept.append(i)
    return sorted(kept)


def sinyal_garis(vtepi, t):
    # v2: fraksi baris yang punya tepi vertikal di tiap kolom
    y0 = t['top'] + 0.2 * (t['y1'] - t['top'])
    roi = cv2.dilate(vtepi[int(y0):int(t['y1']) - 2, int(t['x0']):int(t['x1'])], np.ones((1, 3), np.uint8))
    return np.convolve((roi > 0).mean(0), np.ones(3) / 3, mode='same')


def sinyal_sobel(gray, t):
    y0 = t['top'] + 0.2 * (t['y1'] - t['top'])
    roi = gray[int(y0):int(t['y1']) - 2, int(t['x0']):int(t['x1'])].astype(np.float32)
    gx = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1))
    prof = np.where(gx > 1.5 * gy, gx, 0).mean(0)
    prof = np.convolve(prof, np.ones(5) / 5, mode='same')
    return prof / (np.percentile(prof, 95) + 1e-6)


def sinyal_warna(lab, t, lebar):
    y0 = t['top'] + 0.2 * (t['y1'] - t['top'])
    roi = lab[int(y0):int(t['y1']) - 2, int(t['x0']):int(t['x1'])].astype(np.float32)
    kolom = roi.mean(0)                       # warna rata-rata tiap kolom
    k = max(3, int(lebar / 2))
    out = np.zeros(len(kolom))
    for x in range(k, len(kolom) - k):
        out[x] = np.linalg.norm(kolom[x - k:x].mean(0) - kolom[x + 1:x + k + 1].mean(0))
    return out / (np.percentile(out, 95) + 1e-6)


def batas_v2(sig, t, min_w, **_):
    return puncak(sig['garis'], 0.5, min_w)


def batas_v3(sig, t, min_w, ambang=0.8, bobot=(0.4, 0.3, 0.3)):
    gab = bobot[0] * np.clip(sig['garis'] / 0.5, 0, 1.5) + bobot[1] * np.clip(sig['sobel'], 0, 1.5) \
        + bobot[2] * np.clip(sig['warna'], 0, 1.5)
    gab = np.convolve(gab, np.ones(3) / 3, mode='same')
    xs = puncak(gab, ambang, min_w)
    # aturan lebar: potongan yang terlalu lebar dibelah di puncak terkuat di dalamnya
    if len(xs) >= 3:
        med = np.median(np.diff(xs))
        hasil = [xs[0]]
        for a, b in zip(xs[:-1], xs[1:]):
            if b - a > 1.8 * med:
                dalam = gab[int(a + min_w):int(b - min_w)]
                if len(dalam) and dalam.max() >= 0.6 * ambang:
                    hasil.append(int(a + min_w + np.argmax(dalam)))
            hasil.append(b)
        xs = hasil
    sig['gabungan'] = gab
    return xs


def segmentasi(img, versi='v3', **param):
    gray0 = ke_abu(img)
    h0, w0 = gray0.shape
    lines0 = hough(canny(gray0))
    H, mode = rektifikasi(gray0, lines0)
    arah = arah_dominan(sudut(lines0), panjang(lines0), 90, 50) if len(lines0) else None
    sudut_spine = 0.0 if arah is None else ((arah - 90 + 90) % 180) - 90
    H, (rw, rh) = muat_kanvas(H, w0, h0)
    g = cv2.warpPerspective(gray0, H, (rw, rh))
    lab = cv2.warpPerspective(cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB), H, (rw, rh))
    valid = cv2.warpPerspective(np.full((h0, w0), 255, np.uint8), H, (rw, rh))
    edges = canny(g)
    edges[cv2.erode(valid, np.ones((9, 9), np.uint8)) == 0] = 0
    lines = hough(edges)
    vtepi = peta_tepi(g, valid, 'v')
    papan = cari_papan(peta_tepi(g, valid, 'h'), vtepi, valid)
    tiang = cari_tiang(lines, papan, rw, rh)

    kolom = np.where(valid.max(0) > 0)[0]
    x0 = max([x for x in tiang if x < rw / 2], default=float(kolom[0]))
    x1 = min([x for x in tiang if x > rw / 2], default=float(kolom[-1]))
    min_w = max(10.0, 0.015 * (x1 - x0))

    potong = [0.0] + papan + [float(rh)]
    tingkat = []
    for a, b in zip(potong[:-1], potong[1:]):
        isi = (valid[int(a):int(b), int(x0):int(x1)] > 0).mean()      # bagian hitam hasil warp tidak dihitung
        if b - a >= 0.15 * rh and isi >= 0.6:
            tingkat.append({'y0': a, 'y1': b, 'x0': x0, 'x1': x1})
    # pita di bawah papan terakhir biasanya rak berikutnya yang cuma kelihatan sebagian (foto miring).
    # buang kalau jauh lebih pendek dari tingkat lain.
    if papan and len(tingkat) >= 2 and tingkat[-1]['y0'] >= papan[-1] - 1:
        tinggi_lain = np.median([t['y1'] - t['y0'] for t in tingkat[:-1]])
        if tingkat[-1]['y1'] - tingkat[-1]['y0'] < 0.7 * tinggi_lain:
            tingkat.pop()

    ve = cv2.dilate(vtepi, np.ones((1, 3), np.uint8)) > 0
    V = lines[np.abs(sudut(lines) - 90) <= 6] if len(lines) else np.zeros((0, 4))
    kandidat, info = [], []
    for ti, t in enumerate(tingkat):
        # bawah tingkat: baris terakhir yang masih ramai tepi vertikal
        rows = ve[int(t['y0']):int(t['y1']), int(x0):int(x1)].mean(1)
        if len(rows) and rows.max() > 0:
            padat = np.where(rows >= 0.35 * np.percentile(rows, 90))[0]
            if len(padat) and padat[-1] + 2 >= 0.5 * (t['y1'] - t['y0']):
                t['y1'] = t['y0'] + padat[-1] + 2
        # atas buku: persentil 15 ujung atas garis vertikal panjang
        ya = np.clip(np.minimum(V[:, 1], V[:, 3]), t['y0'], t['y1'])
        yb = np.clip(np.maximum(V[:, 1], V[:, 3]), t['y0'], t['y1'])
        xm = (V[:, 0] + V[:, 2]) / 2
        m = (xm > x0) & (xm < x1) & (yb - ya > 0.25 * (t['y1'] - t['y0']))
        t['top'] = float(np.percentile(ya[m], 15)) if m.sum() >= 3 else t['y0']
        t['top'] = min(t['top'], t['y1'] - 0.3 * (t['y1'] - t['y0']))

        sig = {'garis': sinyal_garis(vtepi, t)}
        if versi == 'v3':
            sig['sobel'] = sinyal_sobel(g, t)
            sig['warna'] = sinyal_warna(lab, t, min_w)
            xs = batas_v3(sig, t, min_w, **param)
        else:
            xs = batas_v2(sig, t, min_w)
        xs = [x0 + x for x in xs]
        if not xs or xs[0] - x0 >= min_w:
            xs.insert(0, x0)
        if xs[-1] < x1 - min_w:
            xs.append(x1)
        t['bounds'], t['sinyal'] = xs, sig

        urutan = 0
        for xa, xb in zip(xs[:-1], xs[1:]):
            if not (min_w <= xb - xa <= 0.22 * (x1 - x0)):
                continue
            roi = edges[int(t['top']):int(t['y1']), int(xa):int(xb)]
            if roi.size == 0 or (roi > 0).mean() < 0.015:      # celah kosong
                continue
            urutan += 1
            box = np.float32([[xa, t['top']], [xb, t['top']], [xb, t['y1']], [xa, t['y1']]])
            kandidat.append(cv2.perspectiveTransform(box.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2))
            info.append({'tier': ti, 'order': urutan})
    return {'mode': mode, 'sudut': float(sudut_spine), 'H': H, 'rect': g, 'edges': edges, 'papan': papan, 'tingkat': tingkat,
            'kandidat': kandidat, 'info': info}


def lokasi_di_peta(seg, poly):
    # titik tengah buku di foto -> tingkat dan dua garis batas di citra yang sudah diluruskan
    c = cv2.perspectiveTransform(np.float32(poly).mean(0).reshape(1, 1, 2), seg['H']).reshape(2)
    for t in seg['tingkat']:
        if t['y0'] - 20 <= c[1] <= t['y1'] + 20:
            for xa, xb in zip(t['bounds'][:-1], t['bounds'][1:]):
                if xa <= c[0] <= xb:
                    return t, xa, xb
    return None


def gambar_peta(seg, poly=None):
    vis = cv2.cvtColor(seg['rect'], cv2.COLOR_GRAY2BGR)
    tebal = max(2, vis.shape[1] // 450)
    for y in seg['papan']:
        cv2.line(vis, (0, int(y)), (vis.shape[1], int(y)), (90, 200, 90), tebal, cv2.LINE_AA)
    for t in seg['tingkat']:
        for x in t['bounds']:
            cv2.line(vis, (int(x), int(t['top'])), (int(x), int(t['y1'])), (60, 60, 230), tebal, cv2.LINE_AA)
    if poly is not None:
        hit = lokasi_di_peta(seg, poly)
        if hit:
            t, xa, xb = hit
            for x in (xa, xb):
                cv2.line(vis, (int(x), int(t['top'])), (int(x), int(t['y1'])), (230, 220, 40), tebal + 2, cv2.LINE_AA)
        else:
            p = cv2.perspectiveTransform(np.float32(poly).reshape(-1, 1, 2), seg['H']).astype(np.int32)
            cv2.polylines(vis, [p], True, (230, 220, 40), tebal + 2, cv2.LINE_AA)
    return vis
