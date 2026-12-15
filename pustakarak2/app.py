import base64
import html
import json
import os
import pickle
import time
from urllib.parse import urlencode

import cv2
import numpy as np
import streamlit as st

import rak
import seg as sg

DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(DIR, 'model2')
FONT = os.path.join(DIR, 'static')

KAMERA = [
    {'id': 'rak-a-1', 'label': 'Rak A, tingkat 1 (atas)', 'rack': 'A', 'tier': 1, 'awal': 'rak buku tingkat 1'},
    {'id': 'rak-a-2', 'label': 'Rak A, tingkat 2 (bawah)', 'rack': 'A', 'tier': 2, 'awal': 'rak buku tingkat 2'},
]

st.set_page_config(page_title='Pustaka Rak', layout='wide')


# data
@st.cache_resource
def muat():
    with open(f'{MODEL}/features2.pkl', 'rb') as f:
        model = pickle.load(f)
    books = {b['id']: b for b in json.load(open(f'{MODEL}/books.json', encoding='utf-8'))['books']}
    meta = json.load(open(os.path.join(DIR, 'metadata.json'), encoding='utf-8'))
    for b in books.values():
        m = meta['books'].get(b['slug'], {})
        b.update({k: m.get(k) for k in ('subtitle', 'publisher', 'edition', 'language', 'year_label')})
        b['genre'] = m.get('genre') or b.get('genre')
        b['year'] = m.get('year')
        b['synopsis'] = m.get('synopsis') or b.get('synopsis')
    return model, books, meta['genres']


@st.cache_resource
def kamera_state():
    # foto terbaru tiap kamera, dipakai bersama oleh semua pengunjung (seperti server)
    return {c['id']: {'sumber': c['awal'], 'diganti': None} for c in KAMERA}


@st.cache_resource(max_entries=12)
def analisis(sumber):
    img = gambar(f'{MODEL}/contoh/{sumber}.jpg')
    kecil = rak.perkecil(img)
    fitur = rak.ekstrak(rak.ke_abu(kecil), 'sift')
    return {'img': kecil, 'fitur': fitur, 'seg': sg.segmentasi(kecil), 'audit': rak.audit(model, fitur)}


@st.cache_data
def gambar(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def data_url(img, max_side=1400, q=82):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()


@st.cache_data
def sampul(slug, lebar=340):
    return data_url(gambar(f'{MODEL}/covers/{slug}.jpg'), max_side=int(lebar * 1.5), q=80)


@st.cache_data
def css():
    def font(nama, file, weight, style='normal'):
        path = os.path.join(FONT, file)
        if not os.path.exists(path):
            return ''
        b64 = base64.b64encode(open(path, 'rb').read()).decode()
        return (f'@font-face {{ font-family: "{nama}"; src: url(data:font/woff2;base64,{b64}) format("woff2"); '
                f'font-weight: {weight}; font-style: {style}; font-display: swap; }}\n')
    fonts = (font('Fraunces', 'fraunces-latin-400-normal.woff2', 400)
             + font('Fraunces', 'fraunces-latin-600-normal.woff2', 600)
             + font('Fraunces', 'fraunces-latin-400-italic.woff2', 400, 'italic')
             + font('Plex', 'ibm-plex-sans-latin-400-normal.woff2', 400)
             + font('Plex', 'ibm-plex-sans-latin-500-normal.woff2', 500)
             + font('Plex', 'ibm-plex-sans-latin-600-normal.woff2', 600)
             + font('PlexMono', 'ibm-plex-mono-latin-400-normal.woff2', 400))
    return '<style>' + fonts + open(os.path.join(DIR, 'style.css'), encoding='utf-8').read() + '</style>'


def html_md(teks):
    # rapatkan html supaya tidak dibaca markdown sebagai blok kode
    st.markdown(''.join(baris.strip() for baris in teks.splitlines()), unsafe_allow_html=True)


def esc(x):
    return html.escape(str(x))


def sort_key(title):
    t = title.lower()
    for a in ('the ', 'a ', 'an '):
        if t.startswith(a):
            return t[len(a):]
    return t


def link(**ubah):
    q = {k: v for k, v in ubah.items() if v not in (None, '')}
    return '?' + urlencode(q) if q else '?'


model, books, genres = muat()
kam = kamera_state()
qp = st.query_params
halaman = qp.get('p', 'katalog')

st.markdown(css(), unsafe_allow_html=True)
html_md(f"""
<header class="masthead"><div class="masthead-inner">
  <a class="wordmark" href="?" target="_self">Pustaka<span>Rak</span></a>
  <p class="tagline">Katalog perpustakaan yang tahu di rak mana bukunya berdiri.</p>
  <nav class="nav">
    <a href="?" target="_self" class="{'on' if halaman in ('katalog', 'buku') else ''}">Katalog</a>
    <a href="?p=kamera" target="_self" class="{'on' if halaman == 'kamera' else ''}">Kamera rak</a>
  </nav>
</div></header>
""")


# katalog
def halaman_katalog():
    q = qp.get('q', '')
    huruf = qp.get('huruf', '')
    genre = qp.get('genre', '')

    kiri, kanan = st.columns([1.9, 1])
    kiri.markdown('<div class="cat-head-left"><p class="kicker">Koleksi</p><div class="h1">Semua buku</div></div>',
                  unsafe_allow_html=True)
    with kanan:
        baru = st.text_input('Cari judul atau penulis', value=q, placeholder='Cari judul atau penulis',
                             label_visibility='collapsed')
    if baru != q:
        if baru:
            st.query_params['q'] = baru
        else:
            del st.query_params['q']
        st.rerun()

    semua = sorted(books.values(), key=lambda b: sort_key(b['title']))
    ada_huruf = {sort_key(b['title'])[:1].upper() for b in semua}
    alpha = [f'<a href="{link(q=q, genre=genre)}" target="_self" class="all {"on" if not huruf else ""}">Semua</a>']
    for L in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        if L in ada_huruf:
            alpha.append(f'<a href="{link(q=q, genre=genre, huruf=L)}" target="_self" class="{"on" if L == huruf else ""}">{L}</a>')
        else:
            alpha.append(f'<span>{L}</span>')
    chips = []
    for g in genres:
        n = sum(1 for b in semua if b['genre'] == g)
        if not n:
            continue
        target = '' if genre == g else g
        chips.append(f'<a href="{link(q=q, huruf=huruf, genre=target)}" target="_self" '
                     f'class="{"on" if genre == g else ""}">{esc(g)}<span>{n}</span></a>')

    daftar = [b for b in semua
              if (not q or q.lower() in b['title'].lower() or q.lower() in b['author'].lower())
              and (not huruf or sort_key(b['title'])[:1].upper() == huruf)
              and (not genre or b['genre'] == genre)]
    reset = '<a class="linkish" href="?" target="_self">Hapus saringan</a>' if (q or huruf or genre) else ''
    kartu = ''.join(f"""
<a class="card" href="{link(p='buku', id=b['id'])}" target="_self">
  <div class="cover"><img src="{sampul(b['slug'])}" alt="Sampul {esc(b['title'])}"></div>
  <p class="t">{esc(b['title'])}</p><p class="a">{esc(b['author'])}</p><p class="g">{esc(b['genre'] or '')}</p>
</a>""" for b in daftar)
    kosong = '' if daftar else '<p class="empty">Tidak ada buku yang cocok dengan saringan ini.</p>'
    html_md(f"""
<div class="filters"><div class="alpha">{''.join(alpha)}</div><div class="genres">{''.join(chips)}</div></div>
<p class="result-line"><span>{len(daftar)} dari {len(books)} buku</span>{reset}</p>
<div class="grid">{kartu}</div>{kosong}
""")


# detail buku dan hasil cari di rak
TAB_NOTE = {
    'result': 'Foto terbaru dari kamera rak. Area buku hasil homografi RANSAC dibiarkan terang, sisanya digelapkan.',
    'map': 'Hasil segmentasi klasik: foto diluruskan (rektifikasi), papan rak dideteksi dari garis horizontal panjang, '
           'lalu garis batas punggung buku (merah) dari gabungan garis tepi, proyeksi Sobel, dan perubahan warna. '
           'Garis cyan mengapit buku yang dicari.',
    'matches': 'Kiri: punggung buku referensi. Kanan: foto rak. Garis hijau adalah pasangan fitur SIFT yang lolos RANSAC '
               '(inlier), garis merah tipis adalah pasangan yang ditolak.',
}


def tetangga(book_id, poly, a):
    H = a['seg']['H']
    tinggi = a['seg']['rect'].shape[0]

    def pusat(p):
        return cv2.perspectiveTransform(np.float32(p).mean(0).reshape(1, 1, 2), H).reshape(2)

    t = pusat(poly)
    lain = []
    for i, r in a['audit'].items():
        if i == book_id or not r['found']:
            continue
        c = pusat(r['poly'])
        if abs(c[1] - t[1]) <= 0.25 * tinggi:      # hanya buku di tingkat yang sama
            lain.append((float(c[0]), i))
    kiri = max((o for o in lain if o[0] < t[0]), default=None)
    kanan = min((o for o in lain if o[0] > t[0]), default=None)
    return (books[kiri[1]]['title'] if kiri else None), (books[kanan[1]]['title'] if kanan else None)


def halaman_buku():
    try:
        book_id = int(qp.get('id'))
        b = books[book_id]
    except (TypeError, ValueError, KeyError):
        st.markdown('<p class="empty">Buku tidak ditemukan di katalog.</p>', unsafe_allow_html=True)
        return
    tahun = None
    if b.get('year'):
        label = b.get('year_label')
        tahun = f"{b['year']}" + (f' ({label.lower()})' if label and label != 'Terbit' else '')
    elif (b.get('year_label') or '').startswith('Ditulis'):
        tahun = b['year_label']

    def baris(label, nilai):
        isi = esc(nilai) if nilai else '<span class="muted">tidak tercantum</span>'
        return f'<dt>{label}</dt><dd>{isi}</dd>'

    cari = qp.get('cari') == '1'
    sub = f'<p class="subtitle">{esc(b["subtitle"])}</p>' if b.get('subtitle') else ''
    html_md(f"""
<a class="back" href="?" target="_self">Kembali ke katalog</a>
<article class="detail">
  <div class="detail-cover"><img src="{sampul(b['slug'], 500)}" alt="Sampul {esc(b['title'])}"></div>
  <div class="detail-body">
    <p class="kicker">{esc(b['genre'] or '')}</p>
    <div class="h1">{esc(b['title'])}</div>
    {sub}
    <p class="byline">{esc(b['author'])}</p>
    <dl class="meta">{baris('Penerbit', b.get('publisher'))}{baris('Tahun terbit', tahun)}{baris('Edisi', b.get('edition'))}{baris('Bahasa', b.get('language'))}{baris('Status', 'Tersedia')}</dl>
    <div class="h3">Sinopsis</div>
    <p class="synopsis">{esc(b.get('synopsis') or '')}</p>
    <div class="locate-bar">
      <a class="primary" href="{link(p='buku', id=book_id, cari=1)}" target="_self">{'Cari lagi' if cari else 'Cari buku ini di rak'}</a>
      <span class="muted small">Foto dari kamera tiap rak dicocokkan dengan punggung buku ini (SIFT + RANSAC).</span>
    </div>
  </div>
</article>
""")
    if cari:
        hasil_cari(book_id, qp.get('tab', 'result'))


def stat(k, v):
    return f'<div><dt>{k}</dt><dd>{esc(v)}</dd></div>'


def hasil_cari(book_id, tab):
    semua = {c['id']: analisis(kam[c['id']]['sumber']) for c in KAMERA}
    t0 = time.perf_counter()
    dicek, best = [], None
    for c in KAMERA:
        a = semua[c['id']]
        h = rak.cocokkan(model[book_id]['sift'], a['fitur'])
        dicek.append((c, h['inlier']))
        if h['found'] and (best is None or h['inlier'] > best[1]['inlier']):
            best = (c, h, a)
    total = (time.perf_counter() - t0) * 1000

    if best is None:
        html_md(f"""
<section class="found"><div class="verdict miss">
  <div class="h2">Buku tidak terlihat di kamera rak mana pun</div>
  <p>Kemungkinan sedang dipinjam, diletakkan di tempat lain, atau tertutup buku lain. Jumlah pasangan fitur yang lolos RANSAC di tiap kamera ada di bawah.</p>
</div><dl class="stats">{''.join(stat(c['label'], f'{n} inlier') for c, n in dicek)}</dl></section>
""")
        return

    c, h, a = best
    kiri, kanan = tetangga(book_id, h['poly'], a)
    if kiri and kanan:
        dekat = f'Letaknya di antara {kiri} (kiri) dan {kanan} (kanan).'
    elif kiri:
        dekat = f'Letaknya di sebelah kanan {kiri}.'
    elif kanan:
        dekat = f'Letaknya di sebelah kiri {kanan}.'
    else:
        dekat = ''
    if tab == 'map':
        img = sg.gambar_peta(a['seg'], h['poly'])
    elif tab == 'matches':
        img = rak.gambar_match(gambar(f"{MODEL}/spines/{books[book_id]['slug']}.jpg"), a['img'], h)
    else:
        tab = 'result'
        img = rak.tandai(a['img'], h['poly'])
    tabs = ''.join(f'<a href="{link(p="buku", id=book_id, cari=1, tab=k)}" target="_self" class="{"on" if k == tab else ""}">{n}</a>'
                   for k, n in (('result', 'Foto rak'), ('map', 'Peta punggung buku'), ('matches', 'Pencocokan fitur')))
    lain = ', '.join(f'{n} inlier' for k, n in dicek if k['id'] != c['id']) or '-'
    galat = f"{h['galat']:.1f} px" if h['galat'] is not None else '-'
    stats = (stat('Kamera', c['label'])
             + stat('Inlier RANSAC', f"{h['inlier']} dari {h['good']}")
             + stat('Rasio inlier', f"{round(100 * h['inlier'] / max(h['good'], 1))}%")
             + stat('Galat reproyeksi', galat)
             + stat('Keypoint rak / referensi', f"{len(a['fitur']['pts'])} / {len(model[book_id]['sift']['pts'])}")
             + stat('Waktu pencarian', f'{round(total)} ms')
             + stat('Rektifikasi', f"{a['seg']['mode']}, {a['seg']['sudut']:.1f}°")
             + stat('Kamera lain', lain))
    html_md(f"""
<section class="found">
  <div class="verdict">
    <div class="h2">Ada di <em>Rak {c['rack']}, tingkat {c['tier']}</em>, {rak.posisi(h['poly'], a['img'].shape[1])}.</div>
    <p>{esc(dekat)}</p>
  </div>
  <div class="tabs">{tabs}</div>
  <figure class="stage"><img src="{data_url(img)}" alt="Hasil pencarian"></figure>
  <p class="tab-note muted small">{TAB_NOTE[tab]}</p>
  <dl class="stats">{stats}</dl>
</section>
""")


# kamera rak
def halaman_kamera():
    html_md("""
<div class="page-head">
  <p class="kicker">Untuk pustakawan</p>
  <div class="h1">Kamera rak</div>
  <p class="lede">Setiap tingkat rak punya satu kamera yang memotret raknya. Saat pengunjung mencari buku, foto terbaru dari semua kamera ini yang diperiksa. Untuk demo dan eksperimen, foto kamera bisa diganti dengan foto lain dari dataset (misalnya versi redup, miring, atau flash).</p>
</div>
""")
    contoh = sorted(f[:-4] for f in os.listdir(f'{MODEL}/contoh'))
    for c in KAMERA:
        s = kam[c['id']]
        a = analisis(s['sumber'])
        ketemu = sum(r['found'] for r in a['audit'].values())
        with st.container(key=f"cam_{c['id']}"):
            st.markdown('<div class="cam-top"></div>', unsafe_allow_html=True)
            kiri, kanan = st.columns([1.1, 1], gap='large')
            with kiri:
                html_md(f"""
<div class="pics">
  <figure><img src="{data_url(a['img'], 900)}" alt="Foto kamera {esc(c['label'])}"><figcaption>Foto kamera saat ini</figcaption></figure>
  <figure><img src="{data_url(sg.gambar_peta(a['seg']), 900)}" alt="Peta punggung buku"><figcaption>Peta punggung buku (segmentasi)</figcaption></figure>
</div>""")
            with kanan:
                diganti = f", diganti {s['diganti']}" if s['diganti'] else ''
                html_md(f"""
<p class="kicker">Rak {c['rack']}</p>
<div class="cam-title">{esc(c['label'])}</div>
<p class="muted small">Sumber foto: {esc(s['sumber'])}{diganti}</p>
<p class="facts muted">{ketemu} buku katalog terdeteksi. Segmentasi: {len(a['seg']['kandidat'])} kandidat punggung buku, rektifikasi {a['seg']['mode']} ({a['seg']['sudut']:.1f}°).</p>
""")
                pilih = st.selectbox('Ganti dengan foto dari dataset', contoh, index=contoh.index(s['sumber']),
                                     key=f"pilih_{c['id']}")
                st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
                if st.button('Perbarui foto rak', key=f"ganti_{c['id']}", type='primary'):
                    if pilih != s['sumber']:
                        s['sumber'] = pilih
                        s['diganti'] = time.strftime('%Y-%m-%d %H:%M')
                    st.rerun()
            st.markdown('<div class="cam-gap"></div>', unsafe_allow_html=True)


if halaman == 'kamera':
    halaman_kamera()
elif halaman == 'buku':
    halaman_buku()
else:
    halaman_katalog()

html_md("""
<div class="foot"><p class="muted small">Tugas akhir Computer Vision. Lokasi buku dicari dengan CV klasik: CLAHE, Canny + Hough, rektifikasi homografi, SIFT, ratio test, dan RANSAC. Tanpa deep learning dan tanpa OCR.</p></div>
""")
