import base64
import html
import json
import os
import pickle
import time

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


model, books, genres = muat()
kam = kamera_state()
ss = st.session_state
if 'q' in ss:
    ss.q = ss.q          # simpan isi pencarian saat pindah halaman

# keadaan halaman disimpan di session_state supaya klik tidak memuat ulang halaman
if 'hal' not in ss:
    qp = st.query_params
    ss.hal = qp.get('p', 'katalog')
    ss.bid = int(qp['id']) if str(qp.get('id', '')).isdigit() else None
    ss.cari = qp.get('cari') == '1'
    ss.tab = qp.get('tab', 'result')
    ss.huruf = ''
    ss.genre = ''
    ss.naik = 0


def buka(hal, bid=None, cari=False, tab='result'):
    pindah = (hal, bid) != (ss.hal, ss.bid)
    ss.hal, ss.bid, ss.cari, ss.tab = hal, bid, cari, tab
    if pindah:
        ss.naik += 1
    q = {'p': hal} if hal != 'katalog' else {}
    if bid is not None:
        q['id'] = bid
    if cari:
        q['cari'] = 1
        if tab != 'result':
            q['tab'] = tab
    st.query_params.from_dict(q)


def saring(**kw):
    for k, v in kw.items():
        ss[k] = v


def ke_atas():
    # gulir ke atas setiap pindah halaman
    if ss.naik:
        st.html(f"<script>/*{ss.naik}*/(function(){{var m=document.querySelector('[data-testid=\"stMain\"]');"
                "if(m)m.scrollTo(0,0);window.scrollTo(0,0);}})();</script>", unsafe_allow_javascript=True)


st.markdown(css(), unsafe_allow_html=True)
with st.container(key='mast'):
    with st.container(key='mast_in', horizontal=True, vertical_alignment='bottom', gap=None):
        st.button('Pustaka**Rak**', key='logo', type='tertiary', on_click=buka, args=('katalog',))
        st.markdown('<p class="tagline">Katalog perpustakaan yang tahu di rak mana bukunya berdiri.</p>',
                    unsafe_allow_html=True)
        with st.container(key='nav', horizontal=True, width='content', gap=None):
            st.button('Katalog', key='nav_kat', on_click=buka, args=('katalog',),
                      type='primary' if ss.hal in ('katalog', 'buku') else 'tertiary')
            st.button('Kamera rak', key='nav_cam', on_click=buka, args=('kamera',),
                      type='primary' if ss.hal == 'kamera' else 'tertiary')


# katalog
def halaman_katalog():
    with st.container(key='cat_head', horizontal=True, vertical_alignment='bottom', gap=None):
        st.markdown('<div class="cat-head-left"><p class="kicker">Koleksi</p><div class="h1">Semua buku</div></div>',
                    unsafe_allow_html=True)
        st.text_input('Cari judul atau penulis', key='q', placeholder='Cari judul atau penulis',
                      label_visibility='collapsed')
    q = ss.get('q', '').strip()
    huruf, genre = ss.huruf, ss.genre

    semua = sorted(books.values(), key=lambda b: sort_key(b['title']))
    ada_huruf = {sort_key(b['title'])[:1].upper() for b in semua}
    with st.container(key='filters'):
        with st.container(key='alpha', horizontal=True, gap=None):
            st.button('Semua', key='h_semua', type='primary' if not huruf else 'tertiary',
                      on_click=saring, kwargs={'huruf': ''})
            for L in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
                st.button(L, key=f'h_{L}', type='primary' if L == huruf else 'tertiary',
                          disabled=L not in ada_huruf, on_click=saring, kwargs={'huruf': L})
        with st.container(key='genres', horizontal=True, gap=None):
            for i, g in enumerate(genres):
                n = sum(1 for b in semua if b['genre'] == g)
                if n:
                    st.button(f'{g}&nbsp; `{n}`', key=f'g_{i}', type='primary' if genre == g else 'tertiary',
                              on_click=saring, kwargs={'genre': '' if genre == g else g})

    daftar = [b for b in semua
              if (not q or q.lower() in b['title'].lower() or q.lower() in b['author'].lower())
              and (not huruf or sort_key(b['title'])[:1].upper() == huruf)
              and (not genre or b['genre'] == genre)]
    with st.container(key='result_line', horizontal=True, vertical_alignment='center', gap=None):
        st.markdown(f'<p class="muted">{len(daftar)} dari {len(books)} buku</p>', unsafe_allow_html=True)
        if q or huruf or genre:
            st.button('Hapus saringan', key='reset', type='tertiary',
                      on_click=saring, kwargs={'q': '', 'huruf': '', 'genre': ''})

    if not daftar:
        st.markdown('<p class="empty">Tidak ada buku yang cocok dengan saringan ini.</p>', unsafe_allow_html=True)
        return
    with st.container(key='grid'):
        for b in daftar:
            with st.container(key=f"card_{b['id']}"):
                html_md(f"""
<div class="card">
  <div class="cover"><img src="{sampul(b['slug'])}" alt="Sampul {esc(b['title'])}"></div>
  <p class="t">{esc(b['title'])}</p><p class="a">{esc(b['author'])}</p><p class="g">{esc(b['genre'] or '')}</p>
</div>""")
                st.button(b['title'], key=f"buka_{b['id']}", on_click=buka, args=('buku', b['id']))


# detail buku dan hasil cari di rak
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
    b = books.get(ss.bid)
    if b is None:
        st.markdown('<p class="empty">Buku tidak ditemukan di katalog.</p>', unsafe_allow_html=True)
        return
    book_id = ss.bid
    tahun = None
    if b.get('year'):
        label = b.get('year_label')
        tahun = f"{b['year']}" + (f' ({label.lower()})' if label and label != 'Terbit' else '')
    elif (b.get('year_label') or '').startswith('Ditulis'):
        tahun = b['year_label']

    def baris(label, nilai):
        isi = esc(nilai) if nilai else '<span class="muted">tidak tercantum</span>'
        return f'<dt>{label}</dt><dd>{isi}</dd>'

    sub = f'<p class="subtitle">{esc(b["subtitle"])}</p>' if b.get('subtitle') else ''
    st.button('← Kembali ke katalog', key='back', type='tertiary', on_click=buka, args=('katalog',))
    kiri, kanan = st.columns([1, 2.2], gap='large')
    kiri.markdown(f'<div class="detail-cover"><img src="{sampul(b["slug"], 500)}" alt="Sampul {esc(b["title"])}"></div>',
                  unsafe_allow_html=True)
    with kanan:
        html_md(f"""
<div class="detail-body">
  <p class="kicker">{esc(b['genre'] or '')}</p>
  <div class="h1">{esc(b['title'])}</div>
  {sub}
  <p class="byline">{esc(b['author'])}</p>
  <dl class="meta">{baris('Penerbit', b.get('publisher'))}{baris('Tahun terbit', tahun)}{baris('Edisi', b.get('edition'))}{baris('Bahasa', b.get('language'))}{baris('Status', 'Tersedia')}</dl>
  <div class="h3">Sinopsis</div>
  <p class="synopsis">{esc(b.get('synopsis') or '')}</p>
</div>""")
        with st.container(key='locate'):
            st.button('Cari lagi' if ss.cari else 'Cari buku ini di rak', key='tombol_cari', type='primary',
                      on_click=buka, args=('buku', book_id, True, ss.tab))
    if ss.cari:
        hasil_cari(book_id, ss.tab)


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
  <p>Mungkin sedang dipinjam atau diletakkan di rak lain.</p>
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
</section>""")
    with st.container(key='tabs', horizontal=True, gap=None):
        for k, n in (('result', 'Foto rak'), ('map', 'Peta punggung buku'), ('matches', 'Pencocokan fitur')):
            st.button(n, key=f'tab_{k}', type='primary' if k == tab else 'tertiary',
                      on_click=buka, args=('buku', book_id, True, k))
    html_md(f"""
<figure class="stage"><img src="{data_url(img)}" alt="Hasil pencarian"></figure>
<dl class="stats">{stats}</dl>
""")


# kamera rak
def halaman_kamera():
    html_md("""
<div class="page-head">
  <p class="kicker">Untuk pustakawan</p>
  <div class="h1">Kamera rak</div>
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
  <figure><img src="{data_url(sg.gambar_peta(a['seg']), 900)}" alt="Peta punggung buku"><figcaption>Peta punggung buku</figcaption></figure>
</div>""")
            with kanan:
                diganti = f", diganti {s['diganti']}" if s['diganti'] else ''
                html_md(f"""
<p class="kicker">Rak {c['rack']}</p>
<div class="cam-title">{esc(c['label'])}</div>
<p class="muted small">Sumber foto: {esc(s['sumber'])}{diganti}</p>
<p class="facts muted">{ketemu} buku terdeteksi di foto ini.</p>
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


if ss.hal == 'kamera':
    halaman_kamera()
elif ss.hal == 'buku':
    halaman_buku()
else:
    halaman_katalog()

st.markdown('<div class="foot"></div>', unsafe_allow_html=True)
ke_atas()
