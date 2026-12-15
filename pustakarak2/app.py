import hashlib
import html
import json
import os
import pickle

import cv2
import numpy as np
import streamlit as st

import rak

DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(DIR, 'model2')

st.set_page_config(page_title='PustakaRak', page_icon=':material/menu_book:', layout='wide')

st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2.6rem; padding-bottom: 4rem;}
header[data-testid="stHeader"] {background: transparent;}
h1, h2, h3 {letter-spacing: -0.01em;}
.eyebrow {font-family: 'IBM Plex Mono', monospace; font-size: .72rem; letter-spacing: .14em;
          text-transform: uppercase; color: #8A867C; margin-bottom: .2rem;}
.brand {font-family: Fraunces, serif; font-size: 2.6rem; font-weight: 600; line-height: 1.1; margin: 0;}
.lead {color: #5F5B52; margin: .4rem 0 1.6rem; max-width: 640px;}
.rule {border: 0; border-top: 1px solid #E2DED3; margin: .4rem 0 1.4rem;}
.book-title {font-family: Fraunces, serif; font-size: 1.45rem; font-weight: 600; line-height: 1.25; margin: .9rem 0 .15rem;}
.book-author {color: #5F5B52; margin-bottom: .9rem;}
.meta {display: grid; grid-template-columns: 72px 1fr; row-gap: .3rem; font-size: .88rem; margin-bottom: .9rem;}
.meta span:nth-child(odd) {color: #8A867C;}
.synopsis {font-size: .88rem; color: #4A473F; line-height: 1.55;}
.status {display: flex; align-items: center; gap: .55rem; font-size: 1.05rem; margin-bottom: .9rem;}
.dot {width: 9px; height: 9px; border-radius: 50%; display: inline-block;}
.stats {display: flex; gap: 2.2rem; margin: 0 0 1rem; padding: .8rem 0; border-top: 1px solid #E2DED3;
        border-bottom: 1px solid #E2DED3;}
.stat b {display: block; font-family: 'IBM Plex Mono', monospace; font-weight: 400; font-size: 1.35rem;}
.stat span {font-size: .75rem; color: #8A867C;}
.cover-caption {font-size: .82rem; line-height: 1.35; margin: .35rem 0 1.4rem;}
.cover-caption small {color: #8A867C;}
.shelf-list {columns: 2; font-size: .88rem; line-height: 1.8;}
.shelf-list b {font-family: 'IBM Plex Mono', monospace; font-weight: 400; color: #8A867C; margin-right: .4rem;}
[data-testid="stImage"] img {border-radius: 4px;}
.footer {margin-top: 3rem; font-size: .75rem; color: #8A867C;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_model():
    with open(f'{MODEL}/features2.pkl', 'rb') as f:
        model = pickle.load(f)
    books = {b['id']: b for b in json.load(open(f'{MODEL}/books.json', encoding='utf-8'))['books']}
    return model, books


@st.cache_data
def gambar(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


@st.cache_resource(max_entries=5, show_spinner='Membaca foto rak...')
def analisis(key, _img, metode):
    kecil = rak.perkecil(_img)
    fitur = rak.ekstrak(rak.ke_abu(kecil), metode)
    return kecil, fitur, rak.audit(model, fitur, metode)


@st.cache_data
def sampul(path):
    # potong tengah ke rasio 2:3 supaya grid katalog rapi
    img = gambar(path)
    h, w = img.shape[:2]
    if h / w > 1.5:
        y = int((h - 1.5 * w) / 2)
        img = img[y:y + int(1.5 * w)]
    else:
        x = int((w - h / 1.5) / 2)
        img = img[:, x:x + int(h / 1.5)]
    return cv2.resize(img, (300, 450), interpolation=cv2.INTER_AREA)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def esc(x):
    return html.escape(str(x)) if x is not None else '-'


model, books = muat_model()
urut = sorted(books.values(), key=lambda b: b['title'].lower().removeprefix('the '))

# header
st.markdown("""
<div class="eyebrow">Perpustakaan · Rak A</div>
<div class="brand">PustakaRak</div>
<p class="lead">Pilih buku, lalu lihat letaknya di foto rak. Pencocokan memakai fitur SIFT/ORB,
ratio test, dan RANSAC, tanpa deep learning.</p>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1.3, 1.6, .7], gap='medium')
with c1:
    sumber = st.segmented_control('Foto rak', ['Contoh', 'Unggah', 'Kamera'], default='Contoh')
    foto = None
    if sumber == 'Unggah':
        up = st.file_uploader('Foto rak', type=['jpg', 'jpeg', 'png'], label_visibility='collapsed')
        if up:
            foto = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    elif sumber == 'Kamera':
        shot = st.camera_input('Foto rak', label_visibility='collapsed')
        if shot:
            foto = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    else:
        contoh = sorted(f[:-4] for f in os.listdir(f'{MODEL}/contoh'))
        pilih = st.selectbox('Pilih foto', contoh, index=contoh.index('rak buku tingkat 1 dan 2'),
                             label_visibility='collapsed', format_func=str.capitalize)
        foto = gambar(f'{MODEL}/contoh/{pilih}.jpg')
with c2:
    book_id = st.selectbox('Buku', [b['id'] for b in urut],
                           format_func=lambda i: f"{books[i]['title']} · {books[i]['author']}")
with c3:
    metode = st.segmented_control('Metode', ['SIFT', 'ORB'], default='SIFT') or 'SIFT'
    metode = metode.lower()

st.markdown('<hr class="rule">', unsafe_allow_html=True)

tab_cari, tab_rak, tab_katalog = st.tabs(['Cari buku', 'Isi rak', 'Katalog'])

# katalog (tidak butuh foto)
with tab_katalog:
    q = st.text_input('Cari', placeholder='Judul atau penulis', label_visibility='collapsed')
    daftar = [b for b in urut if q.lower() in (b['title'] + ' ' + b['author']).lower()]
    for start in range(0, len(daftar), 6):
        cols = st.columns(6, gap='medium')
        for col, b in zip(cols, daftar[start:start + 6]):
            with col:
                st.image(rgb(sampul(f"{MODEL}/covers/{b['cover']}")), width='stretch')
                st.markdown(f"<div class='cover-caption'>{esc(b['title'])}<br><small>{esc(b['author'])}</small></div>",
                            unsafe_allow_html=True)
    if not daftar:
        st.caption('Tidak ada buku yang cocok.')

if foto is None:
    with tab_cari:
        st.caption('Unggah atau ambil foto rak dulu.')
    with tab_rak:
        st.caption('Unggah atau ambil foto rak dulu.')
    st.stop()

key = hashlib.md5(foto.tobytes()).hexdigest() + metode
kecil, fitur, hasil_audit = analisis(key, foto, metode)

# cari buku
with tab_cari:
    b = books[book_id]
    h = rak.cocokkan(model[book_id][metode], fitur)
    kiri, kanan = st.columns([1, 2.4], gap='large')
    with kiri:
        st.image(rgb(sampul(f"{MODEL}/covers/{b['cover']}")), width='stretch')
        st.markdown(f"""
<div class="book-title">{esc(b['title'])}</div>
<div class="book-author">{esc(b['author'])}</div>
<div class="meta">
  <span>Genre</span><span>{esc(b.get('genre'))}</span>
  <span>Terbit</span><span>{esc(b.get('year'))}</span>
  <span>Rak</span><span>Tingkat {esc(b['shelf'])}</span>
</div>
<div class="synopsis">{esc(b.get('synopsis') or '')}</div>
""", unsafe_allow_html=True)
    with kanan:
        if h['found']:
            teks = f"Ada di {rak.posisi(h['poly'], kecil.shape[1])} foto"
            warna = '#1F5C3A'
        else:
            teks = 'Tidak ditemukan di foto ini'
            warna = '#B4532A'
        st.markdown(f"""
<div class="status"><span class="dot" style="background:{warna}"></span>{teks}</div>
<div class="stats">
  <div class="stat"><b>{h['inlier']}</b><span>inlier RANSAC</span></div>
  <div class="stat"><b>{h['good']}</b><span>lolos ratio test</span></div>
  <div class="stat"><b>{len(fitur['pts'])}</b><span>keypoint di foto</span></div>
</div>
""", unsafe_allow_html=True)
        st.image(rgb(rak.tandai(kecil, h['poly'] if h['found'] else None)), width='stretch')
        with st.expander('Pasangan fitur'):
            spine = gambar(f"{MODEL}/spines/{b['slug']}.jpg")
            st.image(rgb(rak.gambar_match(spine, kecil, h)), width='stretch')
            st.caption('Hijau: inlier RANSAC. Merah: match yang dibuang.')

# isi rak
with tab_rak:
    vis = kecil.copy()
    ketemu = sorted(i for i, r in hasil_audit.items() if r['found'])
    for i in ketemu:
        p = hasil_audit[i]['poly']
        cv2.polylines(vis, [np.int32(p)], True, (0, 200, 255), 3, cv2.LINE_AA)
        x, y = p.mean(0)
        cv2.putText(vis, str(i), (int(x) - 12, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(vis, str(i), (int(x) - 12, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    kiri, kanan = st.columns([2.4, 1], gap='large')
    kiri.image(rgb(vis), width='stretch')
    with kanan:
        st.markdown(f"<div class='status'>{len(ketemu)} dari {len(books)} buku terdeteksi</div>", unsafe_allow_html=True)
        st.markdown("<div class='shelf-list' style='columns:1'>" +
                    ''.join(f"<div><b>{i:02d}</b>{esc(books[i]['title'])}</div>" for i in ketemu) +
                    '</div>', unsafe_allow_html=True)

st.markdown("<div class='footer'>Tugas Akhir Computer Vision</div>",
            unsafe_allow_html=True)
