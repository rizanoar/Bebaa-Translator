"""Tes OCR pintar: pemilihan strategi berbasis bukti.

Semua angka dalam tes ini berasal dari pengukuran nyata pada PDF Djambi HD
(403 halaman, semua scan 2020x2973 px):
  - halaman teks normal      → conf 93-96, psm 3 menang
  - halaman teks sedikit     → conf 94, psm 3 menang
  - halaman indeks dua kolom → conf 53.9 utuh, 64.0 setelah dipecah per kolom
  - halaman kosong           → std 3,1-4,9; tesseract mengarang 712 "kata"
                               dengan conf 21.5
"""
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import ocr_pintar as O                                    # noqa: E402

PDF_DJAMBI = '/srv/data/apps/book-translator/jobs/957d6080546c4d94b7e3f624d42b7637/book.pdf'
ADA_DJAMBI = os.path.exists(PDF_DJAMBI)
butuh_djambi = pytest.mark.skipif(not ADA_DJAMBI, reason='butuh PDF Djambi')


def _render(page, dpi=150):
    """Render satu halaman PDF ke PNG di direktori sementara."""
    import subprocess
    import tempfile
    d = tempfile.mkdtemp(prefix='ujocr_')
    out = pathlib.Path(d) / f'p{page}'
    subprocess.run(['pdftoppm', '-f', str(page), '-l', str(page), '-r', str(dpi),
                    '-png', PDF_DJAMBI, str(out)], check=True)
    hasil = sorted(pathlib.Path(d).glob(f'p{page}-*.png'))
    assert hasil, f'halaman {page} gagal dirender'
    return hasil[0]


# ------------------------------------------------------------------ unit murni
def test_ambang_kosong_konsisten():
    """Ambang halaman kosong harus di atas noise dan di bawah teks nyata."""
    assert O.INK_KOSONG > 5.0, 'ambang terlalu rendah: noise kertas ikut dianggap isi'
    assert O.INK_KOSONG < 9.9, 'ambang terlalu tinggi: sampul berteks dianggap kosong'


def test_conf_min_memotong_sampah():
    """Hasil conf 21.5 (halaman kosong) harus ditolak."""
    assert O.CONF_MIN > 21.5 * 1.5
    assert O.CONF_MIN < 75.0, 'jangan buang halaman indeks nyata (conf 64)'


def test_signature_bagian_gambar_terima_out_dir():
    """Potongan harus ditulis ke direktori sementara, bukan direktori job."""
    import inspect
    par = inspect.signature(O._bagian_gambar).parameters
    assert 'out_dir' in par, 'potongan bisa bocor ke direktori job'


# ------------------------------------------------------- klasifikasi halaman
@butuh_djambi
def test_halaman_kosong_dikenali():
    """Halaman 4, 6, 400, 403 kertas polos → harus dianggap kosong."""
    for page in (4, 6, 400, 403):
        png = _render(page)
        assert O.halaman_kosong(png), f'halaman {page} seharusnya kosong'
        lay = O.deteksi_layout(png)
        assert lay['std'] < O.INK_KOSONG
        assert not lay['dua_kolom']


@butuh_djambi
def test_halaman_berteks_tidak_dianggap_kosong():
    """Halaman teks nyata (7, 43, 179) tidak boleh dianggap kosong."""
    for page in (7, 43, 179):
        png = _render(page)
        assert not O.halaman_kosong(png), f'halaman {page} berisi teks'
        assert O.deteksi_layout(png)['std'] > O.INK_KOSONG


@butuh_djambi
def test_indeks_dua_kolom_terdeteksi():
    """Halaman 390 adalah indeks dua kolom; gutter harus ketemu di tengah."""
    png = _render(390)
    lay = O.deteksi_layout(png)
    assert lay['dua_kolom'], 'gutter dua kolom tidak terdeteksi'
    from PIL import Image
    with Image.open(str(png)) as im:
        w, _h = im.size
    assert w * 0.38 <= lay['gutter'] <= w * 0.62, 'gutter di luar area tengah'


@butuh_djambi
def test_teks_dua_kolom_tidak_dianggap_dua_kolom():
    """Halaman teks satu kolom (7, 179) tidak boleh salah dideteksi."""
    for page in (7, 179):
        assert not O.deteksi_layout(_render(page))['dua_kolom'], \
            f'halaman {page} satu kolom'


# --------------------------------------------------------------- hasil OCR
@butuh_djambi
def test_teks_biasa_conf_tinggi():
    """Halaman teks bersih: psm 3 menang dengan confidence > 85."""
    teks, info = O.baca_halaman_pintar(_render(7))
    assert info['conf'] > 85, info
    assert info['kata'] > 300, info
    assert 'VOORBERICHT' in teks.upper(), 'judul halaman hilang'


@butuh_djambi
def test_teks_sedikit_tetap_terbaca():
    """Halaman 65 kata (hal 43): jangan dibuang sebagai kosong."""
    teks, info = O.baca_halaman_pintar(_render(43))
    assert info['kata'] >= 40, info
    assert info['conf'] > 85, info


@butuh_djambi
def test_indeks_lebih_baik_dipecah_kolom():
    """Confidence indeks dua kolom harus naik dibanding satu blok utuh."""
    png = _render(390)
    _t, info = O.baca_halaman_pintar(png)
    assert info['conf'] > 60, f"kolom tidak dipakai: {info}"
    assert info['varian'] == 'kolom', info


@butuh_djambi
def test_halaman_kosong_tidak_menghasilkan_teks_palsu():
    """Kertas polos tidak boleh menghasilkan 712 'kata' sampah."""
    teks, info = O.baca_halaman_pintar(_render(4))
    assert info['kata'] == 0 or info['conf'] < O.CONF_MIN, info
    assert teks.strip() == '' or len(teks.split()) < 10


# ------------------------------------------------------------- efisiensi
@butuh_djambi
def test_indeks_tidak_menghabiskan_waktu_percobaan_utuh():
    """Deteksi dua kolom harus melewati percobaan halaman utuh.

    Regresi: tanpa ini, halaman indeks butuh 140 detik (6 percobaan utuh).
    Batas 60 detik memberi ruang untuk mesin lambat tanpa membiarkan
    strategi boros kembali.
    """
    import time
    t0 = time.time()
    O.baca_halaman_pintar(_render(390))
    durasi = time.time() - t0
    assert durasi < 60, f'{durasi:.0f} detik — percobaan halaman utuh dipakai lagi'


# ------------------------------------------------- halaman daftar isi (TOC)
@butuh_djambi
def test_toc_conf_rendah_tapi_isinya_dipertahankan():
    """Daftar isi: conf 47-51 karena titik penghubung, isi harus tetap masuk.

    Regresi: ambang conf tunggal (45) hampir membuang halaman 10/12 saat
    variasi kecil menurunkan conf ke 44. Aturan dua tingkat menjaga isi.
    """
    for page in (10, 12):
        teks, info = O.baca_halaman_pintar(_render(page))
        assert info['kata'] >= O.MIN_KATA_BANYAK, f'hal {page}: {info}'
        assert teks.strip(), f'hal {page}: isi TOC hilang'
        assert teks.strip() != '' and info['varian'] != 'ditolak', info


def test_ambang_dua_tingkat_konsisten():
    """Ambang kata-banyak harus di bawah conf normal tapi di atas sampah."""
    assert O.CONF_MIN_KATA_BANYAK < O.CONF_MIN
    assert O.CONF_MIN_KATA_BANYAK > 21.5, 'sampah halaman kosong ikut lolos'
    assert O.MIN_KATA_BANYAK >= 50
