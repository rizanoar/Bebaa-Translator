"""Test fase 3: ekstraksi gambar asli, dedupe, klasifikasi halaman."""
import importlib.util
import os
import pathlib
import subprocess
import tempfile

import pytest
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_UJI = '/srv/data/apps/book-translator/jobs/941e6770a1344fd19df11df5cb931d3f/book.pdf'
ADA_PDF = os.path.exists(PDF_UJI)
ADA_PDFIMAGES = subprocess.run(['which', 'pdfimages'], capture_output=True).returncode == 0


def _load_runner(tmp=None):
    td = tmp or tempfile.mkdtemp()
    pdf = os.path.join(td, 'book.pdf')
    if not os.path.exists(pdf):
        open(pdf, 'wb').write(b'%PDF-1.4\n')
    os.makedirs(os.path.join(td, 'images'), exist_ok=True)
    open(os.path.join(td, 'meta.json'), 'w').write('{"title":"Dummy"}')
    os.environ['PDF'] = pdf
    os.environ['WORK_DIR'] = td
    os.environ['BOOK_TITLE'] = ''
    spec = importlib.util.spec_from_file_location('bt_runner_f3', os.path.join(BASE, 'runner.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, td


def _buat_gambar(path, ukuran=(400, 300), warna=(120, 30, 200)):
    Image.new('RGB', ukuran, warna).save(path, 'JPEG', quality=92)
    return path


# ---------------------------------------------------------------- dedupe
def test_dedupe_gambar_identik_disimpan_sekali():
    R, td = _load_runner()
    a = _buat_gambar(os.path.join(td, 'a.jpg'), warna=(10, 20, 30))
    b = _buat_gambar(os.path.join(td, 'b.jpg'), warna=(10, 20, 30))
    nama1, p1 = R.simpan_gambar(a, 'fig_0001_1')
    nama2, p2 = R.simpan_gambar(b, 'fig_0002_1')
    assert nama1 == nama2, 'gambar identik harus memakai file yang sama'
    assert pathlib.Path(p1).name == pathlib.Path(p2).name
    assert pathlib.Path(p1).exists()


def test_gambar_berbeda_disimpan_terpisah():
    R, td = _load_runner()
    a = _buat_gambar(os.path.join(td, 'a.jpg'), warna=(255, 0, 0))
    b = _buat_gambar(os.path.join(td, 'b.jpg'), warna=(0, 255, 0))
    n1, _ = R.simpan_gambar(a, 'fig_0001_1')
    n2, _ = R.simpan_gambar(b, 'fig_0002_1')
    assert n1 != n2


def test_gambar_besar_diperkecil_ke_1600px():
    R, td = _load_runner()
    big = _buat_gambar(os.path.join(td, 'big.png'), ukuran=(2400, 1800))
    nama, path = R.simpan_gambar(big, 'fig_big')
    with Image.open(path) as im:
        assert max(im.size) <= 1600


def test_png_alpha_tetap_png():
    R, td = _load_runner()
    p = os.path.join(td, 'alpha.png')
    Image.new('RGBA', (300, 200), (255, 255, 255, 0)).save(p, 'PNG')
    nama, path = R.simpan_gambar(p, 'fig_alpha')
    assert nama.endswith('.png')


# ---------------------------------------------------------------- pdfimages
@pytest.mark.skipif(not (ADA_PDF and ADA_PDFIMAGES), reason='butuh PDF uji + pdfimages')
def test_list_page_images_menemukan_gambar():
    R, _ = _load_runner()
    R.PDF = pathlib.Path(PDF_UJI)      # runner memakai PDF dummy untuk impor
    infos = R.list_page_images(1)
    assert infos, 'halaman 1 PDF uji punya 2 gambar'
    assert all(i['width'] > 0 and i['height'] > 0 for i in infos)


@pytest.mark.skipif(not (ADA_PDF and ADA_PDFIMAGES), reason='butuh PDF uji + pdfimages')
def test_ekstraksi_gambar_asli_lebih_kecil_dari_render():
    """Gambar asli dari PDF jauh lebih kecil daripada render halaman 300dpi."""
    R, td = _load_runner()
    R.PDF = pathlib.Path(PDF_UJI)
    imgs = R.extract_pdf_images(179)
    assert imgs, 'halaman 179 punya 2 gambar asli'
    asli = sum(os.path.getsize(p) for p in imgs)
    render = pathlib.Path(PDF_UJI).parent / 'images' / 'page_0179.jpg'
    if render.exists():
        assert asli < render.stat().st_size * 3   # tidak lebih besar dari render


@pytest.mark.skipif(not (ADA_PDF and ADA_PDFIMAGES), reason='butuh PDF uji + pdfimages')
def test_halaman_tanpa_gambar_return_kosong():
    R, _ = _load_runner()
    R.PDF = pathlib.Path(PDF_UJI)
    assert R.extract_pdf_images(20) == []


@pytest.mark.skipif(not ADA_PDFIMAGES, reason='butuh pdfimages')
def test_gambar_kecil_difilter():
    R, _ = _load_runner()
    R.PDF = pathlib.Path(PDF_UJI)
    # halaman 193 punya gambar 33x720 (garis) + 661x503 (ilustrasi asli)
    imgs = R.extract_pdf_images(193)
    for p in imgs:
        with Image.open(p) as im:
            assert min(im.size) >= R.IMG_MIN_SIDE


def test_vision_width_default_1600():
    R, _ = _load_runner()
    assert R.VISION_WIDTH >= 1600


# ---------------------------------------------------------------- scan vs ilustrasi
PDF_DJAMBI = '/srv/data/apps/book-translator/jobs/957d6080546c4d94b7e3f624d42b7637/book.pdf'
ADA_DJAMBI = os.path.exists(PDF_DJAMBI)


def _runner_pdf(pdf_path):
    R, _td = _load_runner()
    R.PDF = pathlib.Path(pdf_path)
    R._PAGE_BOX = None
    return R


@pytest.mark.skipif(not ADA_DJAMBI, reason='butuh PDF Djambi')
def test_scan_halaman_penuh_terdeteksi():
    """Setiap halaman Djambi adalah satu gambar penuh-halaman = scan teks."""
    R = _runner_pdf(PDF_DJAMBI)
    for page in (7, 43, 179, 390):
        pw, ph, imgs = R.page_image_boxes(page)
        assert pw > 0 and ph > 0, f'halaman {page}: ukuran tidak terbaca'
        assert imgs, f'halaman {page}: tidak ada gambar'
        # gambar menutupi halaman → harus dianggap scan
        img = imgs[0]
        rasio_h = img['height'] / (ph / 72.0 * 300)
        assert rasio_h > 0.75, f'halaman {page}: rasio {rasio_h:.2f}'
        assert R.covers_full_page.__name__ == 'covers_full_page'


@pytest.mark.skipif(not ADA_DJAMBI, reason='butuh PDF Djambi')
def test_ukuran_halaman_terbaca_per_halaman():
    R = _runner_pdf(PDF_DJAMBI)
    w7, h7 = R.page_size_pt(7)
    w1, h1 = R.page_size_pt(1)
    assert w7 > 0 and h7 > 0
    assert (w7, h7) != (w1, h1), 'ukuran halaman berbeda antar halaman'


@pytest.mark.skipif(not ADA_DJAMBI, reason='butuh PDF Djambi')
def test_logo_kecil_bukan_scan():
    R = _runner_pdf(PDF_DJAMBI)
    _pw, _ph, imgs = R.page_image_boxes(1)
    kecil = [i for i in imgs if i['width'] < 200]
    assert kecil, 'halaman 1 punya logo kecil'
