"""Tes halaman MRC (Archive.org / LuraDocument): lapisan gambar + mask JBIG2.

Bug yang dijaga:
  1. Lapisan latar MRC (732x1204 @117dpi) disisipkan sebagai "ilustrasi"
     padahal itu scan halaman penuh → EPUB penuh gambar kosong/buram.
  2. Mask JBIG2 hitam-putih disisipkan → tampil seperti hasil X-ray.
  3. Gambar sehalaman penuh di halaman tanpa teks hilang karena dianggap
     "scan yang sudah diwakili teks".
"""
import importlib.util
import os
import pathlib
import tempfile

import pytest

BASE = pathlib.Path(__file__).resolve().parent.parent
PDF_MRC = pathlib.Path('/srv/data/apps/book-translator/jobs/'
                       'add5c9a07a884862bb3e76867c817380/book.pdf')
ADA = PDF_MRC.exists()


def _runner():
    td = tempfile.mkdtemp()
    pathlib.Path(td, 'book.pdf').write_bytes(b'%PDF-1.4\n')
    pathlib.Path(td, 'meta.json').write_text('{"title":"Dummy"}')
    pathlib.Path(td, 'images').mkdir()
    os.environ.update(PDF=str(pathlib.Path(td, 'book.pdf')), WORK_DIR=td,
                      BOOK_TITLE='')
    spec = importlib.util.spec_from_file_location('bt_runner_mrc',
                                                  BASE / 'runner.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.PDF = PDF_MRC
    mod.WORK_DIR = pathlib.Path(td)
    return mod


@pytest.mark.skipif(not ADA, reason='butuh PDF Midden-Sumatra')
def test_objek_mrc_mengembalikan_tipe_dan_dpi():
    R = _runner()
    objek = R._baca_objek_halaman(151)
    tipe = [o['type'] for o in objek]
    assert 'mask' in tipe, objek
    latar = [o for o in objek if o['type'] == 'image'][0]
    assert latar['width'] == 732 and latar['height'] == 1204
    assert abs(latar['xppi'] - 117) < 1, 'x-ppi harus terbaca dari kolom kanan'


@pytest.mark.skipif(not ADA, reason='butuh PDF Midden-Sumatra')
def test_halaman_mrc_tidak_mengekstrak_gambar():
    """Mask/lapisan MRC bukan ilustrasi → jangan disisipkan; pakai render."""
    R = _runner()
    for page in (151, 20):
        assert R.extract_pdf_images(page) == [], f'halaman {page}'


@pytest.mark.skipif(not ADA, reason='butuh PDF Midden-Sumatra')
def test_lapisan_latar_dikenali_sebagai_scan_penuh():
    """732x1204 px pada halaman 451x742 pt = 117 dpi penuh, bukan ilustrasi."""
    R = _runner()
    pw, ph = R.page_size_pt(151)
    latar = {'width': 732, 'height': 1204, 'xppi': 117.0, 'yppi': 117.0}
    assert R._objek_menutupi_halaman(latar, pw, ph) is True
    # ilustrasi seperempat halaman tidak boleh dianggap scan
    kecil = {'width': 300, 'height': 220, 'xppi': 350.0, 'yppi': 350.0}
    assert R._objek_menutupi_halaman(kecil, pw, ph) is False


def test_objek_tanpa_dpi_tidak_dianggap_scan():
    R = _runner()
    assert R._objek_menutupi_halaman({'width': 900, 'height': 1200},
                                     451.0, 742.0) is False
