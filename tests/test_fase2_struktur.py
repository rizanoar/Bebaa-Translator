"""Test fase 2: deteksi judul bab dan struktur EPUB."""
import importlib.util
import os
import re
import tempfile

import pytest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_runner():
    td = tempfile.mkdtemp()
    pdf = os.path.join(td, 'book.pdf')
    open(pdf, 'wb').write(b'%PDF-1.4\n')
    open(os.path.join(td, 'meta.json'), 'w').write('{"title":"Dummy"}')
    os.environ['PDF'] = pdf
    os.environ['WORK_DIR'] = td
    os.environ['BOOK_TITLE'] = ''
    spec = importlib.util.spec_from_file_location('bt_runner_f2', os.path.join(BASE, 'runner.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _page(n, heading, body='Isi paragraf halaman ini yang cukup panjang dan bermakna.'):
    html = f'<h2>Halaman {n}</h2>\n<p>{body}</p>'
    if heading:
        html += f'\n<p>{heading}</p>'
    return (n, html)


def test_deteksi_running_head_berulang():
    R = _load_runner()
    pages = [_page(n, 'DI BANDARA') for n in range(10, 16)]
    pages += [_page(n, 'SINGA DAN BAHAYA-BAHAYA LAINNYA') for n in range(20, 26)]
    bab = R.detect_headings(pages)
    judul = [b['title'] for b in bab]
    assert 'DI BANDARA' in judul
    assert 'SINGA DAN BAHAYA-BAHAYA LAINNYA' in judul
    assert bab[0]['page'] == 10


def test_paragraf_isi_tidak_jadi_judul():
    R = _load_runner()
    body = ('Kalimat isi buku yang panjang dan tidak berulang di halaman lain, '
            'sehingga tidak boleh dianggap sebagai judul bab sama sekali.')
    pages = [_page(n, None, body) for n in range(1, 20)]
    assert R.detect_headings(pages) == []


def test_judul_terlalu_panjang_ditolak():
    R = _load_runner()
    panjang = 'JUDUL YANG SANGAT PANJANG SEKALI ' * 3
    pages = [_page(n, panjang.strip()) for n in range(1, 12)]
    assert R.detect_headings(pages) == []


def test_halaman_ilustrasi_tanpa_teks_tidak_mengganggu():
    R = _load_runner()
    pages = [_page(n, 'BAB SATU') for n in range(1, 8)]
    pages.insert(3, (4, "<h2>Halaman 4 (Ilustrasi)</h2>\n<div><img src='images/x.png'/></div>"))
    bab = R.detect_headings(pages)
    assert len(bab) == 1 and bab[0]['title'] == 'BAB SATU'


def test_judul_mirip_berdekatan_digabung():
    R = _load_runner()
    pages = [_page(n, 'BERBICARA DENGAN BANYAK BAHASA') for n in range(10, 15)]
    pages += [_page(n, 'BERTUTUR DENGAN BANYAK BAHASA') for n in range(16, 21)]
    bab = R.detect_headings(pages)
    assert len(bab) == 1


def test_mirip_fungsi():
    R = _load_runner()
    assert R._mirip('BERBICARA DENGAN BANYAK BAHASA',
                    'BERTUTUR DENGAN BANYAK BAHASA') > 0.6
    assert R._mirip('DI BANDARA', 'SINGA DAN BAHAYA') == 0.0


def test_kandidat_judul_tolak_baris_bercampur():
    R = _load_runner()
    html = ('<p>ini kalimat biasa huruf kecil</p>'
            '<p>JUDUL BUKU YANG BENAR</p>'
            '<p>Kalimat Panjang Dengan Huruf Kapital Di Awal Setiap Kata.</p>')
    cands = R._page_heading_candidates(html)
    assert 'JUDUL BUKU YANG BENAR' in cands
    assert not any('Kalimat Panjang' in c for c in cands)


def test_judul_epub_bersih_dari_pdfdrive():
    R = _load_runner()
    # BOOK_TITLE di-normalisasi saat modul dimuat
    assert 'PDFDrive' not in R.BOOK_TITLE


def test_judul_prefix_bukan_subjudul():
    """'DI BANDARA' adalah bab sendiri, bukan sub-judul 'DI BANDARA LAIN'."""
    R = _load_runner()
    pages = [_page(n, 'DI BANDARA') for n in range(10, 20)]
    pages += [_page(n, 'DI BANDARA LAIN') for n in range(400, 420)]
    bab = R.detect_headings(pages)
    judul = [b['title'] for b in bab]
    assert 'DI BANDARA' in judul
    assert 'DI BANDARA LAIN' in judul
    assert len(bab) == 2
