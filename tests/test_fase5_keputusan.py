"""Tes keputusan pipeline: apa yang disisipkan ke halaman hasil.

Bug yang dijaga di sini:
  1. Halaman tabel murni DULU ikut diterjemahkan → paragraf sampah
     ("Dgeboeniisketa bin sisi 1799 2 61 ...") di samping gambar tabel.
     Aturan benar: tabel murni → gambar saja, terjemahan dilewati.
  2. Halaman campuran DULU hanya disisipkan gambar seluruh halaman →
     teks Belanda asli berulang di samping teks terjemahan. Aturan benar:
     potong HANYA area tabel/gambar, teks naratif tetap diterjemahkan.

Tes memanggil `process_page` langsung dengan `translate.chat` di-stub,
jadi tidak memanggil LLM dan selesai dalam detik.
"""
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PDF = pathlib.Path('/srv/data/apps/book-translator/jobs/'
                   '957d6080546c4d94b7e3f624d42b7637/book.pdf')


def _siapkan_job(tmp_path, halaman):
    """Buat job mini dari halaman tertentu PDF Djambi. None bila tak tersedia."""
    if not PDF.exists():
        return None
    import json
    import subprocess
    potong = []
    for i, p in enumerate(halaman, 1):
        keluar = tmp_path / f'h{i}.pdf'
        subprocess.run(['pdfseparate', '-f', str(p), '-l', str(p),
                        str(PDF), str(keluar)], check=True,
                       capture_output=True)
        potong.append(keluar)
    job = tmp_path / 'job'
    job.mkdir()
    subprocess.run(['pdfunite', *[str(x) for x in potong],
                    str(job / 'book.pdf')], check=True, capture_output=True)
    (job / 'meta.json').write_text(json.dumps(
        {'title': 'Uji Keputusan', 'filename': 'book.pdf'}))
    (job / 'images').mkdir()
    return job


def _jalankan(job, jumlah, monkeypatch):
    """Impor runner dengan env job dan translate di-stub. Return modul."""
    import os
    monkeypatch.setenv('PDF', str(job / 'book.pdf'))
    monkeypatch.setenv('WORK_DIR', str(job))
    monkeypatch.setenv('BOOK_TITLE', 'Uji Keputusan')
    monkeypatch.setenv('MAX_PAGE', str(jumlah))
    monkeypatch.setenv('WORKERS', '1')
    monkeypatch.setenv('SWEEPS', '1')
    palsu = types.ModuleType('translate')
    palsu.chat = lambda *a, **k: '[TERJEMAHAN-STUB]'
    monkeypatch.setitem(sys.modules, 'translate', palsu)
    sys.modules.pop('runner', None)
    sys.modules.pop('ocr_pintar', None)
    sys.modules.pop('layout_yolo', None)
    import runner
    return runner


@pytest.mark.skipif(not PDF.exists(), reason='PDF Djambi tidak tersedia')
def test_tabel_murni_tidak_diterjemahkan(tmp_path, monkeypatch):
    """Hal 60 = tabel demografi. Hasil: gambar tabel, tanpa paragraf teks."""
    job = _siapkan_job(tmp_path, [60])
    if job is None:
        pytest.skip('PDF Djambi tidak tersedia')
    runner = _jalankan(job, 1, monkeypatch)
    ok = runner.process_page(1)
    assert ok == (1, True)
    html = (job / 'page_0001.html').read_text()
    assert '<img' in html, 'gambar tabel harus disisipkan'
    assert '[TERJEMAHAN-STUB]' not in html, (
        'tabel murni tidak boleh diterjemahkan — hasilnya paragraf sampah')
    assert '<p>' not in html or html.count('<p>') == 0


@pytest.mark.skipif(not PDF.exists(), reason='PDF Djambi tidak tersedia')
def test_halaman_campuran_terjemah_dan_potong_tabel(tmp_path, monkeypatch):
    """Hal 113 = teks naratif + tabel dialek. Keduanya harus muncul."""
    job = _siapkan_job(tmp_path, [113])
    if job is None:
        pytest.skip('PDF Djambi tidak tersedia')
    runner = _jalankan(job, 1, monkeypatch)
    ok = runner.process_page(1)
    assert ok == (1, True)
    html = (job / 'page_0001.html').read_text()
    assert 'potong_0001' in html, 'potongan tabel harus disisipkan'
    assert '[TERJEMAHAN-STUB]' in html, 'teks naratif harus tetap diterjemahkan'
    # potongan, bukan halaman penuh — halaman penuh menduplikasi teks asli
    assert 'page_0001.jpg' not in html
