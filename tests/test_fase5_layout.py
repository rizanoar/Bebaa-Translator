"""Tes deteksi layout berbasis model (DocLayout-YOLO).

Yang diuji adalah KEPUTUSAN pipeline, bukan angka mentah model:
  - halaman teks → 'teks'
  - halaman peta → 'gambar'
  - halaman tabel → 'tabel'
  - halaman kosong → 'kosong'
  - pemotongan kotak tabel dari halaman campuran

Model 72 MB tidak selalu tersedia di CI. Semua tes yang memerlukannya
di-skip otomatis bila model tidak ada — tidak menggagalkan suite.
"""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import layout_yolo as LY  # noqa: E402

PDF = pathlib.Path('/srv/data/apps/book-translator/jobs/'
                   '957d6080546c4d94b7e3f624d42b7637/book.pdf')

ada_model = pytest.mark.skipif(not LY.tersedia(),
                               reason='model DocLayout-YOLO tidak terpasang')


def _render(hal, keluar):
    """Render satu halaman PDF ke PNG 120 dpi. None bila PDF tidak ada."""
    import subprocess
    if not PDF.exists():
        return None
    subprocess.run(['pdftoppm', '-f', str(hal), '-l', str(hal), '-r', '120',
                    '-png', str(PDF), str(keluar)],
                   check=True, capture_output=True)
    pola = sorted(pathlib.Path(keluar).parent.glob(
        pathlib.Path(keluar).name + '-*.png'))
    return pola[0] if pola else None


@ada_model
def test_halaman_teks_dikenali(tmp_path):
    png = _render(20, tmp_path / 'hal')
    if png is None:
        pytest.skip('PDF Djambi tidak tersedia')
    hasil = LY.klasifikasi_halaman(png)
    assert hasil is not None
    assert hasil['jenis'] == 'teks', hasil


@ada_model
def test_halaman_peta_dikenali_gambar(tmp_path):
    """Hal 19 = 'BIJLAGE I SCHETSKAART RESIDENTIE DJAMBI' — peta penuh."""
    png = _render(19, tmp_path / 'hal')
    if png is None:
        pytest.skip('PDF Djambi tidak tersedia')
    hasil = LY.klasifikasi_halaman(png)
    assert hasil is not None
    assert hasil['jenis'] == 'gambar', hasil


@ada_model
def test_halaman_tabel_dikenali_tabel(tmp_path):
    """Hal 60 = tabel demografi 1930, terverifikasi visual murni tabel."""
    png = _render(60, tmp_path / 'hal')
    if png is None:
        pytest.skip('PDF Djambi tidak tersedia')
    hasil = LY.klasifikasi_halaman(png)
    assert hasil is not None
    assert hasil['jenis'] == 'tabel', hasil


@ada_model
def test_halaman_teks_dengan_tabel_kecil_bukan_tabel(tmp_path):
    """Hal 113 = 80% teks naratif + tabel dialek kecil.

    Menghitung JUMLAH kotak tabel dulu membuat halaman ini salah dibuang
    (terjemahan naratifnya hilang). Yang menentukan harus LUAS area.
    """
    png = _render(113, tmp_path / 'hal')
    if png is None:
        pytest.skip('PDF Djambi tidak tersedia')
    hasil = LY.klasifikasi_halaman(png)
    assert hasil is not None
    assert hasil['jenis'] in ('campuran', 'teks'), hasil


@ada_model
def test_halaman_kosong_dikenali_kosong(tmp_path):
    png = _render(4, tmp_path / 'hal')
    if png is None:
        pytest.skip('PDF Djambi tidak tersedia')
    hasil = LY.klasifikasi_halaman(png)
    assert hasil is not None
    assert hasil['jenis'] == 'kosong', hasil


def test_halaman_kontras_rendah_dengan_gambar_bukan_kosong():
    """Kertas rata bisa membawa peta/tulisan tangan; box figure mengalahkan std."""
    hasil = {
        'teks': 0, 'gambar': 1, 'tabel': 0,
        'rasio_gambar': 0.99, 'rasio_tabel': 0.0,
        'rasio_teks': 0.0, 'std': 4.0,
    }
    keputusan = LY.klasifikasi_dari_data(hasil)
    assert keputusan['jenis'] == 'gambar'


def test_halaman_kontras_rendah_tanpa_box_visual_kosong():
    """Kontras rendah tanpa box teks/gambar/tabel tetap boleh dilewati."""
    hasil = {
        'teks': 0, 'gambar': 0, 'tabel': 0,
        'rasio_gambar': 0.0, 'rasio_tabel': 0.0,
        'rasio_teks': 0.0, 'std': 4.0,
    }
    keputusan = LY.klasifikasi_dari_data(hasil)
    assert keputusan['jenis'] == 'kosong'


@ada_model
def test_potong_kotak_menghasilkan_gambar_lebih_kecil(tmp_path):
    png = _render(59, tmp_path / 'hal')
    if png is None:
        pytest.skip('PDF Djambi tidak tersedia')
    hasil = LY.deteksi_layout(png)
    kotak = [k for k in hasil['kotak'] if k['label'] == 'table']
    assert kotak, 'model harus menemukan minimal satu kotak tabel di hal 59'
    keluar = tmp_path / 'potong'
    keluar.mkdir()
    berkas = LY.potong_kotak(png, kotak, keluar, 'uji')
    assert berkas, 'potongan tabel harus terbentuk'
    import cv2
    penuh = cv2.imread(str(png))
    potong = cv2.imread(berkas[0])
    assert potong is not None
    assert potong.shape[0] * potong.shape[1] < penuh.shape[0] * penuh.shape[1]


def test_tanpa_model_tidak_error(monkeypatch, tmp_path):
    """Model hilang → fungsi kembali None, bukan exception.

    Pipeline harus tetap jalan dengan cadangan geometri/OCR bila model
    belum diunduh.
    """
    monkeypatch.setattr(LY, '_sesi', None)
    monkeypatch.setattr(LY, 'MODEL_PATH', tmp_path / 'tidak-ada.onnx')
    png = tmp_path / 'x.png'
    png.write_bytes(b'\x89PNG\r\n\x1a\n')
    assert LY.tersedia() is False
    assert LY.deteksi_layout(png) is None
    assert LY.klasifikasi_halaman(png) is None


def test_potong_kotak_gambar_rusak_tidak_error(tmp_path):
    rusak = tmp_path / 'rusak.png'
    rusak.write_bytes(b'bukan gambar')
    assert LY.potong_kotak(rusak, [{'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}],
                           tmp_path, 'uji') == []
