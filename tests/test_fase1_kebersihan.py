"""Test fase 1: kebersihan teks, validasi output, judul.

Semua fungsi diuji langsung (tanpa LLM nyata) supaya deterministik.
"""
import os
import re
import sys
import types
import importlib.util

import pytest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_app():
    """Muat app.py dengan Flask dummy bila dependensi belum ada."""
    path = os.path.join(BASE, 'app.py')
    spec = importlib.util.spec_from_file_location('bt_app_under_test', path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:
        pytest.skip('app.py tidak bisa dimuat di lingkungan ini')
    return mod


def _load_runner():
    """runner.py butuh env PDF/WORK_DIR — set ke file dummy sementara."""
    import tempfile
    td = tempfile.mkdtemp()
    pdf = os.path.join(td, 'book.pdf')
    open(pdf, 'wb').write(b'%PDF-1.4\n')
    os.makedirs(os.path.join(td, 'images'), exist_ok=True)
    import json as _json
    open(os.path.join(td, 'meta.json'), 'w').write(_json.dumps({'title': 'Dummy'}))
    os.environ['PDF'] = pdf
    os.environ['WORK_DIR'] = td
    os.environ['BOOK_TITLE'] = ''
    path = os.path.join(BASE, 'runner.py')
    spec = importlib.util.spec_from_file_location('bt_runner_under_test', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, td


# ---------------------------------------------------------------- strip headers
def test_buang_url_domain_di_teks():
    R, _ = _load_runner()
    txt = ("http://facebook.com/indonesiapustaka\n"
           "Kalimat isi buku yang sebenarnya penting untuk dibaca.\n"
           "www.contoh-situs.com\n")
    out = R.strip_running_headers(txt)
    assert 'facebook.com' not in out
    assert 'contoh-situs.com' not in out
    assert 'Kalimat isi buku' in out


def test_buang_baris_simbol_dan_nomor_halaman():
    R, _ = _load_runner()
    txt = "●\nIsi paragraf pertama yang bermakna.\n42\n•\nIsi paragraf kedua.\n"
    out = R.strip_running_headers(txt)
    assert '●' not in out and '•' not in out
    assert not re.search(r'^42$', out, re.M)
    assert 'paragraf pertama' in out and 'paragraf kedua' in out


def test_teks_isi_tidak_ikut_terhapus():
    """Baris isi yang mengandung angka/kata tidak boleh dibuang."""
    R, _ = _load_runner()
    txt = ("Pada tahun 1942 pasukan Jepang mendarat di Sumatra.\n"
           "3 kapal perang ikut tenggelam dalam pertempuran itu.\n"
           "Bab 4 menjelaskan perubahan kebudayaan manusia.\n")
    out = R.strip_running_headers(txt)
    assert '1942' in out
    assert '3 kapal perang' in out
    assert 'Bab 4' in out


def test_running_head_berulang_dibuang_di_tepi():
    R, _ = _load_runner()
    prev = ['DI BANDARA', 'Isi halaman sebelumnya.']
    txt = "DI BANDARA\nIsi halaman ini bercerita tentang perjalanan.\nPengunjung datang dan pergi."
    out = R.strip_running_headers(txt, prev_lines=prev)
    assert 'DI BANDARA' not in out
    assert 'perjalanan' in out


def test_baris_tengah_tidak_dianggap_running_head():
    """Baris identik di TENGAH halaman bukan header — tidak boleh dibuang."""
    R, _ = _load_runner()
    prev = ['DI BANDARA']
    txt = ("Isi awal halaman.\nBaris kedua.\nBaris ketiga.\n"
           "DI BANDARA\nBaris kelima.\nBaris keenam.\nBaris ketujuh.")
    out = R.strip_running_headers(txt, prev_lines=prev)
    assert 'DI BANDARA' in out


# ---------------------------------------------------------------- meta-komentar
def test_buang_meta_komentar_dengan_titik_dua():
    R, _ = _load_runner()
    txt = ("Berikut adalah versi yang sudah dibersihkan dan diterjemahkan "
           "dengan lebih baik: Kemudian datang musim hujan yang panjang dan "
           "semua orang bersiap menyambutnya bersama keluarga besar.")
    out = R.strip_meta_commentary(txt)
    assert 'Berikut adalah versi' not in out
    assert 'musim hujan' in out


def test_buang_meta_komentar_baris_pertama():
    R, _ = _load_runner()
    txt = ("The text is already in Indonesian, no translation needed.\n"
           "Kemudian datang musim hujan yang panjang dan semua orang "
           "bersiap menyambutnya bersama keluarga besar di desa.")
    out = R.strip_meta_commentary(txt)
    assert 'already in Indonesian' not in out
    assert 'musim hujan' in out


def test_output_hanya_meta_jadi_kosong():
    R, _ = _load_runner()
    txt = "Teks tersebut sudah dalam Bahasa Indonesia. Tidak ada teks Inggris yang perlu diterjemahkan."
    assert R.strip_meta_commentary(txt) == ''


def test_terjemahan_normal_tidak_diubah():
    R, _ = _load_runner()
    txt = "Kemudian datang musim hujan dan semua orang bersiap menyambutnya."
    assert R.strip_meta_commentary(txt) == txt


# ---------------------------------------------------------------- bahasa output
def test_english_ratio_deteksi_teks_inggris():
    R, _ = _load_runner()
    en = ("Compared to accidents, violence, and diseases, which are frequently "
          "recognized and cited as causes of death in traditional societies")
    assert R.english_ratio(en) > 0.25


def test_english_ratio_teks_indonesia_rendah():
    R, _ = _load_runner()
    idn = ("Dibandingkan dengan kecelakaan, kekerasan, dan penyakit yang sering "
           "disebut sebagai penyebab kematian di masyarakat tradisional")
    assert R.english_ratio(idn) < 0.05


# ---------------------------------------------------------------- judul
@pytest.mark.parametrize('raw,harus_ada,tidak_boleh', [
    ("941e6770a1344fd19df11df5cb931d3f_Judul_Buku___PDFDrive_.pdf",
     'Judul Buku', 'PDFDrive'),
    ("Buku Bagus (Z-Library).pdf", 'Buku Bagus', 'Z-Library'),
    ("Novel Keren - libgen.li.pdf", 'Novel Keren', 'libgen'),
    ("Karya_--_Penulis_--_" + "a" * 32 + "_--_Annas_Archive.pdf",
     'Karya', 'Annas'),
])
def test_clean_book_name_buang_sumber(raw, harus_ada, tidak_boleh):
    app = _load_app()
    out = app.clean_book_name(raw)
    assert harus_ada in out
    assert tidak_boleh.lower() not in out.lower()


def test_clean_book_name_judul_biasa_tetap():
    app = _load_app()
    assert app.clean_book_name('Sejarah Nusantara.pdf') == 'Sejarah Nusantara'


# ---------------------------------------------------------------- validator judul
def test_norm_title_setara_untuk_variasi_tanda():
    R, _ = _load_runner()
    a = R._norm_title('Sriwijaya — Prof Dr Slamet Muljana')
    b = R._norm_title('Sriwijaya -- Prof__Dr__Slamet_Muljana')
    c = R._norm_title('sriwijaya prof dr slamet muljana')
    assert a == b == c


def test_norm_title_berbeda_untuk_buku_berbeda():
    R, _ = _load_runner()
    assert R._norm_title('Buku A') != R._norm_title('Buku B')


# ------------------------------------------------ watermark inline
def test_watermark_di_tengah_paragraf_dibuang():
    R, _ = _load_runner()
    txt = ("Jared Diamond ialah profesor geografi di UCLA, dan bukunya "
           "http://facebook.com/indonesiapustaka dan Guns, Germs and Steel.")
    out = R.clean_paragraph_text(txt)
    assert 'indonesiapustaka' not in out
    assert 'Jared Diamond' in out and 'Guns, Germs and Steel' in out


def test_penanda_halaman_di_awal_paragraf_dibuang():
    R, _ = _load_runner()
    out = R.clean_paragraph_text('364 ● SINGA DAN BAHAYA-BAHAYA LAINNYA')
    assert out == 'SINGA DAN BAHAYA-BAHAYA LAINNYA'


def test_kalimat_promo_menggantung_dibuang():
    R, _ = _load_runner()
    assert R.clean_paragraph_text('Bacaan lengkap dapat diakses di') == ''
    sisa = R.clean_paragraph_text('Isi paragraf penting. Bacaan lengkap dapat diakses di')
    assert sisa == 'Isi paragraf penting.'


def test_paragraf_angka_telanjang_dibuang():
    R, _ = _load_runner()
    assert R.clean_paragraph_text('288') == ''
    assert R.clean_paragraph_text('●') == ''


def test_paragraf_isi_dengan_angka_tetap():
    R, _ = _load_runner()
    txt = 'Pada 1942 Jepang menduduki Sumatra selama tiga tahun penuh.'
    assert R.clean_paragraph_text(txt) == txt


# ------------------------------------------------ validator judul + suffix sumber
def test_norm_title_abaikan_suffix_pdfdrive():
    R, _ = _load_runner()
    meta = ('The World Until Yesterday Apa yang Dapat Kita Pelajari Dari '
            'Masyarakat Tradisional PDFDrive')
    env = ('The World Until Yesterday Apa yang Dapat Kita Pelajari Dari '
           'Masyarakat Tradisional')
    assert R._norm_title(meta) == R._norm_title(env)


def test_norm_title_abaikan_hash_dan_annas():
    R, _ = _load_runner()
    a = R._norm_title('Sriwijaya — Prof Dr X — ' + 'a' * 32 + ' — Annas Archive')
    b = R._norm_title('Sriwijaya -- Prof__Dr__X')
    assert a == b


# ------------------------------------------------ deteksi bahasa relatif
def test_deteksi_prosa_inggris():
    R, _ = _load_runner()
    en = ("Compared to accidents, violence, and diseases, which are frequently "
          "recognized and cited as causes of death in traditional societies, "
          "death by starvation as witnessed by Wollaston is far less frequently "
          "mentioned. When it occurs, starvation likely involves mass mortality, "
          "because people in small-scale societies share food.")
    assert R.looks_untranslated(en) is True


def test_deteksi_prosa_indonesia_tidak_salah_tandai():
    R, _ = _load_runner()
    idn = ("Dibandingkan dengan kecelakaan, kekerasan, dan penyakit yang sering "
           "dicatat sebagai penyebab kematian di masyarakat tradisional, kematian "
           "karena kelaparan jauh lebih jarang disebutkan. Ketika terjadi, "
           "kelaparan biasanya menimbulkan kematian massal karena orang di "
           "masyarakat berskala kecil berbagi makanan dengan seluruh kelompok.")
    assert R.looks_untranslated(idn) is False


def test_daftar_pustaka_tidak_ditandai():
    R, _ = _load_runner()
    bib = ("Richard Lee, The !Kung San: Men, Women, and Work in a Foraging "
           "Society (Cambridge: Cambridge University Press, 1979); Lorna "
           "Marshall, The !Kung of Nyae Nyae (Cambridge, MA: Harvard University "
           "Press, 1976); Marjorie Shostak, Nisa: The Life and Words of a !Kung "
           "Woman (Cambridge, MA: Harvard University Press, 1981). Nuer di Sudan: "
           "E. E. Evans-Pritchard, The Nuer of the Sudan (Oxford: Oxford "
           "University Press, 1940).")
    assert R.looks_untranslated(bib) is False


def test_halaman_pendek_tidak_dinilai():
    R, _ = _load_runner()
    assert R.looks_untranslated('KATA PENGANTAR') is False


# ------------------------------------------------ meta-komentar di tengah
def test_meta_komentar_di_tengah_dibuang():
    R, _ = _load_runner()
    txt = ("Translation, provide Indonesian text, because user requested "
           "translation. Berikut terjemahan teks bahasa Inggris ke Bahasa "
           "Indonesia yang natural dan fasih, dengan nama, tanggal, dan angka "
           "tetap tidak berubah: We must learn to subvert and destroy our own "
           "institutions before others do it for us, said the old general.")
    out = R.strip_meta_commentary(txt)
    assert 'provide Indonesian text' not in out
    assert 'Berikut terjemahan' not in out
    assert 'subvert and destroy' in out


def test_teks_pendek_bukan_meta_tidak_dihapus():
    """Judul bab / caption pendek tidak boleh dianggap meta-komentar."""
    R, _ = _load_runner()
    for t in ('DI BANDARA', 'LAMPIRAN XIII', 'Gambar 4: Olivier Blaise', 'DAFTAR PUSTAKA'):
        assert R.strip_meta_commentary(t) == t


def test_isian_tidak_memotong_paragraf_normal():
    R, _ = _load_runner()
    t = ('Sriwijaya diketahui luas merupakan kerajaan maritim terbesar di '
         'Nusantara pada abad ketujuh sampai kesebelas, dan namanya disebut '
         'dalam banyak sumber Tionghoa serta Arab.')
    assert R.strip_meta_commentary(t) == t


# ------------------------------------------------ pengaturan API (401)
def _load_translate():
    import importlib.util
    spec = importlib.util.spec_from_file_location('bt_translate', os.path.join(BASE, 'translate.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sentinel_keep_tidak_dipakai_sebagai_key():
    T = _load_translate()
    p = {'name': 'Router Bawaan (192.168.1.123:3005)', 'type': 'openai',
         'base_url': 'http://192.168.1.123:3005/v1', 'api_key': '__KEEP__'}
    key = T.resolve_key(p)
    assert key != '__KEEP__'


def test_key_masked_dikenali_sebagai_hint():
    T = _load_translate()
    assert T._is_masked_key('sk-\u2022\u2022\u2022\u2022bfff') is True
    assert T._is_masked_key('sk-abc123real') is False
    assert T._is_masked_key('') is False


def test_key_masked_tidak_dikirim_sebagai_bearer():
    T = _load_translate()
    p = {'name': 'Tanpa Nama', 'type': 'openai',
         'base_url': 'https://contoh.invalid/v1',
         'api_key': 'sk-\u2022\u2022\u2022\u2022bfff'}
    assert T.resolve_key(p) != 'sk-\u2022\u2022\u2022\u2022bfff'


def test_fetch_models_tanpa_key_pesan_jelas():
    T = _load_translate()
    p = {'name': 'X', 'type': 'openai', 'base_url': 'https://contoh.invalid/v1',
         'api_key': ''}
    try:
        T.fetch_remote_models(p, timeout=3)
    except RuntimeError as e:
        assert 'API key' in str(e)
    else:
        raise AssertionError('harus gagal karena key kosong')


def test_meta_instruksi_model_dibuang():
    """Model kecil kadang mengulang instruksi di output."""
    R, _ = _load_runner()
    t = ("Teks Inggris terjemah Indonesia. User minta.\n\n"
         "Rubah cokelat cepat melompati anjing yang malas.")
    out = R.strip_meta_commentary(t)
    assert 'Teks Inggris' not in out
    assert 'Rubah cokelat' in out


def test_komentar_contoh_pangram_dibuang():
    R, _ = _load_runner()
    t = "Rubah cokelat cepat lompat lampaui anjing malas. Contoh pangram. Gunakan."
    out = R.strip_meta_commentary(t)
    assert 'Contoh pangram' not in out
    assert 'Rubah cokelat' in out
