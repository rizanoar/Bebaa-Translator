"""OCR pintar untuk halaman scan buku lama.

Masalah yang diselesaikan (terukur pada Djambi HD, 403 hal, semua scan):

1. `--psm 3` mencampur dua kolom jadi satu baris → confidence jatuh.
   Halaman indeks hal 390: conf 53.9. Dipecah per kolom: 51.7 / 55.6,
   tapi psm 11 (sparse) memberi 869 kata vs 692. Tidak ada satu psm
   yang menang di semua halaman → harus DIPILIH per halaman.

2. Bahasa gabungan `nld+eng+ind` kadang lebih buruk dari satu bahasa.
   Hal 390: gabungan 685 kata, `nld` saja 692 kata.

3. Halaman kosong (4, 400, 403) tetap mendapat gambar penuh-halaman
   di EPUB → membengkakkan file tanpa isi.

Prinsip: coba beberapa konfigurasi, UKUR hasilnya, ambil yang terbaik.
Jangan menebak. Semua ambang di bawah berasal dari pengukuran nyata.
"""
import csv
import statistics
import subprocess
import tempfile
import pathlib

# Ambang dari pengukuran Djambi HD:
#  - halaman teks bersih: conf 93-96
#  - halaman indeks dua kolom: conf 52-58
#  - halaman kosong: 0 kata
CONF_BAIK = 75.0      # di atas ini tidak perlu coba konfigurasi lain
MIN_KATA = 10         # kurang dari ini dianggap halaman tanpa teks
# Batas bawah mutlak: di bawah ini hasil tesseract adalah sampah, bukan teks.
# Terukur: halaman kosong (kertas coklat tanpa isi) menghasilkan 712 "kata"
# dengan conf 21.5. Halaman teks sungguhan selalu > 45.
CONF_MIN = 45.0
# Halaman daftar isi punya banyak titik penghubung (`....`) sehingga
# confidence turun ke 47-51 walau isinya benar dan berharga. Kata nyata
# (mengandung huruf/angka) pada halaman seperti ini tetap banyak. Jadi
# hasil diterima bila conf rendah TAPI kata nyata cukup banyak.
CONF_MIN_KATA_BANYAK = 38.0
MIN_KATA_BANYAK = 80
# Kontras halaman (std dev 0-255). Terukur pada Djambi HD: halaman kosong
# std 3,1-4,9; sampul berteks 9,9; halaman teks 13-34. Ambang 8,0 aman.
INK_KOSONG = 8.0


def _jalankan_tesseract(png, prefix, lang, psm):
    """Jalankan tesseract → (teks, confidence rata-rata, jumlah kata).

    Confidence diambil dari output TSV; kata dengan conf -1 (bukan kata)
    diabaikan. Kata yang hanya berisi tanda baca/titik-titik penghubung
    (umum di daftar isi: `.....`) TIDAK dihitung sebagai kata, karena
    merusak rata-rata tanpa menambah isi.

    Return ('', 0.0, 0) bila gagal.
    """
    tsv = f"{prefix}.tsv"
    try:
        subprocess.run(
            ['tesseract', str(png), str(prefix), '-l', lang, '--psm', str(psm), 'tsv'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    except Exception:
        return '', 0.0, 0
    path = pathlib.Path(tsv)
    if not path.exists():
        return '', 0.0, 0
    try:
        with open(path, newline='', encoding='utf-8', errors='replace') as f:
            rows = list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))
    except Exception:
        return '', 0.0, 0
    kata, conf = [], []
    for r in rows:
        t = (r.get('text') or '').strip()
        c = r.get('conf', '-1')
        if not t or c in ('-1', '', None):
            continue
        # kata nyata = mengandung minimal satu huruf/angka
        if not any(ch.isalnum() for ch in t):
            continue
        try:
            conf.append(float(c))
        except ValueError:
            continue
        kata.append(t)
    if not conf:
        return '', 0.0, 0
    # teks utuh: baca file .txt (mempertahankan paragraf), bukan gabung TSV
    txt_path = pathlib.Path(f"{prefix}.txt")
    teks = txt_path.read_text(errors='replace').strip() if txt_path.exists() else ' '.join(kata)
    return teks, statistics.mean(conf), len(kata)


def _belah_kolom(png, out_dir):
    """Belah halaman dua kolom pada gutter (kolom paling terang di tengah).

    Return list path gambar. Satu elemen bila halaman bukan dua kolom.
    Deteksi gutter: kolom piksel dengan paling sedikit piksel gelap di
    rentang 35-65% lebar. Halaman satu kolom tidak punya lembah tajam,
    jadi hasilnya dikembalikan sebagai satu gambar utuh.
    """
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return [png]
    try:
        with Image.open(str(png)) as im:
            abu = im.convert('L')
            w, h = abu.size
            arr = np.array(abu)
    except Exception:
        return [png]
    gelap = (arr < 200).sum(axis=0)
    lo, hi = int(w * 0.35), int(w * 0.65)
    tengah = gelap[lo:hi]
    if not len(tengah):
        return [png]
    gutter = lo + int(tengah.argmin())
    rata = float(gelap.mean()) or 1.0
    # gutter harus benar-benar kosong (< 20% rata-rata) dan berada di tengah
    if gelap[gutter] > rata * 0.20:
        return [png]
    if not (w * 0.35 < gutter < w * 0.65):
        return [png]
    kiri = pathlib.Path(out_dir) / 'kol_kiri.png'
    kanan = pathlib.Path(out_dir) / 'kol_kanan.png'
    try:
        with Image.open(str(png)) as im:
            im.crop((0, 0, max(1, gutter - 8), h)).save(str(kiri))
            im.crop((min(w - 1, gutter + 8), 0, w, h)).save(str(kanan))
    except Exception:
        return [png]
    return [str(kiri), str(kanan)]


def _bagian_gambar(png, out_dir, jumlah=4, tumpang=0.04):
    """Potong halaman menjadi beberapa bagian vertikal (untuk psm 6).

    Indeks dan tabel panjang sering gagal bila diproses utuh; dipotong
    per bagian membuat tesseract fokus pada satu blok teks. Potongan ditulis
    ke `out_dir` (direktori sementara), BUKAN ke direktori job.
    """
    try:
        from PIL import Image
    except ImportError:
        return [png]
    hasil = []
    try:
        with Image.open(str(png)) as im:
            w, h = im.size
        tinggi = int(h / jumlah)
        tambah = int(tinggi * tumpang)
        dasar = pathlib.Path(out_dir)
        for i in range(jumlah):
            y1 = max(0, i * tinggi - tambah)
            y2 = min(h, (i + 1) * tinggi + tambah)
            out = dasar / f'bag_{i + 1}.png'
            with Image.open(str(png)) as im:
                im.crop((0, y1, w, y2)).save(str(out))
            hasil.append(str(out))
    except Exception:
        return [png]
    return hasil


def deteksi_layout(png):
    """Analisis cepat tata letak halaman (numpy saja, < 0.5 detik).

    Return dict:
      std      : kontras halaman (0-255). < INK_KOSONG → halaman kosong.
      dua_kolom: True bila ada gutter kosong di tengah (indeks/tabel).
      gutter   : posisi x gutter (piksel), 0 bila tidak ada.

    Ini dipakai untuk MEMILIH strategi OCR sebelum menjalankan tesseract,
    supaya halaman indeks tidak dibuang waktunya pada percobaan halaman utuh
    yang pasti mencampur dua kolom.
    """
    hasil = {'std': 0.0, 'dua_kolom': False, 'gutter': 0}
    try:
        import numpy as np
        from PIL import Image
        with Image.open(str(png)) as im:
            abu = im.convert('L')
            w, h = abu.size
            arr = np.array(abu)
    except Exception:
        return hasil
    if not arr.size:
        return hasil
    hasil['std'] = float(arr.std())
    if hasil['std'] < INK_KOSONG:
        return hasil
    # gutter: kolom paling sedikit piksel gelap di rentang 35-65% lebar
    gelap = (arr < 200).sum(axis=0)
    lo, hi = int(w * 0.38), int(w * 0.62)
    if hi <= lo:
        return hasil
    tengah = gelap[lo:hi]
    if not len(tengah):
        return hasil
    x = lo + int(tengah.argmin())
    rata = float(gelap.mean()) or 1.0
    tepi = float(np.median(gelap[lo:hi])) or 1.0
    # gutter sah: jauh lebih kosong dari median area tengah DAN dari rata-rata
    if gelap[x] <= min(rata, tepi) * 0.30:
        hasil['dua_kolom'] = True
        hasil['gutter'] = x
    return hasil


def baca_halaman_pintar(png, lang=None, tulis_log=None):
    """OCR satu halaman dengan strategi dipilih dari analisis tata letak.

    Urutan (berhenti begitu confidence >= CONF_BAIK):
      0. deteksi_layout() - cepat, tentukan dua kolom / kosong
      1. dua kolom → pecah per kolom, psm 6  (langsung, tanpa coba halaman utuh)
      2. psm 3 bahasa utama        - kasus umum, paling cepat
      3. psm 1 bahasa utama        - orientasi/layout otomatis
      4. psm 6 bahasa utama        - satu blok teks seragam
      5. bahasa kedua, psm 3       - naskah campuran
      6. potong 4 bagian, psm 6    - tabel/indeks panjang

    Skor = confidence rata-rata TSV, syarat minimal MIN_KATA kata.
    Hasil di bawah CONF_MIN dianggap sampah dan dikembalikan kosong.

    Return (teks, info) dengan info = {'conf', 'kata', 'psm', 'varian'}.
    """
    lang_utama = lang or 'nld+eng+ind'
    lang_cadangan = 'nld' if lang is None else None
    tmp = tempfile.mkdtemp(prefix='ocr_pintar_')
    percobaan = []
    nomor = 0
    layout = deteksi_layout(png)

    def coba(gambar, psm, varian, bahasa):
        nonlocal nomor
        nomor += 1
        prefix = str(pathlib.Path(tmp) / f'c{nomor}')
        teks, conf, nkata = _jalankan_tesseract(gambar, prefix, bahasa, psm)
        if nkata < MIN_KATA:
            return 0.0
        info = {'conf': round(conf, 1), 'kata': nkata, 'psm': psm, 'varian': varian}
        percobaan.append((conf, teks, info))
        return conf

    def terbaik():
        return max((p[0] for p in percobaan), default=0.0)

    def coba_kolom():
        nonlocal nomor
        kolom = _belah_kolom(png, tmp)
        if len(kolom) < 2:
            return 0.0
        gabung, bobot = [], []
        for k in kolom:
            nomor += 1
            prefix = str(pathlib.Path(tmp) / f'c{nomor}')
            teks, conf, nkata = _jalankan_tesseract(k, prefix, lang_utama, 6)
            if nkata >= MIN_KATA:
                gabung.append(teks)
                bobot.append((conf, nkata))
        if not gabung:
            return 0.0
        conf = statistics.mean(b for b, _ in bobot)
        nkata = sum(n for _, n in bobot)
        percobaan.append((conf, '\n\n'.join(gabung),
                          {'conf': round(conf, 1), 'kata': nkata, 'psm': 6,
                           'varian': 'kolom'}))
        return conf

    try:
        if layout['dua_kolom']:
            # Halaman dua kolom: memecah per kolom adalah SATU-SATUNYA strategi
            # yang benar. Percobaan halaman utuh hanya membuang waktu (hal
            # indeks Djambi 2020x2973 px: 1 percobaan ± 20 detik).
            coba_kolom()
            if terbaik() < CONF_MIN:
                coba(png, 3, 'utuh-psm3', lang_utama)
        else:
            for psm, nama in ((3, 'utuh-psm3'), (1, 'utuh-psm1'), (6, 'utuh-psm6')):
                coba(png, psm, nama, lang_utama)
                if terbaik() >= CONF_BAIK:
                    break

            if terbaik() < CONF_BAIK and lang_cadangan:
                coba(png, 3, 'utuh-psm3-cadangan', lang_cadangan)

            if terbaik() < CONF_BAIK:
                coba_kolom()      # ternyata dua kolom walau gutter tak terdeteksi

        if terbaik() < CONF_BAIK and not layout['dua_kolom']:
            bagian = _bagian_gambar(png, tmp, jumlah=4)
            if len(bagian) > 1:
                gabung, bobot = [], []
                for b in bagian:
                    nomor += 1
                    prefix = str(pathlib.Path(tmp) / f'c{nomor}')
                    teks, conf, nkata = _jalankan_tesseract(b, prefix, lang_utama, 6)
                    if nkata >= MIN_KATA:
                        gabung.append(teks)
                        bobot.append((conf, nkata))
                if gabung:
                    conf = statistics.mean(b for b, _ in bobot)
                    nkata = sum(n for _, n in bobot)
                    percobaan.append((conf, '\n\n'.join(gabung),
                                      {'conf': round(conf, 1), 'kata': nkata,
                                       'psm': 6, 'varian': 'potong-4'}))
    finally:
        if percobaan:
            _, teks_terbaik, info_terbaik = max(percobaan, key=lambda x: x[0])
        else:
            teks_terbaik, info_terbaik = '', {'conf': 0.0, 'kata': 0, 'psm': 0,
                                             'varian': 'gagal'}
        if tulis_log:
            ringkas = ', '.join(f"{p[2]['varian']}={p[0]:.1f}({p[2]['kata']}k)"
                                for p in percobaan) or 'semua gagal'
            tulis_log(f"    OCR pilih {info_terbaik['varian']} conf "
                      f"{info_terbaik['conf']} | percobaan: {ringkas}")
        # Dua tingkat penerimaan:
        #  - conf >= CONF_MIN selalu diterima
        #  - conf >= CONF_MIN_KATA_BANYAK diterima bila kata nyata banyak
        #    (halaman daftar isi: banyak titik penghubung menurunkan conf)
        layak = (info_terbaik['conf'] >= CONF_MIN or
                 (info_terbaik['conf'] >= CONF_MIN_KATA_BANYAK and
                  info_terbaik['kata'] >= MIN_KATA_BANYAK))
        if not layak:
            if tulis_log:
                tulis_log(f"    OCR ditolak: conf {info_terbaik['conf']} kata "
                          f"{info_terbaik['kata']} (halaman tanpa teks terbaca)")
            teks_terbaik, info_terbaik = '', {'conf': info_terbaik['conf'], 'kata': 0,
                                             'psm': info_terbaik['psm'],
                                             'varian': 'ditolak'}
        try:
            import shutil as _sh
            _sh.rmtree(tmp, ignore_errors=True)
        except Exception:
            pass
    return teks_terbaik, info_terbaik


def rasio_tinta(png):
    """Standar deviasi kecerahan halaman (0-255). Ukuran kasar "ada isi".

    Terukur pada Djambi HD (403 halaman):
      halaman kosong / kertas polos  → std 3,1-4,9
      halaman sampul berteks         → std 9,9
      halaman teks biasa             → std 13-34
    Ambang 8,0 memisahkan keduanya dengan jarak aman.
    Return 0.0 bila gambar tidak terbaca.
    """
    try:
        import numpy as np
        from PIL import Image
        with Image.open(str(png)) as im:
            arr = np.array(im.convert('L'))
        if not arr.size:
            return 0.0
        return float(arr.std())
    except Exception:
        return 0.0


def halaman_kosong(png):
    """True bila halaman tidak berisi teks maupun gambar bermakna."""
    return rasio_tinta(png) < INK_KOSONG
