"""Deteksi tata letak halaman dengan DocLayout-YOLO (model ONNX).

Kenapa modul ini ada
====================
Pipeline lama memakai geometri untuk menebak isi halaman (rasio piksel gelap,
posisi gutter). Cara itu GAGAL pada buku pindai seperti Djambi HD:

  - semua halaman berukuran sama 2020x2973 px, jadi peta penuh halaman tidak
    bisa dibedakan dari scan teks berdasarkan ukuran;
  - daftar isi punya celah lebar antara judul dan nomor halaman, sehingga
    deteksi gutter menganggapnya dua kolom → OCR dipecah dan hasilnya sampah
    ("WEE WV OPK OOP ci aie Nee").

Model DocLayout-YOLO (DocStructBench) memberi jawaban berbasis ISI: setiap
kotak diklasifikasi sebagai title / plain text / figure / table / abandon.
Dipakai untuk memutuskan:
  - halaman ini teks (→ OCR + terjemah) atau gambar (→ sematkan)?
  - ada gambar di dalam halaman teks? di mana kotaknya?
  - ada tabel? (tabel tidak boleh diterjemahkan sebagai paragraf)

Model: 72 MB, unduh sekali, disimpan di /srv/data/models/.
"""
import pathlib
import os

MODEL_PATH = pathlib.Path(os.getenv(
    'DOCLAYOUT_MODEL',
    '/srv/data/models/doclayout_yolo_docstructbench_imgsz1024.onnx'))

# Label kelas model DocStructBench (urutan sesuai metadata model).
LABELS = {
    0: 'title',
    1: 'plain text',
    2: 'abandon',
    3: 'figure',
    4: 'figure_caption',
    5: 'table',
    6: 'table_caption',
    7: 'table_footnote',
    8: 'isolate_formula',
    9: 'formula_caption',
}
# Kelas yang menandakan halaman berisi gambar/ilustrasi bermakna.
LABEL_GAMBAR = {'figure'}
# Kelas teks yang layak diterjemahkan.
LABEL_TEKS = {'plain text', 'title', 'figure_caption', 'table_caption',
              'table_footnote', 'isolate_formula', 'formula_caption'}

_sesi = None
_kunci_layout = None

# Model 72 MB + onnxruntime = ~235 MB RSS per proses. Runner memakai 4 worker
# paralel (env WORKERS). Di server 3,8 GB itu cukup untuk memicu OOM-kill,
# jadi inferensi layout diserialkan: satu halaman pada satu waktu. Model
# hanya 3,5 detik/halaman (640px), dan tidak ada gunanya menumpuk memori
# untuk 2 core CPU.
def _kunci():
    global _kunci_layout
    if _kunci_layout is None:
        from threading import Lock
        _kunci_layout = Lock()
    return _kunci_layout

# ---------------------------------------------------------------- ambang
# Semua ambang di bawah yaitu NISBAH (0-1) terhadap luas halaman, bukan
# angka piksel. Itu penting: pipeline ini harus jalan untuk buku pindai
# 2020x2973 (Djambi), jurnal A4, skripsi, komik, maupun majalah. Ambang
# piksel apa pun akan pecah begitu ukuran/dpi halaman berbeda.
#
# Semuanya bisa ditimpa lewat env supaya jenis dokumen baru bisa disetel
# tanpa ubah kode:
#   LAYOUT_INK_KOSONG      std dev kecerahan < ini + tak ada kotak teks
#                          → halaman kertas kosong (terukur 3-5 vs teks 13-40)
#   LAYOUT_TABEL_DOMINAN   porsi luas tabel agar halaman dianggap tabel murni
#   LAYOUT_TABEL_MIN       porsi luas tabel minimum agar ikut dipotong
#   LAYOUT_TEKS_CAMPUR     porsi luas teks agar halaman dianggap campuran
#   LAYOUT_GAMBAR_MIN      porsi luas gambar agar halaman dianggap gambar
INK_KOSONG = float(os.getenv('LAYOUT_INK_KOSONG', '8.0'))
TABEL_DOMINAN = float(os.getenv('LAYOUT_TABEL_DOMINAN', '0.30'))
TABEL_MIN = float(os.getenv('LAYOUT_TABEL_MIN', '0.05'))
TEKS_CAMPUR = float(os.getenv('LAYOUT_TEKS_CAMPUR', '0.25'))
GAMBAR_MIN = float(os.getenv('LAYOUT_GAMBAR_MIN', '0.08'))

# Ukuran masukan model. Model menerima bentuk dinamis; 640 px memberi hasil
# klasifikasi yang sama untuk keperluan pipeline (ada teks / ada gambar /
# ada tabel) dengan waktu inferensi 3,5 detik vs 10 detik pada 1024 px.
# Mesin ini 2 core, jadi selisih itu menentukan: 403 halaman = 24 menit vs
# 67 menit. Untuk dokumen dengan teks sangat kecil (majalah, komik) naikkan
# lewat env LAYOUT_IMGSZ=1024.
IMGSZ = int(os.getenv('LAYOUT_IMGSZ', '640'))


def _muat_model():
    """Muat sesi onnxruntime sekali (cache global). None bila model tidak ada."""
    global _sesi
    if _sesi is not None:
        return _sesi
    if not MODEL_PATH.exists():
        return None
    try:
        import onnxruntime as ort
        opsi = ort.SessionOptions()
        opsi.log_severity_level = 3          # senyapkan peringatan ort
        # 1 thread per sesi: runner sudah paralel 4 worker, jadi thread di
        # dalam ort hanya berebut 2 core. Mengurangi puncak memori juga.
        opsi.intra_op_num_threads = int(os.getenv('LAYOUT_THREADS', '1'))
        _sesi = ort.InferenceSession(str(MODEL_PATH), opsi,
                                     providers=['CPUExecutionProvider'])
        return _sesi
    except Exception:
        return None


def tersedia():
    """True bila model layout ada dan bisa dimuat."""
    return _muat_model() is not None


def deteksi_layout(png, conf_min=0.25):
    """Deteksi kotak tata letak satu halaman.

    Return dict:
      kotak   : list dict {label, conf, x1, y1, x2, y2} dalam piksel gambar
      teks    : jumlah kotak berkelas teks
      gambar  : jumlah kotak 'figure'
      tabel   : jumlah kotak 'table'
      rasio_gambar : luas kotak figure / luas halaman (0-1)

    Return None bila model tidak tersedia atau inferensi gagal — pemanggil
    harus punya jalur cadangan (geometri/OCR).
    """
    sesi = _muat_model()
    if sesi is None:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    try:
        with open(str(png), 'rb') as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h_asli, w_asli = img.shape[:2]
        ukuran = IMGSZ
        r = min(ukuran / h_asli, ukuran / w_asli)
        baru = (int(round(w_asli * r)), int(round(h_asli * r)))
        kecil = cv2.resize(img, baru, interpolation=cv2.INTER_LINEAR)
        # pad ke 1024x1024 (tengah)
        pad = np.full((ukuran, ukuran, 3), 114, dtype=np.uint8)
        y0 = (ukuran - baru[1]) // 2
        x0 = (ukuran - baru[0]) // 2
        pad[y0:y0 + baru[1], x0:x0 + baru[0]] = kecil
        # BGR→RGB, HWC→CHW, normalisasi
        masukan = pad[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        masukan = np.expand_dims(masukan, 0)
        with _kunci():
            keluaran = sesi.run(None, {'images': masukan})[0]
        # Model DocStructBench ONNX: output (batch, anchors, 6)
        #   [x1, y1, x2, y2, conf, class_id]  ← sudah NMS, kelas tunggal
        if keluaran.ndim == 3:
            baris = keluaran[0]
        else:
            baris = keluaran
        # dukung bentuk lama (batch, 4+1+nc) bila model lain dipakai
        if baris.shape[-1] > 6:
            hasil_akhir = []
            for pred in baris:
                skor = pred[5:]
                hasil_akhir.append([*pred[:4], float(skor.max()),
                                    float(skor.argmax())])
            baris = np.array(hasil_akhir) if hasil_akhir else baris

        kotak = []
        for pred in baris:
            conf = float(pred[4])
            if conf < conf_min:
                continue
            kelas = int(round(float(pred[5])))
            # koordinat pada gambar ber-pad → kembalikan ke gambar asli
            x1 = (float(pred[0]) - x0) / r
            y1 = (float(pred[1]) - y0) / r
            x2 = (float(pred[2]) - x0) / r
            y2 = (float(pred[3]) - y0) / r
            x1 = max(0.0, min(w_asli, x1))
            x2 = max(0.0, min(w_asli, x2))
            y1 = max(0.0, min(h_asli, y1))
            y2 = max(0.0, min(h_asli, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            kotak.append({'label': LABELS.get(kelas, f'kelas{kelas}'),
                          'conf': round(conf, 3),
                          'x1': round(x1, 1), 'y1': round(y1, 1),
                          'x2': round(x2, 1), 'y2': round(y2, 1)})
        luas_hal = float(w_asli * h_asli) or 1.0
        luas_gambar = sum((k['x2'] - k['x1']) * (k['y2'] - k['y1'])
                          for k in kotak if k['label'] in LABEL_GAMBAR)
        luas_tabel = sum((k['x2'] - k['x1']) * (k['y2'] - k['y1'])
                         for k in kotak if k['label'] == 'table')
        luas_teks = sum((k['x2'] - k['x1']) * (k['y2'] - k['y1'])
                        for k in kotak if k['label'] in LABEL_TEKS)
        # Kertas kosong sering "terdeteksi" sebagai figure raksasa: model
        # melihat tekstur/tepi scan. Ukuran teks-tinta membedakannya:
        # kertas kosong std dev kecerahan 3-5, halaman berisi 13-40.
        abu = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        std = float(abu.std())
        return {
            'kotak': kotak,
            'teks': sum(1 for k in kotak if k['label'] in LABEL_TEKS),
            'gambar': sum(1 for k in kotak if k['label'] in LABEL_GAMBAR),
            'tabel': sum(1 for k in kotak if k['label'] == 'table'),
            'rasio_gambar': round(luas_gambar / luas_hal, 4),
            'rasio_tabel': round(luas_tabel / luas_hal, 4),
            'rasio_teks': round(luas_teks / luas_hal, 4),
            'std': round(std, 2),
            'w': w_asli, 'h': h_asli,
        }
    except Exception:
        return None


def gabung_kotak(kotak, jarak_w=0.06, jarak_h=0.03):
    """Gabungkan kotak berdekatan (tabel yang terbelah baris, gambar + caption).

    Model kadang memecah satu tabel panjang menjadi beberapa kotak; memotong
    per kotak menghasilkan tabel terbelah dan tepi terpotong. Kotak yang
    berdekatan secara vertikal/horizontal digabung dulu menjadi satu bingkai.
    """
    if not kotak:
        return []
    sisa = sorted(kotak, key=lambda k: (k['y1'], k['x1']))
    gabung = True
    while gabung:
        gabung = False
        keluaran = []
        dipakai = [False] * len(sisa)
        for i, a in enumerate(sisa):
            if dipakai[i]:
                continue
            kotak_a = dict(a)
            wa = kotak_a['x2'] - kotak_a['x1']
            ha = kotak_a['y2'] - kotak_a['y1']
            for j in range(i + 1, len(sisa)):
                if dipakai[j]:
                    continue
                b = sisa[j]
                wb = b['x2'] - b['x1']
                hb = b['y2'] - b['y1']
                tumpang_x = (min(kotak_a['x2'], b['x2'])
                             - max(kotak_a['x1'], b['x1']))
                tumpang_y = (min(kotak_a['y2'], b['y2'])
                             - max(kotak_a['y1'], b['y1']))
                dekat_x = tumpang_x > 0.5 * min(wa, wb)
                dekat_y = tumpang_y > 0.5 * min(ha, hb)
                celah_y = b['y1'] - kotak_a['y2']
                celah_x = b['x1'] - kotak_a['x2']
                # tumpuk vertikal rapat (tabel berlanjut) atau horizontal rapat
                if (dekat_x and -0.01 * ha < celah_y < jarak_h * ha) or \
                   (dekat_y and -0.01 * wa < celah_x < jarak_w * wa):
                    kotak_a['x1'] = min(kotak_a['x1'], b['x1'])
                    kotak_a['y1'] = min(kotak_a['y1'], b['y1'])
                    kotak_a['x2'] = max(kotak_a['x2'], b['x2'])
                    kotak_a['y2'] = max(kotak_a['y2'], b['y2'])
                    kotak_a['conf'] = min(kotak_a['conf'], b['conf'])
                    wa = kotak_a['x2'] - kotak_a['x1']
                    ha = kotak_a['y2'] - kotak_a['y1']
                    dipakai[j] = True
                    gabung = True
            keluaran.append(kotak_a)
        sisa = keluaran
    return sisa


def lebarkan_ke_teks(k, kotak_semua, w, toleransi=0.35):
    """Lebarkan bingkai tabel ke lebar kolom teks halaman.

    Model sering memotong tepi kiri/kanan tabel: kotaknya mulai beberapa
    piksel di dalam garis tabel, sehingga kolom pertama terpotong. Tabel
    nyaris selalu selebar kolom teks, jadi bingkai dilebarkan ke batas
    kiri/kanan kotak teks yang beririsan secara vertikal.
    """
    if k.get('label') != 'table':
        return k
    kiri, kanan = k['x1'], k['x2']
    for t in kotak_semua:
        if t['label'] not in ('plain text', 'title', 'figure',
                              'table_caption', 'table_footnote'):
            continue
        # hanya kotak yang beririsan vertikal dengan tabel
        if t['y2'] < k['y1'] - 0.05 * (k['y2'] - k['y1']):
            continue
        if t['y1'] > k['y2'] + 0.05 * (k['y2'] - k['y1']):
            continue
        lebar_t = t['x2'] - t['x1']
        if lebar_t < 0.3 * w:
            continue                      # kolom sempit, bukan acuan
        kiri = min(kiri, t['x1'])
        kanan = max(kanan, t['x2'])
    hasil = dict(k)
    hasil['x1'] = max(0.0, kiri)
    hasil['x2'] = min(float(w), kanan)
    return hasil


def perluas_ke_header(k, kotak_semua, h, jarak=0.25):
    """Perluas bingkai tabel ke caption/header di atas & footnote di bawah.

    Model DocLayout-YOLO kadang memberi kotak tabel mulai dari baris data
    pertama, bukan dari baris header — akibatnya kolom "Onder-afdeelingen"
    dan judul kolom hilang dari potongan. Tabel tanpa header tidak terbaca.
    Kotak caption/footnote yang berdekatan secara vertikal disertakan.
    """
    if k.get('label') != 'table':
        return k
    tinggi = k['y2'] - k['y1']
    atas, bawah = k['y1'], k['y2']
    for t in kotak_semua:
        if t is k:
            continue
        if t['label'] not in ('table_caption', 'table_footnote',
                              'plain text', 'title'):
            continue
        # hanya kotak yang selebar/beririsan horizontal dengan tabel
        tumpang_x = (min(k['x2'], t['x2']) - max(k['x1'], t['x1']))
        if tumpang_x < 0.5 * (k['x2'] - k['x1']):
            continue
        celah_atas = k['y1'] - t['y2']
        celah_bawah = t['y1'] - k['y2']
        if -0.02 * tinggi <= celah_atas <= jarak * tinggi:
            atas = min(atas, t['y1'])
        if -0.02 * tinggi <= celah_bawah <= jarak * tinggi:
            bawah = max(bawah, t['y2'])
    hasil = dict(k)
    hasil['y1'] = max(0.0, atas)
    hasil['y2'] = min(float(h), bawah)
    return hasil


def potong_kotak(png, kotak, keluar_dir, awalan, margin=0.03, kualitas=88,
                 kotak_semua=None):
    """Potong area kotak (tabel/gambar) dari halaman, simpan sebagai JPEG.

    Untuk halaman "campuran" (teks naratif + tabel/gambar), menyisipkan
    seluruh halaman menduplikasi teks: teks asli Belanda + terjemahan.
    Yang dibutuhkan pembaca hanya tabel/gambarnya. Fungsi ini memotong
    kotak yang dimaksud model, jadi teks tetap diterjemahkan sementara
    tabel tampil utuh.

    Return list path file yang berhasil dibuat.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    try:
        with open(str(png), 'rb') as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return []
    except Exception:
        return []
    h, w = img.shape[:2]
    kotak = gabung_kotak(kotak)
    if kotak_semua:
        kotak = [lebarkan_ke_teks(k, kotak_semua, w) for k in kotak]
        kotak = [perluas_ke_header(k, kotak_semua, h) for k in kotak]
    hasil = []
    for i, k in enumerate(kotak):
        mx = int((k['x2'] - k['x1']) * margin)
        my = int((k['y2'] - k['y1']) * margin)
        x1 = max(0, int(k['x1']) - mx)
        y1 = max(0, int(k['y1']) - my)
        x2 = min(w, int(k['x2']) + mx)
        y2 = min(h, int(k['y2']) + my)
        # buang potongan yang terlalu kecil (hiasan/garis)
        if (x2 - x1) < w * 0.15 or (y2 - y1) < h * 0.04:
            continue
        potong = img[y1:y2, x1:x2]
        nama = f"{awalan}_{i + 1}.jpg"
        tujuan = pathlib.Path(keluar_dir) / nama
        try:
            cv2.imwrite(str(tujuan), potong,
                        [int(cv2.IMWRITE_JPEG_QUALITY), kualitas])
            hasil.append(str(tujuan))
        except Exception:
            continue
    return hasil


def klasifikasi_halaman(png):
    """Ringkas isi halaman untuk keputusan pipeline.

    Return dict {'jenis': ..., 'alasan': ...} dengan jenis:
      'kosong'   : tidak ada kotak teks maupun gambar
      'teks'     : ada teks, gambar hanya hiasan kecil
      'gambar'   : gambar menutupi sebagian besar halaman, teks sedikit
      'campuran' : teks dan gambar sama-sama berarti
      'tabel'    : ada kotak tabel besar

    Return None bila model tidak tersedia.
    """
    hasil = deteksi_layout(png)
    if hasil is None:
        return None
    return klasifikasi_dari_data(hasil)


def klasifikasi_dari_data(hasil):
    """Klasifikasi dari dict hasil `deteksi_layout` — tanpa sentuh gambar.

    Dipisahkan supaya ambang bisa disetel ulang dari data mentah yang
    tersimpan (403 halaman) tanpa render ulang: render 403 halaman makan
    60 menit, evaluasi ulang aturan hanya butuh detik.
    """
    teks, gambar = hasil['teks'], hasil['gambar']
    rasio = hasil['rasio_gambar']
    rasio_tabel = hasil.get('rasio_tabel', 0.0)
    rasio_teks = hasil.get('rasio_teks', 0.0)
    std = hasil.get('std', 99.0)
    # Kontras rendah hanya sinyal kosong jika model juga tidak mendeteksi
    # gambar/tabel. Peta, tulisan tangan, atau figur gelap pada kertas rata
    # tetap harus dipertahankan (Djambi p4/p402/p403 terbukti kasus nyata).
    if (std < INK_KOSONG and teks == 0 and gambar == 0
            and hasil.get('tabel', 0) == 0):
        return {'jenis': 'kosong', 'alasan': f'std {std:.1f} dan tanpa kotak bermakna'}
    if teks == 0 and gambar == 0 and hasil.get('tabel', 0) == 0:
        return {'jenis': 'kosong', 'alasan': 'tidak ada kotak teks/gambar/tabel'}
    # Tabel hanya menguasai halaman bila luasnya melebihi luas teks.
    # Terukur: hal 113 punya 24 kotak teks + 1 kotak 'table' kecil (80%
    # teks naratif) — menghitung JUMLAH kotak membuatnya salah dibuang.
    if rasio_tabel >= TABEL_DOMINAN and rasio_tabel > rasio_teks:
        return {'jenis': 'tabel',
                'alasan': f"tabel {rasio_tabel:.0%} vs teks {rasio_teks:.0%}"}
    if rasio_tabel > TABEL_MIN and rasio_teks > TEKS_CAMPUR:
        return {'jenis': 'campuran',
                'alasan': f"tabel {rasio_tabel:.0%} + teks {rasio_teks:.0%}"}
    if teks <= 2 and rasio >= 0.35:
        return {'jenis': 'gambar',
                'alasan': f'teks {teks} kotak, gambar {rasio:.0%} halaman'}
    if rasio >= 0.55 and teks <= 4:
        return {'jenis': 'gambar',
                'alasan': f'gambar {rasio:.0%} halaman, teks {teks} kotak'}
    if gambar > 0 and rasio >= GAMBAR_MIN:
        return {'jenis': 'campuran',
                'alasan': f'teks {teks} kotak, gambar {rasio:.0%} halaman'}
    return {'jenis': 'teks', 'alasan': f'teks {teks} kotak, gambar {rasio:.0%}'}
