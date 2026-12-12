#!/usr/bin/env python3
"""Book translator runner – job-aware, paralel, fail-safe.

Pipeline per halaman:
  1. Ambil teks: pdftotext (PDF ber-teks, CEPAT) → jika < 25 kata,
     render PNG + OCR (vision LLM jika USE_VISION=1, fallback tesseract).
  2. Halaman < 25 kata = ilustrasi → sematkan PNG.
  3. Deteksi tabel/daftar-isi → full-page image, skip terjemahan.
  4. LLM translate (auto-detect bahasa → Indonesia; sumber Indonesia
     langsung lolos tanpa LLM), cache SQLite, anti-truncation.
  5. Baris OCR digabung menjadi paragraf alami (dehyphenation).
  6. Tulis page_NNNN.html secara atomik (tmp + rename).

Paralel: ThreadPoolExecutor (env WORKERS, default 4).
Fail-safe: multi-sweep — halaman gagal diulang di sweep berikutnya.
Resume: page_NNNN.html yang sudah ada dianggap selesai (idempotent).
MAX_PAGE otomatis di-clamp ke jumlah halaman riil PDF → tidak ada lagi
"phantom pages" (missing pages di luar isi buku).
"""
import pathlib, subprocess, shutil, sys, time, json, traceback, os, re, hashlib, sqlite3, signal
import urllib.request, urllib.error
from html import escape as _esc
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from translate import chat

_pdf_env = os.getenv('PDF', '')
if not _pdf_env:
    raise RuntimeError("PDF env var required. Set to path of the job's book.pdf.")
PDF = pathlib.Path(_pdf_env)
# WORK_DIR WAJIB - fallback ke full_book_build = bug source folder campuran!
_work_env = os.getenv('WORK_DIR', '')
if not _work_env:
    raise RuntimeError("WORK_DIR environment variable is required. Set to job directory (e.g., jobs/<jobid>/).")
WORK_DIR = pathlib.Path(_work_env)
if not PDF.exists():
    raise FileNotFoundError(f"PDF not found: {PDF}")
if not (WORK_DIR / 'book.pdf').exists():
    raise FileNotFoundError(f"book.pdf not found in WORK_DIR — not a valid job directory: {WORK_DIR}")
# Validate job context — WORK_DIR harus ada meta.json yang match BOOK_TITLE
meta_file = WORK_DIR / 'meta.json'
if not meta_file.exists():
    raise FileNotFoundError(f"meta.json not found in WORK_DIR — not a valid job directory: {WORK_DIR}")
meta = json.loads(meta_file.read_text())


def _norm_title(s):
    """Normalisasi judul untuk perbandingan: alfanumerik lowercase saja,
    setelah token sumber file (PDFDrive, Annas Archive, Z-Library, libgen)
    dibuang. 'Judul -- PDFDrive' == 'judul'."""
    s = re.sub(r'(?i)\b(pdfdrive|annas?\s*archive|z-?library|libgen|b-ok|'
               r'epub\s*bud|isbn\d*)\b', ' ', s or '')
    s = re.sub(r'(?<![0-9a-fA-F])[0-9a-fA-F]{32,}(?![0-9a-fA-F])', ' ', s)
    return re.sub(r'[^a-z0-9]+', '', s.lower())


expected_title = (meta.get('title') or meta.get('filename', '')).replace('.pdf', '')
book_title = os.getenv('BOOK_TITLE', '')
# Bandingkan bentuk ternormalisasi: app mengirim judul yang sudah dibersihkan
# (clean_book_name) sehingga karakter seperti '—', '_', hash, atau suffix
# 'PDFDrive' boleh berbeda tanpa mematikan job. Bug lama: perbandingan mentah
# membuat setiap retry langsung mati dengan 'BOOK_TITLE mismatch'.
if book_title and expected_title and _norm_title(book_title) != _norm_title(expected_title):
    raise RuntimeError(f"BOOK_TITLE mismatch! meta={expected_title!r}, env={book_title!r}")
WORK_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR = WORK_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = WORK_DIR / "state.json"
PAGES_FILE = WORK_DIR / "pages.json"      # status per halaman (fail-safe)
ERROR_LOG = WORK_DIR / "error.log"
EPUB_PATH = pathlib.Path(os.getenv('EPUB_PATH', str(WORK_DIR / 'terjemahan.epub')))
MAX_PAGE = int(os.getenv('MAX_PAGE', '480'))
BATCH = int(os.getenv('BATCH_SIZE', '10'))          # ukuran gelombang (EPUB di-rebuild tiap gelombang)
WORKERS = max(1, int(os.getenv('WORKERS', '4')))    # paralel LLM calls
SWEEPS = int(os.getenv('SWEEPS', '3'))              # maksimum sweep untuk halaman yang gagal
BOOK_TITLE = os.getenv('BOOK_TITLE', 'Terjemahan Buku')
# Judul bersih untuk metadata EPUB: suffix sumber file (PDFDrive, Annas
# Archive, Z-Library, domain) bukan bagian judul buku.
_RE_JUNK_TITLE = re.compile(
    r'(?i)\s*[—\-–,:]?\s*\b(pdfdrive|annas?\s*archive|z-?library|libgen|b-ok|epub\s*bud)\b\.?')
BOOK_TITLE = re.sub(r'\s{2,}', ' ', _RE_JUNK_TITLE.sub(' ', BOOK_TITLE)).strip(' —-,') \
    or 'Terjemahan Buku'
CACHE_DB = pathlib.Path(os.getenv('CACHE_DB', str(WORK_DIR / 'cache.sqlite')))  # per-job, bukan global
TEST_FAIL_PAGES = set(int(x) for x in os.getenv('TEST_FAIL_PAGES', '').split(',') if x.strip())
# PRESERVE_IMAGES=1 → setiap halaman: PNG selalu di-embed + teks tetap diterjemahkan
PRESERVE_IMAGES = os.getenv('PRESERVE_IMAGES', '0') == '1'
# --- Vision OCR: pakai model vision (multimodal) untuk render+OCR halaman scan
# Aktifkan dengan: USE_VISION=1  (fallback ke tesseract jika vision gagal)
USE_VISION = os.getenv('USE_VISION', '0') == '1'
# Lebar gambar yang dikirim ke vision (px). 1600 = akurasi OCR teks rapat;
# turun otomatis ke 1280 bila provider menolak gambar besar (HTTP 400/413).
VISION_WIDTH = int(os.getenv('VISION_WIDTH', '1600'))

# ---------------------------------------------------------------- pdf utils
def pdf_page_count():
    """Jumlah halaman riil PDF: pypdf → pdfinfo. 0 jika keduanya gagal."""
    try:
        import pypdf
        with open(PDF, 'rb') as fh:
            return len(pypdf.PdfReader(fh).pages)
    except Exception:
        pass
    try:
        out = subprocess.run(['pdfinfo', str(PDF)],
                             capture_output=True, text=True, timeout=60).stdout
        for line in out.splitlines():
            if line.startswith('Pages:'):
                return int(line.split(':')[1].strip())
    except Exception:
        pass
    return 0

# ---------------------------------------------------------------- table/TOC detect
# Halaman tabel / daftar isi → full-page image + terjemahan diskip.
# Deteksi: kata kunci (word-boundary, bukan substring) + pola struktur
# (paragraf pendek banyak + baris berangka) + TANPA paragraf naratif panjang.
TABLE_KEYWORDS = [
    # Kata kunci SPESIFIK tabel & statistik. Jangan masukkan kata umum
    # Belanda seperti 'aantal'/'hoogte'/'gemiddeld': kata itu muncul di
    # prosa biasa dan dulu menyebabkan halaman naratif (Midden-Sumatra
    # hlm 88, 112, 133, ...) salah dianggap tabel → terjemahannya hilang.
    'tabel', 'statistik', 'curah hujan', 'regenval', 'waarneming',
    'observatie', 'stationsnaam', 'tabel 1',
    # TOC/index markers
    'daftar isi', 'inhoudsopgave', 'table of contents', 'indeks', 'lampiran',
]
TOC_TITLE_RE = re.compile(r'\b(daftar isi|inhoudsopgave|table of contents|register van)\b')
# Judul daftar isi/daftar gambar di baris-baris awal halaman. Diperiksa hanya
# pada 3 baris pertama supaya kata 'inhoud' di tengah prosa tidak memicu.
TOC_HEAD_RE = re.compile(
    r'\b(lijst der platen|lijst van platen|lijst der kaarten|daftar isi|'
    r'daftar gambar|daftar peta|inhoudsopgave|inhoud|table of contents|'
    r'list of plates|register van)\b')
TABLE_MIN_SHORT_RATIO = 0.70   # >=70% paragraf <=8 kata = pola tabel
TABLE_MIN_P = 6                # minimal paragraf agar layak dinilai
TABLE_MAX_PARA_WORDS = 30      # ada 1 paragraf >30 kata → naratif, bukan tabel
TABLE_AVG_PARA_WORDS = 14      # rata-rata kata/paragraf harus pendek
# Deteksi struktural dari `pdftotext -layout` (sumber paling andal):
# baris daftar isi berakhir dengan nomor halaman, baris tabel punya >=3 angka.
STRUKTUR_MIN_GARIS = 6
STRUKTUR_MIN_RASIO = 0.25      # >=25% baris berpola → tabel/TOC


def struktur_baris(text):
    """Statistik baris teks ber-layout (`pdftotext -layout`).

    Halaman prosa: hampir tidak ada baris yang berakhir nomor halaman
    (Midden-Sumatra: <=1,4%), halaman daftar isi: 36-47%. Pemisahnya tajam,
    jadi deteksi tidak perlu menebak dari kata kunci.
    """
    lines = [l.strip() for l in (text or '').splitlines() if l.strip()]
    garis = len(lines)
    if garis < STRUKTUR_MIN_GARIS:
        return {'garis': garis, 'bernomor': 0, 'padat': 0,
                'rasio_bernomor': 0.0, 'rasio_padat': 0.0, 'rata_kata': 0.0}
    bernomor = padat = 0
    for l in lines:
        m = re.match(r'^(.*?)(\d{1,4})\s*[.)]?\s*$', l)
        if m and not re.search(r'\d', m.group(1)) and re.search(r'[A-Za-z]{3,}', m.group(1)):
            bernomor += 1        # label teks ... nomor halaman
        if len(re.findall(r'\d+(?:[.,]\d+)?', l)) >= 3:
            padat += 1           # baris isi tabel angka
    kata = sum(len(l.split()) for l in lines)
    return {'garis': garis, 'bernomor': bernomor, 'padat': padat,
            'rasio_bernomor': bernomor / garis,
            'rasio_padat': padat / garis,
            'rata_kata': kata / garis}


def tabel_dari_struktur(struktur):
    """True bila statistik baris menunjukkan pola tabel/daftar isi."""
    if not struktur or struktur.get('garis', 0) < STRUKTUR_MIN_GARIS:
        return False
    return (struktur.get('rasio_bernomor', 0.0) >= STRUKTUR_MIN_RASIO
            or struktur.get('rasio_padat', 0.0) >= STRUKTUR_MIN_RASIO)


def teks_layout_halaman(p):
    """Teks halaman dengan tata letak dipertahankan (pdftotext -layout)."""
    try:
        r = subprocess.run(
            ['pdftotext', '-layout', '-f', str(p), '-l', str(p),
             str(PDF), '-'],
            capture_output=True, text=True, timeout=120)
        return r.stdout or ''
    except Exception:
        return ''


def judul_daftar_di_atas(text, max_baris=2):
    """True bila baris teratas halaman adalah judul daftar isi/gambar.

    Dibatasi 2 baris dan <=8 kata: judul daftar selalu pendek dan berada di
    paling atas ("LIJST DER PLATEN.", "INHOUD."). Kata 'inhoud' yang muncul
    di tengah kalimat prosa tidak boleh memicu deteksi.
    """
    lines = [l.strip() for l in (text or '').splitlines() if l.strip()]
    for l in lines[:max_baris]:
        if len(l.split()) > 8:
            continue
        if TOC_HEAD_RE.search(l.lower()):
            return True
    return False


def halaman_tabel_atau_toc(p, raw_text):
    """True bila halaman berpola tabel/daftar isi → gambar penuh, tanpa terjemahan.

    Urutan bukti: judul daftar di baris atas, struktur baris layout, lalu pola
    paragraf. Halaman prosa TIDAK boleh masuk: dulu 12 halaman naratif
    Midden-Sumatra kehilangan terjemahan karena kata umum 'aantal'/'hoogte'
    dihitung sebagai kata kunci tabel.
    """
    layout_text = teks_layout_halaman(p)
    if judul_daftar_di_atas(layout_text):
        return True, 'judul daftar isi/platen di bagian atas halaman'
    struktur = struktur_baris(layout_text)
    if tabel_dari_struktur(struktur):
        return True, (f"struktur baris {struktur['bernomor']}/{struktur['garis']} "
                      f"bernomor, {struktur['padat']} padat angka")
    if looks_like_table_or_toc(raw_text):
        return True, 'pola paragraf pendek + kata kunci'
    return False, ''

def looks_like_table_or_toc(text, html=None):
    """Deteksi pola tabel/daftar-isi dari teks halaman.
    text: teks mentah halaman; html: page_*.html bila ada.
    Return True → sisipkan full-page image, terjemahan diskip.
    Konservatif: lebih baik tabel lolos ke LLM daripada halaman naratif
    salah diskip (yang hilang dari buku)."""
    src = html or text
    paras = re.findall(r'<p[^>]*>(.*?)</p>', src, flags=re.DOTALL)
    paras = [re.sub(r'<[^>]+>', '', p).strip() for p in paras]
    if not paras:
        paras = [ln.strip() for ln in text.splitlines() if ln.strip()]
    paras = [p for p in paras if p]
    if len(paras) < TABLE_MIN_P:
        return False

    word_counts = [len(p.split()) for p in paras]
    short_ratio = sum(1 for w in word_counts if w <= 8) / len(paras)
    if short_ratio < TABLE_MIN_SHORT_RATIO:
        return False
    if max(word_counts) > TABLE_MAX_PARA_WORDS:      # ada kalimat panjang → naratif
        return False
    if sum(word_counts) / len(paras) > TABLE_AVG_PARA_WORDS:
        return False

    low = src.lower()
    kw_hits = sum(1 for k in TABLE_KEYWORDS
                  if re.search(rf'\b{re.escape(k)}\b', low))
    is_toc = bool(TOC_TITLE_RE.search(low))
    number_rows = sum(1 for p in paras if re.search(r'\d', p))
    return kw_hits >= 2 or is_toc or number_rows >= max(8, len(paras) // 2)

_stop = False          # SIGTERM → selesaikan halaman aktif, lalu stop
_DETECTED_LANG = None  # bahasa sumber, di-cache per-proses dari file per-job
_state_lock = Lock()

# ---------------------------------------------------------------- state
def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {}

def save_state(page=None, status="running", **extra):
    with _state_lock:
        try:
            st = load_state()
            if page is not None:
                st['last_page'] = max(st.get('last_page', 0), page)
            st['status'] = status
            st['done_pages'] = len(list(WORK_DIR.glob('page_*.html')))
            st['total_pages'] = MAX_PAGE
            st['updated_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
            st.update(extra)
            tmp = STATE_FILE.with_suffix('.tmp')
            tmp.write_text(json.dumps(st))
            tmp.replace(STATE_FILE)
        except OSError as e:
            # state.json best-effort — sumber kebenaran tetap page_*.html
            print(f"[warn] gagal menulis state.json: {e}", flush=True)

def load_pages_status():
    if PAGES_FILE.exists():
        try:
            return json.loads(PAGES_FILE.read_text())
        except Exception:
            pass
    return {}

def save_pages_status(ps):
    try:
        tmp = PAGES_FILE.with_suffix('.tmp')
        tmp.write_text(json.dumps(ps, indent=1))
        tmp.replace(PAGES_FILE)
    except OSError as e:
        print(f"[warn] gagal menulis pages.json: {e}", flush=True)

def classify_error(exc):
    """Klasifikasikan error → kategori manusia-bisa-baca."""
    s = str(exc).lower()
    if '402' in s or 'payment' in s:
        return 'quota(402)', 'skip model lain'
    if '429' in s or 'too many' in s:
        return 'limit(429)', 'cooldown otomatis'
    if 'timeout' in s or 'timed out' in s:
        return 'timeout', 'retry model berikut'
    if 'extra data' in s or 'json' in s:
        return 'parse(json)', 'fallback tesseract'
    if 'image' in s and 'url' in s:
        return 'vision(gambar)', 'fallback tesseract'
    return type(exc).__name__, 'lihat error.log'

def log_error(page, exc):
    cat, action = classify_error(exc)
    err = f"[Hal {page}] ERROR: {cat:16s} → {action} | {type(exc).__name__}: {exc}"
    print(err, file=sys.stderr, flush=True)
    with ERROR_LOG.open("a") as f:
        f.write(err + "\n" + traceback.format_exc() + "\n")

# ---------------------------------------------------------------- cache
def cache_get(src_text):
    """Ambil terjemahan dari cache (hash teks sumber)."""
    try:
        h = hashlib.sha1(src_text.encode()).hexdigest()
        con = sqlite3.connect(CACHE_DB, timeout=10)
        row = con.execute("SELECT tgt FROM translations WHERE h=?", (h,)).fetchone()
        con.close()
        if row and row[0]:
            return row[0]
    except Exception:
        pass
    return None

def cache_put(src_text, tgt_text):
    try:
        h = hashlib.sha1(src_text.encode()).hexdigest()
        con = sqlite3.connect(CACHE_DB, timeout=10)
        con.execute("CREATE TABLE IF NOT EXISTS translations (h TEXT PRIMARY KEY, src TEXT, tgt TEXT, created REAL)")
        con.execute("INSERT OR REPLACE INTO translations VALUES (?,?,?,?)", (h, src_text[:2000], tgt_text, time.time()))
        con.commit()
        con.close()
    except Exception:
        pass

# ---------------------------------------------------------------- epub
# ---------------------------------------------------------------- struktur bab
_RE_HEADING_CANDIDATE = re.compile(r'^[A-Z0-9][A-Z0-9 \-\'’&.,:!?()/]+$')


def _page_heading_candidates(html):
    """Baris pendek HURUF KAPITAL di satu halaman yang layak jadi judul bab.
    Return list teks kandidat (biasanya 1: running head halaman itu)."""
    paras = re.findall(r'<p[^>]*>(.*?)</p>', html, flags=re.DOTALL)
    out = []
    for p in paras:
        t = re.sub(r'<[^>]+>', '', p).strip()
        t = re.sub(r'\s+', ' ', t)
        if not t or len(t) > 80 or not t:
            continue
        words = t.split()
        if len(words) < 2:          # satu kata kapital = bukan judul bab
            continue
        # harus dominan kapital
        letters = [c for c in t if c.isalpha()]
        if not letters:
            continue
        upper = sum(1 for c in letters if c.isupper())
        if upper / len(letters) < 0.8:
            continue
        # kalimat isi yang kebetulan kapital: banyak titik/koma atau terlalu panjang
        if t.count('.') > 1 or t.count(',') > 2:
            continue
        out.append(t)
    return out


def detect_headings(pages, min_hits=5):
    """Deteksi judul bab dari kumpulan halaman (list of (nomor, html)).

    Logika: judul bab muncul sebagai running head di header tiap halaman,
    sehingga teksnya berulang di banyak halaman berurutan. Kandidat dengan
    kemunculan >= min_hits dianggap judul bab; halaman pertama kemunculannya
    adalah awal bab.

    Return: list dict {'page': nomor_halaman_awal, 'title': judul, 'hits': n}
    terurut naik berdasarkan nomor halaman. Bila tidak ada kandidat, return [].
    """
    from collections import Counter, defaultdict
    hits = Counter()
    first_page = {}
    for num, html in pages:
        cands = set(_page_heading_candidates(html))
        for c in cands:
            hits[c] += 1
            if c not in first_page or num < first_page[c]:
                first_page[c] = num

    bab = [{'page': first_page[t], 'title': t, 'hits': n}
           for t, n in hits.items() if n >= min_hits]
    # buang judul yang merupakan bagian dari judul lain (mis. sub-judul)
    bab.sort(key=lambda d: d['page'])
    hasil = []
    for b in bab:
        if hasil and b['page'] == hasil[-1]['page']:
            continue        # dua judul di halaman yang sama: ambil yang pertama
        # Dua judul sangat mirip dalam jarak dekat = satu bab yang judulnya
        # bergeser antar halaman (mis. 'BERBICARA...' lalu 'BERTUTUR...').
        # JANGAN pakai uji substring: 'DI BANDARA' adalah bab tersendiri,
        # bukan sub-judul dari 'DI BANDARA LAIN'.
        if hasil:
            prev = hasil[-1]
            if b['page'] - prev['page'] <= 12 and _mirip(prev['title'], b['title']) > 0.6:
                continue
        hasil.append(b)
    return hasil


def _mirip(a, b):
    """Kemiripan dua judul (0..1) berbasis kata yang sama."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(len(wa), len(wb))


def update_epub():
    """Bangun ulang EPUB dari page_*.html (atomic-ish).

    Struktur: tiap bab menjadi bagian sendiri (h1) sehingga pandoc memecah
    EPUB per bab dan daftar isi berisi judul bab nyata, bukan 'Halaman N'.
    Nomor halaman asli dipertahankan sebagai anchor kecil untuk rujukan.
    """
    pages = sorted(WORK_DIR.glob("page_*.html"))
    css = """
    body { font-family: Georgia, 'Times New Roman', serif; font-size: 1em;
           line-height: 1.6; margin: 0 5%; text-align: justify; hyphens: auto; }
    h1.chapter-title { font-size: 1.6em; font-weight: bold; margin: 0 0 1.2em 0;
         text-align: center; color: #111; page-break-before: always;
         line-height: 1.25; }
    h2 { font-size: 1.3em; font-weight: bold; margin: 1.5em 0 0.6em 0;
         text-align: center; color: #1a1a1a; border-bottom: 1px solid #ccc;
         padding-bottom: 0.3em; }
    p { margin: 0 0 0.9em 0; text-indent: 0; }
    .page-number { font-size: 0.7em; color: #999; text-align: center;
                   margin: 1.4em 0 0.4em 0; letter-spacing: 0.08em; }
    .illustration-wrapper { margin: 1.5em 0; text-align: center;
                            page-break-inside: avoid; }
    .illustration-wrapper figure { margin: 0; padding: 0; }
    .illustration-wrapper img { max-width: 100%; height: auto;
        display: block; margin: 0 auto; border: 1px solid #ddd;
        border-radius: 3px; padding: 4px; background: #fff; }
    .illustration-wrapper figcaption { font-size: 0.85em; font-style: italic;
        color: #555; margin-top: 0.5em; padding: 0 1em; line-height: 1.4; }
    .page-image { margin: 1em 0; text-align: center;
                  page-break-inside: avoid; }
    .page-image img { max-width: 100%; height: auto; }
    """
    # Baca semua halaman sekali, lalu deteksi struktur bab.
    isi = []
    for pf in pages:
        try:
            num = int(re.search(r'(\d+)', pf.stem).group(1))
        except Exception:
            num = len(isi) + 1
        isi.append((num, pf.read_text(errors="replace")))

    bab = detect_headings(isi)
    bab_at = {b['page']: b['title'] for b in bab}
    used_titles = set()

    xhtml = [
        "<?xml version='1.0' encoding='UTF-8'?>",
        "<!DOCTYPE html>",
        "<html xmlns='http://www.w3.org/1999/xhtml' lang='id'>",
        f"<head><meta charset='utf-8'/><title>{_esc(BOOK_TITLE)}</title>",
        f"<style type='text/css'>{css}</style></head>",
        "<body>",
    ]
    for num, html in isi:
        if num in bab_at:
            judul = _esc(bab_at[num])
            xhtml.append(f"<h1 class='chapter-title' id='bab-{num}'>{judul}</h1>")
            used_titles.add(bab_at[num])
            # running head yang sama tidak perlu diulang sebagai paragraf
            html = re.sub(
                r'<p[^>]*>\s*' + re.escape(bab_at[num]).replace(r'\ ', r'\s+') + r'\s*</p>\s*',
                '', html, count=1)
        # nomor halaman jadi anchor kecil, bukan judul
        html = html.replace(f"<h2>Halaman {num}</h2>",
                            f"<p class='page-number' id='hal-{num}'>— {num} —</p>")
        html = re.sub(r'<h2>Halaman \d+( \(Ilustrasi\))?</h2>\s*', '', html)
        xhtml.append(html)
    xhtml.extend(["</body>", "</html>"])
    book_file = WORK_DIR / "book.xhtml"
    book_file.write_text("\n".join(xhtml))

    cmd = [
        "pandoc", str(book_file), "-o", str(EPUB_PATH),
        "--metadata", f"title={BOOK_TITLE}",
        "--metadata", "lang=id",
        "--toc", "--toc-depth=1",
        "--split-level=1",
        f"--resource-path={WORK_DIR}",
    ]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        raise RuntimeError("pandoc tidak ditemukan — pasang pandoc untuk membangun EPUB")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"pandoc gagal (rc={e.returncode}) — EPUB tidak dibangun")
    if bab:
        print(f"[epub] {len(bab)} bab terdeteksi → EPUB dipecah per bab", flush=True)
    else:
        print("[epub] tidak ada judul bab terdeteksi → EPUB satu bagian", flush=True)

# ---------------------------------------------------------- translate
def detect_language(nl_text):
    """Deteksi bahasa sumber — heuristik kata kunci (tanpa asumsi, tanpa default 'Dutch').
    Hasil di-cache per-proses + file PER-JOB (tidak bocor antar job)."""
    global _DETECTED_LANG
    if _DETECTED_LANG:
        return _DETECTED_LANG
    # lanjutkan deteksi job sebelumnya (retry tidak mendeteksi ulang)
    lang_file = WORK_DIR / 'detected_lang.txt'
    if lang_file.exists():
        try:
            prev = lang_file.read_text().strip()
            if prev:
                _DETECTED_LANG = prev
                return prev
        except Exception:
            pass
    low = " " + nl_text[:2000].lower() + " "

    scores = {
        'Dutch': sum(low.count(w) for w in [
            ' het ', ' een ', ' van ', ' de ', ' en ', ' zijn ', ' wordt ',
            ' niet ', ' ook ', ' deze ', ' door ', ' werd ', ' kan ',
            'gezicht', 'haven', 'eiland', 'bewoner', 'volgens',
            'inlandsche', 'residentie', 'tijdvak', 'waarneming']),
        'English': sum(low.count(w) for w in [
            ' the ', ' and ', ' of ', ' to ', ' in ', ' was ', ' were ',
            ' this ', ' that ', ' with ', ' from ', ' his ', ' had ',
            ' which ', ' their ', ' forces ', ' soldiers ', ' unit ']),
        'Indonesian': sum(low.count(w) for w in [
            ' yang ', ' dan ', ' dengan ', ' untuk ', ' tidak ', ' adalah ',
            ' pada ', ' dari ', ' ini ', ' itu ', ' telah ', ' akan ']),
    }
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        # Tidak ada kata kunci dikenal → tanya LLM, jangan asumsikan
        try:
            resp = chat(
                "What language is this text? Reply with the language name in "
                "English only, one word, nothing else.\n\n" + nl_text[:400])
            best = (resp or "").strip().splitlines()[0][:40] or "Unknown"
        except Exception:
            best = "Unknown"

    _DETECTED_LANG = best
    try:
        lang_file.write_text(best)
    except Exception:
        pass
    print(f"[lang] Bahasa sumber terdeteksi: {best} (skor: {scores})", flush=True)
    return best

# ---------------------------------------------------------------- teks bersih
# Baris header/footer pemindai/penerbit yang berulang di ratusan halaman.
# Dibuang SEBELUM teks dikirim ke LLM: hemat token, dan tidak masuk EPUB.
_RE_URLISH = re.compile(
    r'^(?:https?://|www\.)\S+$|^[\w.-]+\.(?:com|net|org|id|co|io|info|xyz)(?:/\S*)?$',
    re.IGNORECASE)
_RE_SYMBOLS_ONLY = re.compile(r'^[^\w]*$')                 # '●', '•', '—', '***'
_RE_PAGE_NUMBER = re.compile(r'^\d{1,4}$')                # angka telanjang = no. halaman
_RE_BARE_DIGITS_STRICT = re.compile(r'^[\[(]?\d{1,4}[\])]?$')

# Watermark penerbit yang menyusup ke TENGAH paragraf isi (bukan paragraf
# tersendiri). Dihapus inline; sisanya tetap dipertahankan.
_RE_INLINE_PROMO = re.compile(
    r'\s*(?:https?://)?(?:www\.)?facebook\.com/indonesiapustaka\s*', re.IGNORECASE)
# Awalan nomor halaman + simbol yang menempel pada paragraf: '364 ● Judul Bab'
_RE_LEAD_PAGEMARK = re.compile(r'^\s*\d{1,4}\s*[●•·▪]\s*')
# Akhiran nomor halaman berdiri sendiri setelah titik
_RE_TRAIL_PAGEMARK = re.compile(r'\s+\d{1,4}\s*$')
# Kalimat pengantar promosi yang kehilangan objeknya (URL ada di baris lain)
_RE_DANGLING_PROMO = re.compile(
    r'(?i)^(?:bacaan\s+lengkap\s+dapat\s+diakses\s+di|'
    r'kunjungi|follow|ikuti)\s*[:\-]?\s*$')
_RE_DANGLING_PROMO_TAIL = re.compile(
    r'(?i)\s*(?:bacaan\s+lengkap\s+dapat\s+diakses\s+di|kunjungi)\s*[:\-]?\s*$')


def clean_paragraph_text(txt):
    """Bersihkan satu paragraf dari watermark inline & penanda halaman.
    Return teks bersih (bisa kosong bila ternyata hanya sampah)."""
    if not txt:
        return ''
    s = _RE_INLINE_PROMO.sub(' ', txt)
    s = _RE_LEAD_PAGEMARK.sub('', s)
    s = _RE_TRAIL_PAGEMARK.sub('', s)
    s = re.sub(r'\s{2,}', ' ', s).strip()
    # Sisa kalimat pengantar tanpa objek ('Bacaan lengkap dapat diakses di')
    # muncul karena URL-nya dipisah ke baris sendiri saat OCR.
    s = _RE_DANGLING_PROMO.sub('', s).strip()
    s = _RE_DANGLING_PROMO_TAIL.sub('', s).strip()
    s = re.sub(r'\s{2,}', ' ', s).strip()
    # setelah dibersihkan, kalau tidak ada kata biasa → buang
    if not re.search(r'[A-Za-z]{2,}', s):
        return ''
    return s

# Kalimat pembuka meta-komentar model yang tidak boleh masuk buku.
_META_OPENERS = (
    'teks tersebut sudah dalam', 'teks ini sudah dalam', 'teks yang anda berikan sudah',
    'berikut adalah versi', 'berikut terjemahannya', 'berikut adalah terjemahan',
    'here is the translation', 'here is the translated', 'the text is already in',
    'this text is already in', 'the provided text is already',
    'maaf, saya tidak bisa', 'maaf, saya tidak dapat', "i'm sorry, but i can",
    'i cannot translate', 'saya tidak dapat menerjemahkan',
)
# Pola meta lain: model mengulang instruksi atau mengomentari tugasnya sendiri.
_META_POLA = re.compile(
    r'(?i)(?:\btidak ada teks\b[^.]{0,40}\b(?:perlu|untuk)\s+diterjemahkan|'
    r'\bno text\b[^.]{0,40}\bto translate|'
    r'\b(?:user|pengguna)\s+(?:requested|meminta|minta)|'
    r'\b(?:translate|terjemah\w*)\s+(?:to|ke)\s+(?:indonesian|indonesia|bahasa)\b|'
    r'\bteks\s+(?:inggris|belanda|asing)\b[^.]{0,40}\b(?:terjemah|translate|ganti)\w*|'
    r'\b(?:english|dutch)\s+text\b[^.]{0,40}\btranslat\w*|'
    r'\bcontoh\s+pangram\b|\bexample\s+sentence\b|'
    r'\bgunakan\b\.?$|\buse\s+this\b\.?$|'
    r'\bas\s+(?:an|the)\s+ai\b|'
    r'\bi\s+will\s+(?:now\s+)?translate\b|'
    r'\bfollowing\s+is\s+the\s+translation\b|'
    r'\bhasil\s+terjemahan\b|\bcatatan\s*:|\bnote\s*:)')


def _buang_kalimat_meta(t):
    """Buang kalimat yang HANYA berisi instruksi/meta, sisakan kalimat isi.

    Kalimat dianggap meta bila diawali penanda instruksi ('Translate...',
    'Berikut...', 'Contoh pangram') ATAU sangat pendek dan berupa perintah
    ('Gunakan.', 'Use this.'). Kalimat isi yang panjang tidak disentuh.
    """
    kal = re.split(r'(?<=[.!?])\s+', t)
    sisa = []
    for k in kal:
        kl = k.lower().strip()
        if any(op in kl for op in _META_OPENERS):
            continue
        if _META_POLA.match(kl) or (len(kl.split()) <= 4 and _META_POLA.search(kl)):
            continue
        sisa.append(k)
    return ' '.join(sisa).strip()

# Stopword Inggris untuk validasi bahasa output (bukan daftar lengkap —
# cukup untuk mendeteksi halaman yang sama sekali tidak diterjemahkan).
_EN_STOP = frozenset("""
the and of to in was were this that with from his had which their there
have has been being they them he she it its as at by for on or but not
would could should will can are is be been these those who whom what when
where why how all any more most other some such only than then into over
""".split())

# Stopword Indonesia: dipakai untuk MEMBANDINGKAN, bukan ambang absolut.
# Halaman Indonesia selalu kaya kata fungsi ini; halaman Inggris hampir nol.
_ID_STOP = frozenset("""
yang dan dengan untuk tidak adalah pada dari ini itu telah akan ke di dalam
oleh sebagai juga karena dapat bisa lebih saya mereka kita kami sudah para
atau serta bahwa secara menjadi banyak saat ketika setelah sebelum harus
hanya masih antara terhadap tanpa melalui sebuah suatu kita
""".split())


def strip_running_headers(txt, prev_lines=None):
    """Buang header/footer berulang dari teks OCR halaman (sebelum ke LLM).

    Aturan konservatif — lebih baik menyisakan daripada menghapus isi buku:
      1. baris yang seluruhnya URL/domain (mis. 'http://facebook.com/...')
      2. baris hanya simbol tanpa huruf/angka (mis. '●', '•', '***')
      3. baris hanya angka 1-4 digit (nomor halaman)
      4. baris pendek (<=80 char) identik dengan baris pertama/terakhir
         halaman sebelumnya (running head) — hanya untuk 3 baris teratas
         dan 3 baris terbawah, tidak pernah dari tengah paragraf.
    Baris yang mengandung kata biasa TIDAK pernah dibuang oleh aturan 1-3,
    dan aturan 4 hanya membuang baris yang panjangnya <=80 karakter.

    prev_lines: daftar baris halaman sebelumnya (opsional, untuk aturan 4).
    Return: teks dengan baris tak terpakai dibuang.
    """
    if not txt:
        return txt
    lines = [ln.strip() for ln in txt.splitlines()]
    prev_set = set()
    for ln in (prev_lines or []):
        s = (ln or '').strip()
        if s and len(s) <= 80:
            prev_set.add(s)

    kept = []
    n = len(lines)
    for i, ln in enumerate(lines):
        if not ln:
            kept.append('')
            continue
        if _RE_URLISH.match(ln) or _RE_SYMBOLS_ONLY.match(ln) or _RE_PAGE_NUMBER.match(ln):
            continue
        # running head: hanya di 3 baris teratas / terbawah, dan pendek
        near_edge = i < 3 or i >= n - 3
        if near_edge and prev_set and ln in prev_set and len(ln) <= 80:
            # jangan buang kalimat lengkap yang kebetulan berulang
            if not ln.endswith(('.', '!', '?', '…')) or len(ln) <= 60:
                continue
        kept.append(ln)
    # rapatkan baris kosong berlebih
    out, blank = [], False
    for ln in kept:
        if not ln:
            if not blank:
                out.append('')
            blank = True
        else:
            out.append(ln)
            blank = False
    return '\n'.join(out).strip()


def english_ratio(txt):
    """Proporsi stopword Inggris pada kata NON-kapital.

    Kata berhuruf kapital (nama orang, judul buku, istilah) diabaikan: daftar
    pustaka dan indeks berbahasa Indonesia tetap penuh judul Inggris, dan itu
    bukan tanda halaman belum diterjemahkan.
    """
    words = [w for w in (txt or '').split() if w[:1].islower()]
    if not words:
        return 0.0
    return sum(1 for w in words if w.lower().strip('.,;:!?"\'') in _EN_STOP) / len(words)


# Frasa penanda kalimat Inggris utuh. Daftar pustaka Indonesia yang berisi
# judul/nama asing tidak memuat frasa ini, jadi tidak salah ditandai.
_EN_PHRASES = (
    ' of the ', ' in the ', ' to the ', ' on the ', ' and the ', ' is the ',
    ' was the ', ' that the ', ' with the ', ' for the ', ' from the ',
    ' it is ', ' there is ', ' there are ', ' you can ', ' we have ',
    ' they were ', ' this is ', ' have been ', ' has been ', ' would be ',
)


def indonesian_ratio(txt):
    """Proporsi stopword Indonesia (pembanding untuk deteksi bahasa)."""
    words = [w for w in (txt or '').split() if w[:1].islower()]
    if not words:
        return 0.0
    return sum(1 for w in words if w.lower().strip('.,;:!?"\'') in _ID_STOP) / len(words)


def looks_untranslated(txt, min_kata=25):
    """True bila prosa tampak belum diterjemahkan.

    Perbandingan relatif: halaman Indonesia punya banyak stopword Indonesia
    dan hampir tidak ada stopword Inggris. Halaman yang isinya masih Inggris
    menunjukkan pola terbalik. Daftar pustaka/indeks/kredit dikecualikan;
    teks sangat pendek (judul bab) tidak dinilai.
    """
    if not txt or len(txt.split()) < min_kata:
        return False
    # Daftar pustaka & halaman daftar: bukan prosa yang bisa dinilai
    sitasi = len(re.findall(r'\([A-Z][\w\s.]+:\s*[A-Z][\w\s&.]+,\s*\d{4}\)', txt))
    sitasi += len(re.findall(r'(?i)\b(ed\.\s*(rev\.|ke-\d)|press,\s*\d{4}|'
                             r'university of|publisher)', txt))
    if sitasi >= 2:
        return False
    segmen = [s for s in re.split(r'[;•|]', txt) if s.strip()]
    if len(segmen) >= 6 and sum(len(s.split()) for s in segmen) / len(segmen) < 25:
        return False
    en, idn = english_ratio(txt), indonesian_ratio(txt)
    if en > idn:
        return True        # lebih banyak kata fungsi Inggris daripada Indonesia
    return en > 0.15 and idn < 0.05


def strip_meta_commentary(txt):
    """Buang kalimat meta dari model ('Teks tersebut sudah dalam ...',
    'Berikut adalah terjemahan:', 'Translation, provide Indonesian text...').

    Kalimat meta bisa muncul di AWAL, di TENGAH, atau di AKHIR output, dan
    kadang bercampur teks asli. Return teks bersih; bila seluruh output hanya
    meta-komentar, return string kosong.
    """
    if not txt:
        return txt
    s = txt.strip()

    # Tidak ada penanda meta sama sekali → kembalikan apa adanya.
    # JANGAN memotong teks pendek: judul bab, caption, dan baris isi sering
    # hanya beberapa kata.
    if not any(op in s.lower() for op in _META_OPENERS) and not _META_POLA.search(s):
        return s

    # 1) kalimat pembuka meta + pemisah eksplisit → ambil isi setelahnya
    low = s.lower()
    awal_meta = any(op in low[:400] for op in _META_OPENERS) or _META_POLA.search(s[:400])
    if awal_meta:
        for sep in ('\n\n', ':\n', ':'):
            idx = s.find(sep)
            if idx != -1:
                tail = s[idx + len(sep):].strip()
                if len(tail.split()) >= 12:
                    s = tail
                    break
        else:
            s = _buang_kalimat_meta(s)

    # 2) sisa kalimat meta di tengah/akhir
    if any(op in s.lower() for op in _META_OPENERS) or _META_POLA.search(s):
        s = _buang_kalimat_meta(s)

    s = re.sub(r'\s{2,}', ' ', s).strip()
    # Kosong hanya bila memang tidak ada isi tersisa; kalau masih ada teks
    # (walau pendek), itu isi buku — jangan dibuang.
    return s


CHUNK_MAKS_CHAR = 700   # provider ini ~45 s per 700 char; >=2.5k char timeout 180 s
PROMPT_TERJEMAH = (
    "Translate this {lang} book text to natural, fluent Indonesian "
    "(Bahasa Indonesia). Keep names, dates, and numbers unchanged. "
    "Output ONLY the translation, no explanations.\n\n")


def potong_teks(teks, maks=CHUNK_MAKS_CHAR):
    """Pecah teks jadi potongan <= `maks` karakter pada batas paragraf.

    Prompt satu halaman penuh (~4-5 ribu karakter) membuat provider lambat
    timeout 180 detik dan halaman gagal total; 4 potongan ~1.000 karakter
    masing-masing selesai. Paragraf yang lebih besar dari `maks` dipotong
    pada batas kalimat agar tidak ada teks hilang.
    """
    teks = (teks or '').strip()
    if not teks:
        return []
    if len(teks) <= maks:
        return [teks]
    paras, buf = [], ''
    for p in re.split(r'\n\s*\n', teks):
        p = p.strip()
        if not p:
            continue
        if len(p) > maks:
            if buf:
                paras.append(buf)
                buf = ''
            # pecah per kalimat, lalu paksa per `maks` bila masih panjang
            for kal in re.split(r'(?<=[.!?])\s+', p):
                while len(kal) > maks:
                    paras.append(kal[:maks])
                    kal = kal[maks:]
                if kal:
                    paras.append(kal)
            continue
        if len(buf) + len(p) + 2 > maks and buf:
            paras.append(buf)
            buf = p
        else:
            buf = (buf + '\n\n' + p).strip() if buf else p
    if buf:
        paras.append(buf)
    return paras


def _terjemah_potongan(potongan, lang, page_num):
    """Terjemahkan satu potongan; bila gagal, belah dua dan coba lagi."""
    prompt = PROMPT_TERJEMAH.format(lang=lang) + potongan
    try:
        out = chat(prompt, retries=3)
        if out and out.strip():
            return out
    except Exception as e:
        if len(potongan) < 300:
            raise
        print(f"    Hal {page_num or '?'}: potongan {len(potongan)} char gagal "
              f"({str(e)[:80]}) → belah dua", flush=True)
    if len(potongan) < 300:
        raise RuntimeError("potongan pendek tetap gagal diterjemahkan")
    tengah = len(potongan) // 2
    pisah = potongan.rfind(' ', 0, tengah) or tengah
    return (_terjemah_potongan(potongan[:pisah], lang, page_num) + '\n\n'
            + _terjemah_potongan(potongan[pisah:], lang, page_num))


def terjemah_bertahap(raw_text, lang, page_num=None):
    """Terjemahkan halaman per potongan paragraf → satu teks utuh."""
    potongan = potong_teks(raw_text)
    if len(potongan) > 1:
        print(f"    Hal {page_num or '?'}: terjemahan dipecah {len(potongan)} "
              f"potongan (teks {len(raw_text)} char)", flush=True)
    hasil = [_terjemah_potongan(x, lang, page_num) for x in potongan]
    return '\n\n'.join(x.strip() for x in hasil if x and x.strip())


def translate_page_text(raw_text, page_num=None):
    """Terjemahkan satu teks halaman → Indonesia (cache + retry).
    Sumber sudah Bahasa Indonesia → lolos langsung tanpa panggil LLM.
    page_num: nomor halaman (dipakai TEST_FAIL_PAGES).

    Teks dipecah per paragraf (<=CHUNK_MAKS_CHAR) sebelum dikirim: satu prompt
    halaman penuh membuat provider timeout dan halaman gagal total.
    Output divalidasi: meta-komentar model dibuang; bila hasilnya masih
    didominasi bahasa Inggris padahal sumber bukan Inggris, dicoba sekali
    lagi dengan penegasan. Kegagalan validasi TIDAK menggagalkan job —
    halaman ditandai di pages.json agar bisa diaudit.
    """
    cached = cache_get(raw_text)
    if cached:
        return cached, True
    lang = detect_language(raw_text)
    if lang.lower().startswith('indones'):
        print(f"    Hal {page_num or '?'}: sumber sudah Bahasa Indonesia → tanpa terjemahan", flush=True)
        cache_put(raw_text, raw_text)
        return raw_text, False
    if TEST_FAIL_PAGES and page_num in TEST_FAIL_PAGES:
        raise RuntimeError(f"TEST_FAIL_PAGES aktif (halaman {page_num} gagal disengaja)")
    out = terjemah_bertahap(raw_text, lang, page_num)
    if not out or not out.strip():
        raise RuntimeError("terjemahan kosong dari model")

    src_is_english = str(lang).lower().startswith('english')
    meta_found = bool(strip_meta_commentary(out) != out.strip())
    clean = strip_meta_commentary(out)
    if not clean or (meta_found and len(clean.split()) < 8):
        print(f"    Hal {page_num or '?'}: [warn] output hanya meta-komentar → retry tegas", flush=True)
        clean = strip_meta_commentary(terjemah_bertahap(raw_text, lang, page_num))
        meta_found = False

    # Validasi bahasa: terjemahan Indonesia yang benar hampir tidak pernah
    # mengandung kalimat Inggris utuh, kecuali sumbernya memang Inggris.
    if clean and not src_is_english:
        ratio = english_ratio(clean)
        if looks_untranslated(clean) and ratio > 0.08:
            print(f"    Hal {page_num or '?'}: [warn] output {ratio:.0%} stopword Inggris "
                  f"+ kalimat Inggris utuh → retry penegasan", flush=True)
            retry_txt = strip_meta_commentary(
                terjemah_bertahap(raw_text, f"{lang} (output MUST be Indonesian, "
                                            f"not {lang})", page_num))
            if retry_txt and english_ratio(retry_txt) < ratio:
                clean = retry_txt
            else:
                _flag_page(page_num, 'output_bukan_indonesia')
                print(f"    Hal {page_num or '?'}: [warn] masih {english_ratio(clean):.0%} "
                      f"stopword Inggris — ditandai di pages.json", flush=True)
    if meta_found:
        _flag_page(page_num, 'meta_komentar_dibuang')
    if not clean:
        raise RuntimeError("terjemahan kosong setelah pembersihan meta-komentar")
    cache_put(raw_text, clean)
    return clean, False


def _flag_page(page_num, note):
    """Tandai halaman di pages.json untuk audit (best-effort, tidak raise)."""
    if page_num is None:
        return
    try:
        ps = load_pages_status()
        ent = ps.get(str(page_num), {})
        flags = set(ent.get('flags') or [])
        flags.add(note)
        ent['flags'] = sorted(flags)
        ps[str(page_num)] = ent
        save_pages_status(ps)
    except Exception:
        pass

# ---------------------------------------------------------------- gambar asli
# PDF menyimpan ilustrasi sebagai objek gambar (bukan teks yang dirender).
# Ekstraksi langsung dari objek PDF memberi kualitas asli dan ukuran jauh
# lebih kecil dibanding render ulang 300dpi seluruh halaman.
IMG_MIN_SIDE = int(os.getenv('IMG_MIN_SIDE', '90'))    # px; buang ikon/artefak
_dedupe_hashes = {}          # sha1 isi file → nama file yang sudah ada


_PAGE_BOX = None      # (width_pt, height_pt) halaman PDF, dibaca sekali


def _page_size_pt():
    """Ukuran halaman PDF dalam point (cache). 0,0 bila tidak terbaca."""
    global _PAGE_BOX
    if _PAGE_BOX is not None:
        return _PAGE_BOX
    w = h = 0
    try:
        out = subprocess.run(['pdfinfo', str(PDF)], capture_output=True,
                             text=True, timeout=60).stdout
        for line in out.splitlines():
            if line.startswith('Page size:'):
                bagian = line.split(':', 1)[1]
                angka = re.findall(r'[\d.]+', bagian)
                if len(angka) >= 2:
                    w, h = float(angka[0]), float(angka[1])
    except Exception:
        pass
    _PAGE_BOX = (w, h)
    return _PAGE_BOX


def page_size_pt(page):
    """Ukuran halaman PDF halaman ke-`page` dalam point. (0,0) bila gagal."""
    try:
        out = subprocess.run(['pdfinfo', '-f', str(page), '-l', str(page), str(PDF)],
                             capture_output=True, text=True, timeout=90).stdout
        m = re.search(r'size:\s*([\d.]+)\s*x\s*([\d.]+)\s*pts', out, re.I)
        if m:
            return float(m.group(1)), float(m.group(2))
    except Exception:
        pass
    return 0.0, 0.0


def page_image_boxes(page):
    """Gambar di halaman (dari `pdfimages -list`).

    Return (page_w_pt, page_h_pt, [dict(num,width,height)]).
    """
    try:
        out = subprocess.run(['pdfimages', '-f', str(page), '-l', str(page), '-list', str(PDF)],
                             capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return 0, 0, []
    hasil = []
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 6 and f[0].isdigit():
            try:
                hasil.append({'num': int(f[1]), 'width': int(f[3]),
                              'height': int(f[4])})
            except (ValueError, IndexError):
                continue
    pw, ph = page_size_pt(page)
    return pw, ph, hasil


def covers_full_page(img_path, page=None, toleransi=0.80):
    """True bila gambar menutupi hampir seluruh halaman → itu SCAN halaman.

    Buku pindai menyimpan tiap halaman sebagai satu gambar seukuran halaman.
    Gambar seperti itu TIDAK disisipkan sebagai ilustrasi: teksnya sudah
    diterjemahkan, jadi menempelkan scan-nya membuat isi buku ganda.

    Ilustrasi/peta di dalam halaman teks lebih kecil dari halaman → lolos.
    Pembanding: ukuran gambar (px) vs ukuran halaman (pt) pada 72 pt/inci.
    """
    try:
        from PIL import Image
        with Image.open(str(img_path)) as im:
            w, h = im.size
        pw, ph = 0.0, 0.0
        if page:
            pw, ph, _ = page_image_boxes(page)
        if not (pw and ph):
            pw, ph = _page_size_pt()
        if not (pw and ph):
            return h >= 2400 and w >= 1600      # fallback: ukuran scan 300dpi
        # halaman dalam inci → piksel pada 300 dpi
        halaman_h_px = ph / 72.0 * 300
        halaman_w_px = pw / 72.0 * 300
        return (h >= halaman_h_px * toleransi) and (w >= halaman_w_px * toleransi)
    except Exception:
        return False


def _gambar_layak_sisip(path, page):
    """Filter akhir sebelum gambar disisipkan ke halaman teks.

    Buang scan halaman penuh (sudah diwakili teks terjemahan). Ilustrasi dan
    peta yang lebih kecil dari halaman tetap disisipkan.
    """
    return not covers_full_page(path, page)


def _sha1_file(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for blok in iter(lambda: f.read(65536), b''):
            h.update(blok)
    return h.hexdigest()


def _baca_objek_halaman(page):
    """Objek gambar halaman dari `pdfimages -list` lengkap dengan tipe & xppi.

    Return list dict {num, type, width, height, xppi, yppi}. `type` bernilai
    'image' atau 'mask' — halaman MRC/LuraDocument menyimpan satu lapisan
    gambar + satu mask JBIG2 untuk tinta, dan mask itu BUKAN ilustrasi.
    """
    try:
        out = subprocess.run(['pdfimages', '-f', str(page), '-l', str(page), '-list', str(PDF)],
                             capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return []
    hasil = []
    for line in out.splitlines()[2:]:
        f = line.split()
        if len(f) < 6 or not f[0].isdigit():
            continue

        def _angka(x):
            try:
                return float(x)
            except ValueError:
                return 0.0

        try:
            # Kolom kanan: ... x-ppi y-ppi size ratio. Kolom "object ID"
            # bisa berisi dua token, jadi ambil dari ujung baris.
            xppi = _angka(f[-4])
            yppi = _angka(f[-3])
            hasil.append({'num': int(f[1]), 'type': f[2].lower(),
                          'width': int(f[3]), 'height': int(f[4]),
                          'xppi': xppi, 'yppi': yppi})
        except (ValueError, IndexError):
            continue
    return hasil


def _objek_menutupi_halaman(obj, pw, ph):
    """True bila objek seukuran halaman pada dpi objek itu sendiri.

    Perbandingan memakai xppi/yppi dari `pdfimages -list`, bukan asumsi
    300 dpi: lapisan latar MRC berukuran 732x1204 px hanya 117 dpi, jadi
    dengan patokan 300 dpi gambar sehalaman penuh tampak "kecil" dan ikut
    disisipkan sebagai ilustrasi padahal itu scan halaman itu sendiri.
    """
    if not (pw and ph) or not obj.get('width') or not obj.get('height'):
        return False
    xppi = obj.get('xppi') or 0
    yppi = obj.get('yppi') or xppi
    if not xppi or not yppi:
        return False
    harap_w = pw / 72.0 * xppi
    harap_h = ph / 72.0 * yppi
    return (obj['width'] >= harap_w * 0.8) and (obj['height'] >= harap_h * 0.8)


def list_page_images(page):
    """Daftar objek gambar di halaman (dari `pdfimages -list`).
    Return list dict {num, width, height, xppi, yppi, size}. Kosong bila
    halaman tidak punya gambar atau pdfimages tidak tersedia."""
    return [{'num': o['num'], 'width': o['width'], 'height': o['height'],
             'xppi': o['xppi'], 'yppi': o['yppi']}
            for o in _baca_objek_halaman(page) if o['type'] == 'image']


def extract_pdf_images(page):
    """Ekstrak ilustrasi ASLI halaman dari PDF. Return list path.

    Halaman MRC (Archive.org/LuraDocument: lapisan gambar + mask JBIG2)
    mengembalikan [] karena lapisannya bukan ilustrasi: menghasilkan
    "x-ray" (mask hitam-putih) atau scan buram sehalaman. Pemanggil
    memakai render halaman (`pdftoppm`) yang menyusun ulang lapisan
    dengan benar.
    """
    objek = _baca_objek_halaman(page)
    if not objek:
        return []
    if any(o['type'] == 'mask' for o in objek):
        return []                     # halaman komposit MRC → pakai render
    infos = [o for o in objek if o['type'] == 'image']
    if not infos:
        return []
    tmpdir = WORK_DIR / '.imgtmp'
    tmpdir.mkdir(exist_ok=True)
    pref = tmpdir / f'p{page}'
    for f in tmpdir.glob(f'p{page}-*'):
        f.unlink(missing_ok=True)
    try:
        subprocess.run(['pdfimages', '-f', str(page), '-l', str(page), '-j',
                        str(PDF), str(pref)],
                       capture_output=True, timeout=300)
    except Exception:
        return []
    pw, ph = page_size_pt(page)
    hasil = []
    for idx, f in enumerate(sorted(tmpdir.glob(f'p{page}-*'))):
        meta = infos[idx] if idx < len(infos) else {}
        try:
            from PIL import Image
            with Image.open(f) as im:
                w, h = im.size
        except Exception:
            continue
        if min(w, h) < IMG_MIN_SIDE:
            continue          # ikon / garis pemisah / artefak
        if _objek_menutupi_halaman({**meta, 'width': w, 'height': h}, pw, ph):
            continue          # scan halaman penuh, bukan ilustrasi
        hasil.append(f)
    return hasil


def simpan_gambar(src, nama_dasar, kualitas=85, max_side=1600):
    """Simpan gambar ke images/ dengan dedupe berbasis hash isi.

    - JPEG kualitas 85, sisi terpanjang maksimal `max_side` (hemat ukuran).
    - PNG berkanal alpha / line-art tetap PNG (JPEG merusak latar transparan).
    - Gambar identik disimpan SEKALI; pemanggil berikutnya memakai file sama.
    Return (nama_file_untuk_src_html, path_file).
    """
    from PIL import Image
    src = pathlib.Path(str(src))
    try:
        im = Image.open(src)
    except Exception:
        return None, None
    punya_alpha = im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info)
    # normalisasi orientasi & ukuran
    if max(im.size) > max_side:
        r = max_side / max(im.size)
        im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))),
                       Image.LANCZOS)
    ext = '.png' if punya_alpha else '.jpg'
    tujuan = IMG_DIR / f'{nama_dasar}{ext}'
    if punya_alpha:
        im.save(tujuan, 'PNG', optimize=True)
    else:
        im.convert('RGB').save(tujuan, 'JPEG', quality=kualitas, optimize=True)
    h = _sha1_file(tujuan)
    if h in _dedupe_hashes:
        tujuan.unlink(missing_ok=True)      # gambar sama sudah ada
        return _dedupe_hashes[h], IMG_DIR / _dedupe_hashes[h]
    _dedupe_hashes[h] = tujuan.name
    return tujuan.name, tujuan


# ---------------------------------------------------------------- preprocessing
def preprocess_image(src_png):
    """OpenCV preprocessing untuk INPUT VISION: deskew + denoise + CLAHE.
    Tetap grayscale — TIDAK binarisasi (vision lebih akurat pada gambar
    natural; binarisasi merusak detail ilustrasi).
    Output hanya dipakai sebagai input vision; crop/embed EPUB tetap
    pakai PNG asli. Return path PNG hasil preprocess (fallback: asli).
    """
    try:
        import cv2, numpy as np
    except ImportError as e:
        print(f"    [warn] preprocessing dilewati (butuh opencv-python & numpy): {e}",
              flush=True)
        return str(src_png)
    src = pathlib.Path(str(src_png))   # pastikan Path object (bukan str)
    img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return str(src)
    try:
        # 1. Denoise cepat (median 3x3 — cukup untuk grain scan)
        img = cv2.medianBlur(img, 3)
        # 2. Kontras adaptif CLAHE — teks/ilustrasi samar jadi jelas
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        # 3. Deskew: koreksi kemiringan kecil (<5°), deteksi dari piksel gelap
        coords = np.column_stack(np.where(img < 128))
        if len(coords) > 100:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            if 0.05 < abs(angle) < 5.0:
                (h, w) = img.shape[:2]
                M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
    except Exception:
        return str(src)   # aman: kembalikan asli jika preprocessing gagal
    out = src.parent / f"{src.stem}_preproc.png"
    cv2.imwrite(str(out), img)
    return str(out)


# ---------------------------------------------------------------- vision OCR
_VISION_WIDTH_AKTIF = VISION_WIDTH   # turun otomatis bila provider menolak


def vision_ocr_page(png_path, page_num, text_only=False):
    """Vision OCR: transkrip teks + deteksi ilustrasi oleh model multimodal.
    - text_only=True → prompt hanya minta teks (ilustrasi diurus cache caller)
    Return: (text, illustrations) atau (None, None) jika gagal —
      caller menentukan fallback (rescue/tesseract).
      illustrations: list of dict {label, description, y_start_pct, y_end_pct}
    """
    global _VISION_WIDTH_AKTIF
    import base64, json as _json
    from PIL import Image
    png_path = pathlib.Path(str(png_path))
    # Resize ke lebar vision aktif (default 1600 px — akurat untuk teks rapat)
    im = Image.open(str(png_path)).convert('RGB')
    w, h = im.size
    ratio = min(_VISION_WIDTH_AKTIF / w, 1.0)
    small_path = png_path.with_suffix('.vision.jpg')
    im.resize((max(1, int(w * ratio)), max(1, int(h * ratio))),
              Image.LANCZOS).save(str(small_path), 'JPEG', quality=80)
    try:
        with open(str(small_path), 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()
    finally:
        small_path.unlink(missing_ok=True)   # file sementara → segera dihapus

    if text_only:
        prompt = (
            "Transcribe ALL text visible on this page, line by line, verbatim. "
            "Detect the source language yourself and do NOT assume it. "
            "Respond in JSON format ONLY:\n"
            '{"text": "full transcription"}'
        )
    else:
        prompt = (
            "Analyze the attached page image. "
            "Transcribe ALL text visible on this page, line by line, verbatim. "
            "Detect the source language yourself and do NOT assume it. "
            "Respond in JSON format ONLY:\n"
            "{\n"
            '  "text": "full transcription of ALL text visible on this page, line by line",\n'
            '  "illustrations": [\n'
            '    {"label": "Fig. X or Plaat X or caption", "description": "what the image shows", '
            '"y_start_pct": 0, "y_end_pct": 100}\n'
            '  ]\n'
            "}\n"
            "If no illustrations, return empty array. y_start_pct/y_end_pct = vertical position "
            "as percentage (0=top, 100=bottom) of the illustration on the page."
        )

    try:
        data_uri = f"data:image/jpeg;base64,{b64}"
        resp = chat(prompt, retries=3, image_data_uri=data_uri)
        json_match = re.search(r'\{[\s\S]*\}', resp or '')
        if json_match:
            data = _json.loads(json_match.group())
            text_val = data.get('text', '')
            if isinstance(text_val, list):   # vision kadang return array
                text_val = ' '.join(str(t) for t in text_val)
            illustrations = data.get('illustrations', [])
            if not isinstance(illustrations, list):
                illustrations = []
            if text_val and len(text_val.split()) >= 5:
                return str(text_val), illustrations
    except urllib.error.HTTPError as e:
        if e.code in (400, 413) and _VISION_WIDTH_AKTIF > 1280:
            # Provider menolak gambar besar → turunkan lebar & coba sekali lagi
            _VISION_WIDTH_AKTIF = 1280
            print(f"    [warn] provider menolak gambar {e.code} hal {page_num} — "
                  f"turun ke {_VISION_WIDTH_AKTIF}px", flush=True)
            try:
                return vision_ocr_page(png_path, page_num, text_only=text_only)
            except Exception:
                return None, None
        if e.code == 429:
            print(f"    [warn] vision quota 429 (rate limit) hal {page_num} — fallback tesseract", flush=True)
        else:
            print(f"    [warn] vision HTTP error hal {page_num}: {e.code} — fallback tesseract", flush=True)
    except Exception as e:
        print(f"    [warn] vision OCR gagal hal {page_num}: {e} — fallback tesseract", flush=True)

    return None, None

def crop_illustration(src_png, y1_pct, y2_pct, page_num, fig_idx):
    """Crop region ilustrasi berdasarkan posisi persen Y (dari vision).
    Return: path ke JPEG crop, atau None jika gagal."""
    from PIL import Image
    img = Image.open(str(src_png))
    w, h = img.size
    y1 = int(h * y1_pct / 100)
    y2 = int(h * y2_pct / 100)
    M = 15
    y1 = max(0, y1 - M)
    y2 = min(h, y2 + M)
    crop = img.crop((0, y1, w, y2))
    if w > 1200:
        ratio = 1200 / w
        crop = crop.resize((1200, int((y2 - y1) * ratio)), Image.LANCZOS)
    out_path = IMG_DIR / f"crop_{page_num:04d}_{fig_idx}.jpg"
    crop.convert('RGB').save(str(out_path), 'JPEG', quality=85)
    return out_path

# ------------------------------------------------------- satu halaman
def _render_page_png(p):
    """Render halaman p ke PNG 300dpi → return path file.
    Gagal → RuntimeError dengan pesan yang bisa ditindaklanjuti."""
    try:
        subprocess.run([
            "pdftoppm", "-f", str(p), "-l", str(p), "-r", "300", "-png",
            str(PDF), str(WORK_DIR / f"p_{p}")
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"render halaman {p} gagal (pdftoppm rc={e.returncode}) — "
            f"PDF mungkin rusak atau halaman di luar rentang")
    except FileNotFoundError:
        raise RuntimeError("pdftoppm tidak ditemukan — pasang paket poppler-utils")
    files = list(WORK_DIR.glob(f"p_{p}-*.png"))
    if not files:
        raise RuntimeError(f"render halaman {p}: tidak ada file PNG output")
    return files[0]

def _cleanup_page_temp(p):
    """Hapus semua file sementara halaman p (PNG render, vision jpg, preproc, ocr)."""
    for f in WORK_DIR.glob(f"p_{p}-*"):        # p_XXXX-1.png + .vision.jpg + _preproc
        f.unlink(missing_ok=True)
    for f in WORK_DIR.glob(f"ocr_{p}.*"):
        f.unlink(missing_ok=True)

def extract_text(p):
    """Teks halaman p: pdftotext dulu (PDF ber-teks, CEPAT), fallback OCR (scan).
    Jika PRESERVE_IMAGES=1: SELALU render PNG + OCR (tanpa pakai pdftotext).
    Jika USE_VISION=1: gunakan Vision OCR dengan escalation chain berbasis bukti:
      a) Cache illustrations ada → vision text-only (preprocessed) [+illus dari cache]
      b) Cache tidak ada → vision full (PNG asli, text+illus)
      c) Vision text < 10 kata → rescue: preprocessed text-only
      d) Tetap gagal → tesseract"""
    if not PRESERVE_IMAGES:
        # 1. coba pdftotext (cepat, tanpa gambar)
        try:
            r = subprocess.run(
                ["pdftotext", "-f", str(p), "-l", str(p), str(PDF), "-"],
                capture_output=True, text=True, timeout=120)
            txt = (r.stdout or "").strip()
            if txt and len(txt.split()) >= 25:
                return txt, None   # PDF punya layer teks → skip OCR
        except Exception:
            pass
    # 2. render PNG (untuk OCR scan / PRESERVE_IMAGES / vision)
    src_png = _render_page_png(p)

    # 3. Vision OCR (jika aktif)
    if USE_VISION:
        il_cache = WORK_DIR / f"illustrations_{p}.json"
        has_ilus_cache = il_cache.exists()

        # a) Cache ilustrasi ada → text-only pada preprocessed (hemat, akurat)
        if has_ilus_cache:
            try:
                preproc = preprocess_image(src_png)
                vt, _ = vision_ocr_page(preproc, p, text_only=True)
                if vt and len(vt.split()) >= 10:
                    illus = json.loads(il_cache.read_text())
                    print(f"    Hal {p}: [vision+cache] OCR {len(vt.split())} kata, "
                          f"{len(illus)} ilus (cached)", flush=True)
                    return vt, src_png
            except Exception as ve:
                print(f"    [warn] vision+cache gagal hal {p}: {ve}", flush=True)

        # b) Vision full pada PNG asli
        try:
            vision_text, illustrations = vision_ocr_page(src_png, p, text_only=False)
            if vision_text is not None and len(vision_text.split()) >= 10:
                print(f"    Hal {p}: [vision] OCR {len(vision_text.split())} kata, "
                      f"{len(illustrations)} ilustrasi terdeteksi", flush=True)
                if illustrations:
                    il_cache.write_text(json.dumps(illustrations))
                return vision_text, src_png
        except Exception as ve:
            print(f"    [warn] vision gagal hal {p}: {ve} — rescue preprocessed", flush=True)

        # c) Rescue: preprocessed text-only
        try:
            preproc = preprocess_image(src_png)
            vt, _ = vision_ocr_page(preproc, p, text_only=True)
            if vt and len(vt.split()) >= 10:
                print(f"    Hal {p}: [vision rescue] OCR {len(vt.split())} kata", flush=True)
                return vt, src_png
        except Exception as ve2:
            print(f"    [warn] vision rescue gagal hal {p}: {ve2} — fallback tesseract", flush=True)

    # 4. Fallback: tesseract OCR (vision gagal atau tidak aktif)
    # OCR pintar: coba beberapa konfigurasi (psm/bahasa/kolom/potong) lalu
    # pilih hasil dengan confidence tertinggi. Menggantikan satu panggilan
    # `--psm 3` yang mencampur dua kolom (halaman indeks Djambi: conf 53.9
    # → 64.0 setelah dipecah per kolom).
    ocr_prefix = str(WORK_DIR / f"ocr_{p}")
    # Halaman kosong: jangan buang waktu OCR (tidak ada yang bisa dibaca).
    try:
        import ocr_pintar as _OP
        benar_kosong = _OP.halaman_kosong(src_png)
    except Exception:
        benar_kosong = False
    if benar_kosong:
        print(f"    Hal {p}: halaman kosong (tanpa tinta) — lewati OCR", flush=True)
        return '', src_png
    try:
        import ocr_pintar as _OP
        teks, info = _OP.baca_halaman_pintar(
            src_png, tulis_log=lambda m: print(m, flush=True))
        if info.get('kata'):
            print(f"    Hal {p}: OCR {info['kata']} kata (conf {info['conf']}, "
                  f"{info['varian']})", flush=True)
            return teks, src_png
        # OCR pintar tidak menghasilkan teks layak → coba tesseract biasa
        print(f"    Hal {p}: OCR pintar tanpa hasil layak — coba tesseract dasar",
              flush=True)
    except Exception as oe:
        print(f"    [warn] OCR pintar gagal hal {p}: {oe} — tesseract dasar", flush=True)
    try:
        subprocess.run([
            "tesseract", str(src_png), ocr_prefix, "-l", "nld+eng+ind", "--psm", "3"
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise RuntimeError(
            "tesseract tidak ditemukan — pasang tesseract-ocr "
            "(+ bahasa nld/eng/ind) untuk buku scan")
    txt_path = pathlib.Path(f"{ocr_prefix}.txt")
    if not txt_path.exists():
        raise RuntimeError(f"tesseract tidak menghasilkan output untuk halaman {p}")
    return txt_path.read_text(errors="replace").strip(), src_png

def merge_ocr_paragraphs(txt):
    """Gabungkan baris OCR menjadi paragraf alami untuk EPUB.
    - Baris kosong → batas paragraf
    - Baris sebelumnya pendek (relatif thd lebar teks) + diakhiri titik → batas
    - Dehyphenation: 'konti-' + 'nental' → 'kontinental' (selalu digabung)
    Return string paragraf dipisah baris kosong."""
    raw = [l.strip() for l in txt.splitlines()]
    max_line = max((len(l) for l in raw if l), default=0)
    thresh = max(40, int(max_line * 0.7))   # "pendek" relatif thd lebar teks
    paras, cur = [], []

    def flush():
        if cur:
            paras.append(" ".join(cur))
            cur.clear()

    for s in raw:
        if not s:
            flush()
            continue
        if cur:
            prev = cur[-1]
            if prev.endswith('-'):
                cur[-1] = prev[:-1] + s     # dehyphenate: selalu digabung
                continue
            if len(prev) < thresh and prev.endswith(('.', '!', '?', '…', '"')):
                flush()                     # akhir kalimat di baris pendek → paragraf baru
        cur.append(s)
    flush()
    return "\n\n".join(paras)

def _append_illustrations(p, lines, ilus, src_png):
    """Sisipkan ilustrasi hasil deteksi vision:
    - >=2 ilustrasi → full-page image + terjemahan di bawah
    - 1 ilustrasi → smart-crop dengan deteksi konten (numpy)."""
    from PIL import Image as _PILImage
    if len(ilus) >= 2:
        dest = IMG_DIR / f"page_{p:04d}.jpg"
        try:
            src_full = src_png or _render_page_png(p)
            _PILImage.open(str(src_full)).convert('RGB').save(
                str(dest), 'JPEG', quality=85)   # PNG 300dpi besar → JPEG hemat
            lines.append(
                f"<div class='illustration-wrapper'><figure>"
                f"<img src='images/page_{p:04d}.jpg' alt='Halaman {p}' "
                f"style='max-width:100%;'>"
                f"<figcaption>Ilustrasi asli halaman {p} (terjemahan di bawah)</figcaption>"
                f"</figure></div>"
            )
            print(f"    Hal {p}: {len(ilus)} ilustrasi -> full-page image (JPEG)", flush=True)
        except Exception as fe:
            print(f"    [warn] gagal full-page hal {p}: {fe}", flush=True)
        return

    # --- 1 ilustrasi → smart crop ---
    src_for_crop = src_png or _render_page_png(p)
    img_full = _PILImage.open(str(src_for_crop)).convert('RGB')
    w_img, h_img = img_full.size
    import numpy as np
    img_arr = np.array(img_full.convert('L'))
    has_content_mask = img_arr < 200
    rows_with_content = np.where(np.any(has_content_mask, axis=1))[0]
    cols_with_content = np.where(np.any(has_content_mask, axis=0))[0]
    if len(rows_with_content) < 10 or len(cols_with_content) < 10:
        print(f"    [warn] hal {p} tidak ada konten visual cukup", flush=True)
        return
    for idx, ill in enumerate(ilus):
        try:
            ys_pct = max(0.0, min(100.0, float(ill.get('y_start_pct', 0))))
            ye_pct = max(0.0, min(100.0, float(ill.get('y_end_pct', 100))))
            if ye_pct - ys_pct < 5:
                continue
            y1_vision = int(h_img * ys_pct / 100)
            y2_vision = int(h_img * ye_pct / 100)
            margin = int((y2_vision - y1_vision) * 0.15)
            y1 = max(0, y1_vision - margin)
            y2 = min(h_img, y2_vision + margin)
            region_mask = has_content_mask[y1:y2, :]
            region_cols = np.where(np.any(region_mask, axis=0))[0]
            if len(region_cols) < 5:
                continue
            # perluas ke bawah selama ada konten menempel (batasi 1.2x tinggi ilus)
            y2_try = y2
            while y2_try < h_img and has_content_mask[y2_try:y2_try + 20, :].any():
                y2_try += 20
            max_ext = int((y2_vision - y1_vision) * 1.2)
            if y2_try > y2 and (y2_try - y2) < max_ext:
                y2 = min(h_img, y2_try)
            region_mask = has_content_mask[y1:y2, :]
            region_cols = np.where(np.any(region_mask, axis=0))[0]
            x1, x2 = (0, w_img) if len(region_cols) < 5 else \
                (max(0, int(region_cols[0])), min(w_img, int(region_cols[-1]) + 1))
            crop = img_full.crop((x1, y1, x2, y2))
            max_dim = max(crop.width, crop.height)
            if max_dim > 1200:
                r = 1200 / max_dim
                crop = crop.resize((int(crop.width * r), int(crop.height * r)),
                                   _PILImage.LANCZOS)
            crop_path = IMG_DIR / f"crop_{p:04d}_{idx + 1}.jpg"
            crop.save(str(crop_path), 'JPEG', quality=85)
            label = str(ill.get('label', f'Gambar {idx + 1}'))
            desc = str(ill.get('description', ''))
            try:
                raw_caption = f"{label}. {desc}".strip()
                id_caption, _ = translate_page_text(raw_caption, page_num=p)
            except Exception:
                id_caption = label
            lines.append("<div class='illustration-wrapper'><figure>")
            lines.append(f"<img src='images/crop_{p:04d}_{idx + 1}.jpg' alt='{_esc(label)}'>")
            lines.append(f"<figcaption>{_esc(id_caption)}</figcaption>")
            lines.append("</figure></div>")
        except Exception as ie:
            print(f"    [warn] crop gagal hal {p} ilus {idx + 1}: {ie}", flush=True)
    print(f"    Hal {p}: {len(ilus)} ilustrasi cropped (smart)", flush=True)

def process_page(p):
    """Proses satu halaman (dipanggil paralel oleh pool). Return (p, True/False)."""
    if _stop:
        return p, False
    page_html = WORK_DIR / f"page_{p:04d}.html"
    if page_html.exists():
        save_state(p)
        return p, True
    try:
        print(f"[*] Hal {p}/{MAX_PAGE} ekstraksi teks...", flush=True)
        # Cache vision hanya boleh dipakai jika page hasil vision masih ada.
        # Jika halaman belum ada akibat crash, hapus cache visual basi agar
        # retry vision penuh dapat membangun kembali teks + deteksi ilustrasi.
        il_cache = WORK_DIR / f"illustrations_{p}.json"
        if not page_html.exists() and il_cache.exists():
            il_cache.unlink(missing_ok=True)
        raw_text, src_png = extract_text(p)
        # Buang header/footer/URL/nomor halaman berulang SEBELUM ke LLM
        raw_text = strip_running_headers(raw_text)
        word_cnt = len(raw_text.split())
        # Gambar ASLI dari PDF (bukan render ulang halaman). Dipakai untuk
        # menyisipkan ilustrasi di halaman yang juga berisi teks.
        gambar_asli = []
        try:
            gambar_asli = extract_pdf_images(p)
        except Exception as ge:
            print(f"    [warn] ekstraksi gambar hal {p} gagal: {ge}", flush=True)
        if word_cnt < 25:
            # Layout harus mengalahkan heuristik kontras: kertas warna rata
            # dengan peta/tulisan tangan tetap punya konten visual bermakna.
            _LY = None
            layout = None
            keputusan = None
            try:
                import layout_yolo as _LY
                if src_png is None:
                    src_png = _render_page_png(p)
                layout = _LY.deteksi_layout(src_png)
                keputusan = _LY.klasifikasi_dari_data(layout) if layout else None
                print(f"    Hal {p}: layout {keputusan or 'tidak tersedia'}", flush=True)
            except Exception as le:
                print(f"    [warn] layout halaman {p} gagal: {le}", flush=True)

            perlu_vision = USE_VISION and (
                not keputusan or keputusan.get('jenis') in ('gambar', 'campuran', 'tabel'))
            if perlu_vision:
                try:
                    vt, ilus = vision_ocr_page(src_png, p, text_only=False)
                    if vt and len(vt.split()) >= 5:
                        raw_text = strip_running_headers(vt)
                        word_cnt = len(raw_text.split())
                        il_cache = WORK_DIR / f"illustrations_{p}.json"
                        if ilus:
                            il_cache.write_text(json.dumps(ilus))
                        print(f"    Hal {p}: vision selektif OCR {word_cnt} kata, "
                              f"{len(ilus or [])} ilustrasi", flush=True)
                except Exception as ve:
                    print(f"    [warn] vision selektif hal {p} gagal: {ve}", flush=True)

            visual_ada = bool(layout and (layout.get('gambar', 0) or layout.get('tabel', 0)))
            if not visual_ada and keputusan and keputusan.get('jenis') == 'kosong':
                try:
                    import ocr_pintar as _OP
                    if src_png is None:
                        src_png = _render_page_png(p)
                    if _OP.halaman_kosong(src_png):
                        print(f"    Hal {p}: kosong menurut layout/OCR", flush=True)
                        page_html.write_text(f"<h2>Halaman {p}</h2>\n")
                        save_state(p)
                        return p, True
                except Exception:
                    pass

            keterangan = ' (peta/ilustrasi)' if keputusan and keputusan.get('jenis') in ('gambar', 'campuran') else ''
            if gambar_asli:
                html = f"<h2>Halaman {p} (Ilustrasi){keterangan}</h2>\n"
                for i, g in enumerate(gambar_asli):
                    nama, _ = simpan_gambar(g, f"fig_{p:04d}_{i + 1}")
                    if nama:
                        html += (f"<div class='illustration-wrapper'><figure>"
                                 f"<img src='images/{nama}' alt='Hal {p}' "
                                 f"style='max-width:100%;'/></figure></div>\n")
            else:
                if src_png is None:
                    src_png = _render_page_png(p)
                nama, _ = simpan_gambar(src_png, f"page_{p:04d}", kualitas=85)
                nama = nama or f"page_{p:04d}.png"
                html = (f"<h2>Halaman {p} (Ilustrasi){keterangan}</h2>\n"
                        f"<div><img src='images/{nama}' alt='Hal {p}' "
                        f"style='max-width:100%;'/></div>")
            if word_cnt >= 5:
                id_txt, _ = translate_page_text(raw_text, page_num=p)
                paras = [clean_paragraph_text(x.strip())
                         for x in merge_ocr_paragraphs(id_txt).split("\n\n")]
                html += ''.join(f"\n<p>{_esc(x)}</p>" for x in paras if x)
        else:
            lines = [f"<h2>Halaman {p}</h2>"]

            # --- Deteksi layout berbasis model (DocLayout-YOLO) ---
            # Model memutuskan dari ISI halaman: teks / gambar / tabel /
            # campuran. Ini lebih andal daripada geometri untuk buku pindai.
            layout = None
            _LY = None
            try:
                import layout_yolo as _LY2
                _LY = _LY2
                if src_png is None:
                    src_png = _render_page_png(p)
                layout = _LY.deteksi_layout(src_png)
            except Exception as le:
                print(f"    [warn] deteksi layout hal {p}: {le}", flush=True)
            jenis = (_LY.klasifikasi_dari_data(layout)['jenis']
                     if (layout and _LY) else None)

            _tabel, _alasan_tabel = halaman_tabel_atau_toc(p, raw_text)

            if jenis == 'campuran':
                # Halaman berisi teks DAN tabel/gambar. Teks naratif tetap
                # diterjemahkan; HANYA area tabel/gambar yang disisipkan.
                # Menyisipkan seluruh halaman akan menduplikasi teks
                # (asli Belanda + terjemahan) — itu bug lama.
                print(f"    Hal {p}: campuran teks+tabel/gambar — teks tetap "
                      f"diterjemahkan, potongan tabel disisipkan", flush=True)
                try:
                    kotak = [k for k in (layout or {}).get('kotak', [])
                             if k['label'] in ('table', 'figure')
                             and k['conf'] >= 0.40]
                    if src_png is None:
                        src_png = _render_page_png(p)
                    potong = (_LY.potong_kotak(src_png, kotak, IMG_DIR,
                                               f"potong_{p:04d}")
                              if _LY else [])
                    for i, berkas in enumerate(potong, 1):
                        nama = pathlib.Path(berkas).name
                        lines.append(
                            f"<div class='illustration-wrapper'><figure>"
                            f"<img src='images/{nama}' alt='Tabel/gambar hal {p}' "
                            f"style='max-width:100%;'>"
                            f"<figcaption>Tabel/gambar asli halaman {p} "
                            f"(bagian {i}) — teks di sekitarnya diterjemahkan."
                            f"</figcaption></figure></div>")
                    if potong:
                        print(f"    Hal {p}: {len(potong)} potongan "
                              f"tabel/gambar disisipkan", flush=True)
                except Exception as te:
                    print(f"    [warn] gagal potong tabel hal {p}: {te}",
                          flush=True)
            # --- TABEL / DAFTAR ISI murni: full-page image, SKIP terjemahan ---
            if jenis == 'tabel' or _tabel:
                if _alasan_tabel:
                    print(f"    Hal {p}: tabel/daftar isi — {_alasan_tabel}",
                          flush=True)
                try:
                    dest = IMG_DIR / f"page_{p:04d}.jpg"
                    src_full = src_png or _render_page_png(p)
                    from PIL import Image as _PIL2
                    img = _PIL2.open(str(src_full)).convert('RGB')
                    if max(img.size) > 1600:
                        r = 1600 / max(img.size)
                        img = img.resize((int(img.width * r), int(img.height * r)),
                                         _PIL2.LANCZOS)
                    img.save(str(dest), 'JPEG', quality=85)
                    lines.append(
                        f"<div class='illustration-wrapper'><figure>"
                        f"<img src='images/page_{p:04d}.jpg' alt='Tabel hal {p}' "
                        f"style='max-width:100%;'>"
                        f"<figcaption>Tabel/daftar asli halaman {p} — tampilan asli "
                        f"dipertahankan (terjemahan diabaikan karena struktur tabel "
                        f"tidak dapat dipertahankan).</figcaption>"
                        f"</figure></div>"
                    )
                    html = "\n".join(lines)
                    tmp = page_html.with_suffix('.tmp')
                    tmp.write_text(html)
                    tmp.replace(page_html)
                    _cleanup_page_temp(p)
                    save_state(p)
                    print(f"[OK] Hal {p} selesai (tabel - image only).", flush=True)
                    return p, True
                except Exception as te:
                    print(f"    [warn] gagal sisip tabel hal {p}: {te}", flush=True)

            print(f"    Hal {p}: terjemahan ({word_cnt} kata)...", flush=True)
            id_txt, from_cache = translate_page_text(raw_text, page_num=p)
            if from_cache:
                print(f"    Hal {p}: [cache] terjemahan ditemukan di cache", flush=True)

            # --- VISION: sisipkan ilustrasi hasil deteksi ---
            ilus_path = WORK_DIR / f"illustrations_{p}.json"
            if ilus_path.exists():
                try:
                    ilus = json.loads(ilus_path.read_text())
                    if isinstance(ilus, list) and ilus:
                        _append_illustrations(p, lines, ilus, src_png)
                except Exception as iee:
                    print(f"    [warn] ilustrasi hal {p} gagal diproses: {iee}", flush=True)

            # PRESERVE_IMAGES: sisipkan gambar halaman utuh di atas teks
            if PRESERVE_IMAGES and src_png is not None:
                dest = IMG_DIR / f"page_{p:04d}.png"
                try:
                    shutil.copy(src_png, dest)
                    lines.append(
                        f"<div class='page-image'><img src='images/page_{p:04d}.png' "
                        f"alt='Halaman {p}' style='max-width:100%;'/></div>"
                    )
                except Exception as ie:
                    print(f"    [warn] gagal copy gambar halaman {p}: {ie}", flush=True)

            # --- paragraf alami: gabungkan baris OCR/terjemahan ---
            for para in merge_ocr_paragraphs(id_txt).split("\n\n"):
                bersih = clean_paragraph_text(para.strip())
                if bersih:
                    lines.append(f"<p>{_esc(bersih)}</p>")

            # --- ILUSTRASI ASLI PDF di halaman teks ---
            # Halaman dengan BANYAK teks: gambar seukuran halaman hampir pasti
            # scan halaman itu sendiri (sudah diwakili teks terjemahan) →
            # jangan disisipkan, isi buku jadi ganda. Ilustrasi kecil di dalam
            # teks tetap disisipkan.
            if gambar_asli:
                disisip = 0
                dilewat = 0
                for i, g in enumerate(gambar_asli):
                    if not _gambar_layak_sisip(g, p):
                        dilewat += 1
                        continue
                    nama, _ = simpan_gambar(g, f"fig_{p:04d}_{i + 1}")
                    if nama:
                        lines.append(
                            f"<div class='illustration-wrapper'><figure>"
                            f"<img src='images/{nama}' alt='Ilustrasi hal {p}' "
                            f"style='max-width:100%;'>"
                            f"<figcaption>Ilustrasi halaman {p}</figcaption>"
                            f"</figure></div>")
                        disisip += 1
                if disisip:
                    print(f"    Hal {p}: {disisip} ilustrasi asli disisipkan", flush=True)
                if dilewat:
                    print(f"    Hal {p}: {dilewat} scan halaman dilewati "
                          f"(teksnya sudah diterjemahkan)", flush=True)
            html = "\n".join(lines)
        # tulis atomik: tmp → rename (tidak ada setengah-file)
        tmp = page_html.with_suffix('.tmp')
        tmp.write_text(html)
        tmp.replace(page_html)
        _cleanup_page_temp(p)
        save_state(p)
        print(f"[OK] Hal {p} selesai.", flush=True)
        return p, True
    except Exception as e:
        log_error(p, e)
        _cleanup_page_temp(p)   # bersihkan sisa sementara agar sweep berikutnya bersih
        return p, False

# ---------------------------------------------------------------- main
def run_wave(pages):
    """Proses satu gelombang halaman secara paralel. Return jumlah sukses."""
    ok = 0
    done = 0
    total = len(pages)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(process_page, p): p for p in pages}
        for fut in as_completed(futures):
            p = futures[fut]
            try:
                _, success = fut.result()
                if success:
                    ok += 1
            except Exception as e:
                log_error(p, e)
            done += 1
            if done % 50 == 0 or done == total:
                pct = int(done / total * 100)
                print(f"  Progress gelombang: {done}/{total} ({pct}%) — {ok} ok, "
                      f"{done - ok} error", flush=True)
    return ok

def _repair_state():
    """Clamp MAX_PAGE ke jumlah halaman PDF riil + perbaiki state phantom.
    Phantom pages = missing_pages/total_pages di luar isi PDF sebenarnya
    (mis. MAX_PAGE env 480 padahal PDF 324 halaman) → job false-error."""
    global MAX_PAGE
    real = pdf_page_count()
    if real:
        if MAX_PAGE <= 0:
            # count_pages gagal di app saat upload → jangan biarkan job selesai 0 halaman
            print(f"[fix] MAX_PAGE {MAX_PAGE} tidak valid → set ke halaman riil PDF {real}",
                  flush=True)
            MAX_PAGE = real
        elif MAX_PAGE > real:
            print(f"[fix] MAX_PAGE {MAX_PAGE} > halaman riil PDF ({real}) → clamp ke {real}",
                  flush=True)
            MAX_PAGE = real
    elif MAX_PAGE <= 0:
        print("[warn] jumlah halaman PDF tidak bisa dibaca & MAX_PAGE 0 — "
              "pakai 480; halaman di luar rentang akan gagal terlihat", flush=True)
        MAX_PAGE = 480
    st = load_state()
    missing = [p for p in range(1, MAX_PAGE + 1)
               if not (WORK_DIR / f"page_{p:04d}.html").exists()]
    stale_missing = st.get('missing_pages') or []
    if stale_missing != missing or st.get('total_pages') != MAX_PAGE:
        if any(x > MAX_PAGE for x in stale_missing):
            print(f"[fix] state phantom dibersihkan: "
                  f"{len([x for x in stale_missing if x > MAX_PAGE])} halaman di luar PDF",
                  flush=True)
        st['missing_pages'] = missing
        st['total_pages'] = MAX_PAGE
        if not missing:
            st['status'] = 'done'
            print("[fix] Semua halaman riil sudah ada → status done", flush=True)
        tmp = STATE_FILE.with_suffix('.tmp')
        tmp.write_text(json.dumps(st))
        tmp.replace(STATE_FILE)
    return missing

def main():
    # Tulis PID file — buat cancel bekerja setelah service restart
    try:
        (WORK_DIR / '.runner.pid').write_text(str(os.getpid()))
    except Exception as e:
        print(f"[warn] gagal tulis PID file: {e}", flush=True)

    missing = _repair_state()
    ps = load_pages_status()   # per-page status: attempts, last_error
    pending = missing
    print(f"Total {MAX_PAGE} halaman, pending {len(pending)}, "
          f"workers {WORKERS}, gelombang {BATCH}, sweep maks {SWEEPS}", flush=True)
    if not pending:
        print("Semua halaman sudah ada — cukup rebuild EPUB.", flush=True)

    sweep = 0
    while pending and sweep < SWEEPS and not _stop:
        sweep += 1
        if sweep > 1:
            wait = 30
            print(f"=== Sweep {sweep}/{SWEEPS}: retry {len(pending)} halaman "
                  f"gagal (tunggu {wait}s dulu) ===", flush=True)
            for _ in range(wait):
                if _stop:
                    break
                time.sleep(1)
        remaining = list(pending)
        # proses dalam gelombang BATCH → EPUB diperbarui berkala
        for i in range(0, len(remaining), BATCH):
            if _stop:
                break
            wave = remaining[i:i + BATCH]
            ok = run_wave(wave)
            try:
                update_epub()
                print(f"=== Gelombang selesai ({ok}/{len(wave)} sukses) → EPUB diperbarui ===",
                      flush=True)
            except Exception as e:
                log_error(0, e)
        # hitung ulang pending setelah sweep
        pending = [p for p in pending if not (WORK_DIR / f"page_{p:04d}.html").exists()]
        # catat percobaan per halaman
        for p in pending:
            ent = ps.get(str(p), {})
            ent['attempts'] = ent.get('attempts', 0) + 1
            ps[str(p)] = ent
        save_pages_status(ps)
        if pending and sweep < SWEEPS:
            print(f"[!] {len(pending)} halaman masih gagal, akan diulang.", flush=True)

    # ---- status akhir (fail-safe: tidak ada halaman hilang diam-diam)
    missing = [p for p in range(1, MAX_PAGE + 1)
               if not (WORK_DIR / f"page_{p:04d}.html").exists()]
    try:
        update_epub()
    except Exception as e:
        log_error(0, e)
    if _stop:
        save_state(status="cancelled", missing_pages=missing)
        print(f"DIHENTIKAN: {len(missing)} halaman belum selesai (bisa dilanjutkan).", flush=True)
    elif missing:
        save_state(status="error", missing_pages=missing)
        print(f"ERROR: {len(missing)} halaman gagal setelah {SWEEPS} sweep: {missing}", flush=True)
        print("Job ditandai error — gunakan tombol 'Coba lagi' di dashboard.", flush=True)
        sys.exit(1)
    elif not EPUB_PATH.exists():
        # semua halaman ada tetapi EPUB tidak terbangun → JANGAN bilang done
        save_state(MAX_PAGE, status="error",
                   error_msg="EPUB gagal dibangun — pastikan pandoc terpasang")
        print("ERROR: halaman lengkap tetapi EPUB gagal dibangun (pandoc?).", flush=True)
        sys.exit(1)
    else:
        save_state(MAX_PAGE, status="done", missing_pages=[])
        print(f"SELESAI 100%: semua {MAX_PAGE} halaman → {EPUB_PATH}", flush=True)

def _sigterm(signum, frame):
    global _stop
    _stop = True
    print("[SIGTERM] berhenti setelah halaman aktif selesai...", flush=True)

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _sigterm)
    signal.signal(signal.SIGINT, _sigterm)
    try:
        main()
    except SystemExit:
        raise                       # exit path yang disengaja (error/cancel) biarkan lewat
    except BaseException:
        # kegagalan tak terduga: catat ke error.log + state error, bukan mati diam-diam
        import traceback as _tb
        err = f"[FATAL] runner berhenti tak terduga: {sys.exc_info()[1]}\n{_tb.format_exc()}"
        print(err, file=sys.stderr, flush=True)
        try:
            with open(ERROR_LOG, "a") as f:
                f.write(err + "\n")
            save_state(status="error")
        except Exception:
            pass
        sys.exit(1)
    finally:
        # hapus PID file saat keluar (selesai / dihentikan)
        try:
            (WORK_DIR / '.runner.pid').unlink(missing_ok=True)
        except Exception:
            pass
