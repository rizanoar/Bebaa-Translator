"""Perbaiki ilustrasi MRC yang sudah terlanjur masuk ke EPUB lama.

Masalah: PDF dari Archive.org/LuraDocument menyimpan tiap halaman sebagai
lapisan gambar 117 dpi + mask JBIG2. Pipeline lama mengekstrak lapisan itu
sebagai "ilustrasi", hasilnya:
  - halaman teks mendapat gambar kosong/buram sehalaman penuh, dan
  - halaman plate mendapat lapisan latar / mask hitam-putih yang tampak
    seperti hasil X-ray, sementara plate aslinya tidak pernah muncul.

Deteksi per halaman dari `pdfimages -list`: halaman yang punya objek
bertipe mask adalah halaman komposit MRC, jadi semua gambar hasil ekstraksi
halaman itu bukan ilustrasi.

Skrip ini tidak memanggil LLM:
  1. Buang blok <figure> yang merujuk gambar hasil ekstraksi halaman MRC.
  2. Halaman plate (foto/etsa sehalaman penuh, terdeteksi dari tinta
     halaman: 15% <= gelap <= 95% dan std >= 35 pada render 40 dpi) diberi
     render halaman penuh 200 dpi.
  3. Halaman teks tidak diberi gambar.
  4. Bangun EPUB baru dengan nama terpisah; EPUB asli tidak disentuh.

Pakai: python3 perbaiki_gambar_mrc.py <job_dir> [--terapkan]
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

IMG_RE = re.compile(r"src='images/(fig_(\d{4})_\d+\.jpg)'")
FIG_BLOCK = re.compile(
    r"<div class='illustration-wrapper'><figure>.*?</figure></div>", re.S)
PARA_RE = re.compile(r'<p[^>]*>(.*?)</p>', re.S)
RENDER_CAPTION = 'Halaman asli'


def _halaman_mrc(job):
    """Set nomor halaman yang punya objek mask (halaman komposit MRC)."""
    pdf = pathlib.Path(job) / 'book.pdf'
    out = subprocess.run(['pdfimages', '-list', str(pdf)],
                         capture_output=True, text=True, timeout=3600).stdout
    mrc = set()
    for line in out.splitlines()[2:]:
        f = line.split()
        if len(f) >= 6 and f[0].isdigit() and f[2].lower() == 'mask':
            mrc.add(int(f[0]))
    return mrc


def _tinta_halaman(job, nomor, dpi=40):
    """(persen piksel gelap, std) halaman pada render kecil."""
    import numpy as np
    from PIL import Image
    tmpdir = pathlib.Path(job) / '.imgtmp'
    tmpdir.mkdir(exist_ok=True)
    tmp = tmpdir / f'scan{nomor}'
    subprocess.run(['pdftoppm', '-f', str(nomor), '-l', str(nomor),
                    '-r', str(dpi), '-gray', '-png', '-singlefile',
                    str(pathlib.Path(job) / 'book.pdf'), str(tmp)], check=True)
    with Image.open(str(tmp) + '.png') as im:
        a = np.array(im.convert('L'))
    pathlib.Path(str(tmp) + '.png').unlink(missing_ok=True)
    return (a < 180).mean() * 100, float(a.std())


def _halaman_plate(job, halaman, dpi=40):
    """Set halaman yang berisi foto/etsa sehalaman penuh.

    Halaman teks: tinta jarang (<15%) walau std tinggi. Halaman kosong atau
    sampul gelap: std rendah. Plate punya tinta padat DAN kontras tinggi.
    """
    plates = set()
    for n in sorted(halaman):
        gelap, std = _tinta_halaman(job, n, dpi)
        if 15 <= gelap <= 95 and std >= 35:
            plates.add(n)
    return plates


def _jumlah_kata(html):
    total = 0
    for p in PARA_RE.findall(html):
        total += len(re.sub(r'<[^>]+>', '', p).split())
    return total


def analisis(job):
    job = pathlib.Path(job)
    mrc = _halaman_mrc(job)
    lap = {'buang': [], 'render': [], 'mrc_pages': len(mrc)}
    kandidat = []
    for f in sorted(job.glob('page_*.html')):
        nomor = int(f.stem.split('_')[1])
        if nomor not in mrc:
            continue
        html = f.read_text(errors='replace')
        palsu = [r for r, pg in IMG_RE.findall(html) if int(pg) == nomor]
        if palsu:
            lap['buang'].append((nomor, palsu))
        kandidat.append(nomor)
    lap['render'] = sorted(_halaman_plate(job, kandidat))
    return lap


def render_halaman(job, nomor, dpi=200):
    job = pathlib.Path(job)
    tujuan = job / 'images' / f'page_{nomor:04d}.jpg'
    tmpdir = job / '.imgtmp'
    tmpdir.mkdir(exist_ok=True)
    tmp = tmpdir / f'render{nomor}'
    subprocess.run(['pdftoppm', '-f', str(nomor), '-l', str(nomor),
                    '-r', str(dpi), '-jpeg', '-singlefile',
                    str(job / 'book.pdf'), str(tmp)], check=True)
    src = pathlib.Path(str(tmp) + '.jpg')
    from PIL import Image
    with Image.open(src) as im:
        im = im.convert('RGB')
        if max(im.size) > 1600:
            r = 1600 / max(im.size)
            im = im.resize((int(im.width * r), int(im.height * r)),
                           Image.LANCZOS)
        im.save(tujuan, 'JPEG', quality=85)
    src.unlink(missing_ok=True)
    return tujuan.name


def terapkan(job):
    job = pathlib.Path(job)
    lap = analisis(job)
    cadangan = job / 'backup_html_mrc'
    cadangan.mkdir(exist_ok=True)
    plates = set(lap['render'])
    semua = {int(f.stem.split('_')[1]) for f in job.glob('page_*.html')}
    for nomor in sorted((x[0] for x in lap['buang']) or semua):
        f = job / f'page_{nomor:04d}.html'
        if not f.exists():
            continue
        backup = cadangan / f.name
        if not backup.exists():
            shutil.copy2(f, backup)
        html = f.read_text(errors='replace')
        palsu = dict(lap['buang']).get(nomor, [])

        def buang_figure(m):
            blok = m.group(0)
            if any(r in blok for r in palsu):
                return ''
            # render lama hasil skrip ini (caption penanda) dibuang dulu
            return '' if RENDER_CAPTION in blok else blok

        baru = FIG_BLOCK.sub(buang_figure, html).rstrip()
        lama = job / 'images' / f'page_{nomor:04d}.jpg'
        if nomor in plates:
            nama = render_halaman(job, nomor)
            baru += ("\n<div class='illustration-wrapper'><figure>"
                     f"<img src='images/{nama}' alt='Halaman {nomor}' "
                     "style='max-width:100%;'><figcaption>Halaman asli "
                     f"{nomor} — tampilan halaman dipertahankan."
                     "</figcaption></figure></div>")
        elif lama.exists() and nomor in semua:
            lama.unlink()
        f.write_text(baru + "\n")
    return lap


def bangun_epub(job, nama_keluar):
    job = pathlib.Path(job)
    meta = json.loads((job / 'meta.json').read_text())
    os.environ.update(PDF=str(job / 'book.pdf'), WORK_DIR=str(job),
                      BOOK_TITLE=str(meta.get('title')),
                      MAX_PAGE=str(meta.get('total_pages')),
                      WORKERS='1', USE_VISION='0')
    import runner
    runner.EPUB_PATH = pathlib.Path(nama_keluar)
    runner.update_epub()
    return pathlib.Path(nama_keluar)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    job = sys.argv[1]
    if '--terapkan' not in sys.argv:
        lap = analisis(job)
        print('halaman MRC di PDF        :', lap['mrc_pages'])
        print('halaman gambar palsu      :', len(lap['buang']))
        print('halaman plate (dirender)  :', len(lap['render']), lap['render'])
    else:
        lap = terapkan(job)
        out = bangun_epub(job, pathlib.Path(job) / 'terjemahan_mrc_fixed.epub')
        print('dibersihkan:', len(lap['buang']),
              'plate di-render:', len(lap['render']))
        print('EPUB baru:', out, out.stat().st_size)
