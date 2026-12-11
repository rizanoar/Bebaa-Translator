"""Bangun EPUB uji untuk halaman tertentu tanpa mengubah EPUB asli.

Pakai: python3 pulihkan_halaman_mrc.py <job_dir> <pdf_page>[,<pdf_page>...]

Cara kerja:
- Salin job ke direktori sementara, potong book.pdf menjadi hanya halaman
  yang diminta (pdfseparate + pdfunite) sehingga pipeline memproses halaman
  itu dari sumber aslinya tanpa menerjemahkan ulang seluruh buku.
- Jalankan proses per halaman dengan pipeline terbaru, lalu ganti nomor
  judulnya kembali ke nomor halaman PDF asli.
- Bangun EPUB uji BERISI hanya halaman-halaman tersebut, dengan nama file
  terpisah. Job asli, page_*.html asli, dan terjemahan.epub tidak disentuh.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def main(job_arg, pages_arg):
    job = pathlib.Path(job_arg).resolve()
    pages = [int(x) for x in pages_arg.replace(',', ' ').split()]
    meta = json.loads((job / 'meta.json').read_text())

    work = pathlib.Path(tempfile.mkdtemp(prefix='epub_uji_'))
    (work / 'images').mkdir()
    (work / 'meta.json').write_text(json.dumps({
        'title': meta.get('title'), 'filename': meta.get('filename'),
        'total_pages': len(pages)}))
    print('kerja:', work)

    parts = []
    for i, p in enumerate(pages):
        out = work / f'src{i}.pdf'
        subprocess.run(['pdfseparate', '-f', str(p), '-l', str(p),
                        str(job / 'book.pdf'), str(out)], check=True)
        parts.append(out)
    subprocess.run(['pdfunite', *[str(x) for x in parts],
                    str(work / 'book.pdf')], check=True)
    for f in parts:
        f.unlink(missing_ok=True)

    os.environ.update(PDF=str(work / 'book.pdf'), WORK_DIR=str(work),
                      BOOK_TITLE=str(meta.get('title')),
                      MAX_PAGE=str(len(pages)), WORKERS='1', SWEEPS='1',
                      USE_VISION=str(meta.get('use_vision', '0')))

    import runner
    for new_page, src_page in enumerate(pages, start=1):
        ok = runner.process_page(new_page)
        f = work / f'page_{new_page:04d}.html'
        html = f.read_text()
        # kembalikan nomor halaman ke nomor PDF asli
        html = html.replace(f'Halaman {new_page}', f'Halaman {src_page}', 1)
        f.write_text(html)
        print(f'halaman {src_page} -> {ok}, {len(html)} byte, '
              f'{html.count("<img")} gambar')

    runner.EPUB_PATH = work / 'epub_uji.epub'
    runner.update_epub()
    out = job / f'uji_halaman_{"_".join(map(str, pages))}.epub'
    shutil.copy2(runner.EPUB_PATH, out)
    print('EPUB uji:', out, out.stat().st_size)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
