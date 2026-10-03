"""Generate the team's portable native-PDF smoke-test sample (no external font)."""
from pathlib import Path
import pymupdf


def main():
    target = Path(__file__).resolve().parents[1] / 'data' / 'samples' / 'team-demo.pdf'
    target.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((60, 60), '1. Financial results', fontsize=20)
        page.insert_text((60, 100), 'Table 1. Revenue', fontsize=11)
        for x in (60, 240, 420):
            page.draw_line((x, 120), (x, 225))
        for y in (120, 155, 190, 225):
            page.draw_line((60, y), (420, y))
        for x, y, text in ((70, 143, 'Year'), (250, 143, 'Revenue'),
                           (70, 178, '2024'), (250, 178, '100 million'),
                           (70, 213, '2025'), (250, 213, '130 million')):
            page.insert_text((x, y), text, fontsize=11)
        page = document.new_page()
        page.insert_text((60, 60), '2. Management discussion', fontsize=20)
        page.insert_text((60, 110), 'Revenue increased because demand recovered. See Table 1.', fontsize=11)
        document.save(target)
    print(target)


if __name__ == '__main__':
    main()
