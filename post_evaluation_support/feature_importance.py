"""Refresh feature-importance titles on existing XAI plot exports."""
from pathlib import Path
from tempfile import TemporaryDirectory

TITLE_PREFIX = 'Feature importance distributions per group'


def refresh_feature_importance_titles(output, disease, dpi):
    output = Path(output)
    pattern = 'Feature_importance_violin_node_*.pdf'
    paths = sorted([*(output/'plots').glob(pattern), *(output/'xai').rglob(pattern)])
    if not paths:
        return

    import pymupdf
    from matplotlib.font_manager import FontProperties, findfont

    title = f'{TITLE_PREFIX} (NeDBIT, {disease}, Normal)'
    font_path = findfont(FontProperties(family='DejaVu Sans'))
    font = pymupdf.Font(fontfile=font_path)
    for path in paths:
        with pymupdf.open(path) as document:
            page = document[0]
            spans = [span for block in page.get_text('dict')['blocks']
                     for line in block.get('lines', []) for span in line['spans']]
            legacy = next((span for span in spans if span['text'] == TITLE_PREFIX), None)
            if legacy is None:
                continue

            for span in spans:
                if span is legacy or ('XAI node' in span['text']
                                      and span['origin'][1] < legacy['origin'][1]):
                    page.add_redact_annot(pymupdf.Rect(span['bbox']) & page.rect,
                                           fill=False, cross_out=False)
            page.apply_redactions(images=0, graphics=0)
            page.insert_font(fontname='ImportanceTitle', fontfile=font_path)
            size = min(legacy['size'], (page.rect.width-24)/font.text_length(title, fontsize=1))
            width = font.text_length(title, fontsize=size)
            center = (legacy['bbox'][0]+legacy['bbox'][2])/2
            left = max(12, min(center-width/2, page.rect.width-width-12))
            page.insert_text((left, legacy['origin'][1]), title, fontname='ImportanceTitle',
                             fontsize=size, color=(.15, .15, .15))

            with TemporaryDirectory(dir=path.parent) as temp:
                draft = Path(temp)/path.name
                document.save(draft, garbage=4, deflate=True)
                draft.replace(path)
            png = path.with_suffix('.png')
            if png.is_file():
                page.get_pixmap(dpi=int(dpi), alpha=False).save(png)
