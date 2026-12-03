"""Final three-panel PDF and a single-sheet measurement workbook."""
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

SKELETON_COLOR = (25, 255, 105)
SKELETON_WIDTH = 3  # Pixels in the final review panel, independent of input resolution.



def sample_day(sample_id):
    return next((s for s in sample_id.split('_') if s.startswith('D') and s[1:].isdigit()), '')


def gray(a, limits):
    lo, hi = limits
    return np.uint8(np.clip((a.astype(float) - lo) / (hi - lo), 0, 1) * 255)


def review_panels(bf, lyve, masks, px, display):
    panels = []
    for index in range(3):
        source = bf if index == 0 else lyve
        limits = display['brightfield' if index == 0 else 'lyve']
        rgb = np.repeat(gray(source, limits)[:, :, None], 3, axis=2)
        if index == 1:
            mask = masks['vessels']
            rgb[mask] = np.uint8(.3 * rgb[mask] + .7 * np.array([25, 255, 105]))
        elif index == 2:
            rgb = np.uint8(rgb * .55)
        image = Image.fromarray(rgb)
        image.thumbnail((1200, 650), Image.Resampling.LANCZOS)
        sx, sy = image.width / lyve.shape[1], image.height / lyve.shape[0]
        draw = ImageDraw.Draw(image)
        if index == 2:
            # Draw after resizing so native-resolution lines stay visible in the PDF.
            # This changes display width only; the graph and measurements are untouched.
            if 'skeleton_edges' in masks:
                vertices = masks['skeleton_vertices_yx_pixels']
                edges = masks['skeleton_edges']
                xy = vertices[:, ::-1] * [sx, sy]
                for a, b in edges:
                    draw.line([tuple(xy[a]), tuple(xy[b])], fill=SKELETON_COLOR, width=SKELETON_WIDTH)
                degree = np.bincount(edges.ravel(), minlength=len(vertices))
                for x, y in xy[degree == 0]:
                    draw.ellipse((x-1, y-1, x+1, y+1), fill=SKELETON_COLOR)
            else:
                # Historical thinning configurations have a raster instead of explicit edges.
                small = Image.fromarray(masks['skeleton'].astype('uint8')*255).resize(image.size, Image.Resampling.BOX)
                visible = ndi.binary_dilation(np.asarray(small) > 0)
                image.paste(SKELETON_COLOR, mask=Image.fromarray(visible.astype('uint8')*255))
        draw.line(list(zip(masks['boundary_x'] * sx, np.arange(lyve.shape[0]) * sy)),
                  fill='cyan', width=2)
        bar_um = min(200, int(lyve.shape[1] * px / 3))
        if bar_um > 0:
            x, y = image.width - 18, image.height - 18
            draw.line((x-bar_um/px*sx, y, x, y), fill='white', width=3)
            draw.text((x-bar_um/px*sx, y-20), f'{bar_um} um', fill='white',
                      font=ImageFont.load_default(size=15))
        panels.append(image)
    return panels


def write_pdf(path, items):
    """One paired-eye page per mouse; additional ROIs continue in pairs."""
    groups = defaultdict(list)
    for row, panels in items:
        day = row.get('day') or sample_day(row['sample_id'])
        groups[day, row['mouse']].append((row, panels))
    pages = [(day, mouse, group[i:i+2]) for (day, mouse), group in groups.items()
             for i in range(0, len(group), 2)]
    width, height = landscape(A3)
    pdf = canvas.Canvas(str(path), pagesize=(width, height), invariant=1)
    pdf.setTitle('LYVE review - final mask and TEASAR skeleton')
    margin, gap = 36, 14
    col_width = (width - 2*margin - 2*gap) / 3
    for page, (day, mouse, group) in enumerate(pages, 1):
        pdf.setFillColorRGB(.09, .17, .23)
        pdf.setFont('Helvetica-Bold', 19)
        pdf.drawString(margin, height-38, f'{day}  |  Mouse {mouse}')
        for index, (row, panels) in enumerate(group):
            top = height - 96 - index * 330
            pdf.setFont('Helvetica-Bold', 13)
            pdf.drawString(margin, top, row['sample_id'])
            pdf.setFont('Helvetica', 11)
            pdf.drawString(margin, top-21,
                f"Boundary {row['boundary_length_mm']:.3f} mm     Area {row['vessel_area_mm2']:.4f} mm²     "
                f"Skeleton length {row['skeleton_length_mm']:.3f} mm     "
                f"Branch points {row.get('branch_point_count', 'N/A')}     Branches {row.get('branch_count', 'N/A')}")
            for col, (title, image) in enumerate(zip(
                    ('Brightfield', 'LYVE mask', 'Skeleton'), panels)):
                x = margin + col * (col_width + gap)
                pdf.setFont('Helvetica-Bold', 10)
                pdf.drawString(x, top-47, title)
                scale = min(col_width/image.width, 245/image.height)
                w, h = image.width*scale, image.height*scale
                pdf.drawImage(ImageReader(image), x, top-57-h, width=w, height=h)
        pdf.setFont('Helvetica', 9)
        pdf.drawRightString(width-margin, 20, f'{page} / {len(pages)}')
        pdf.showPage()
    pdf.save()


def write_workbook(path, rows):
    """Export one table of full-precision measurements."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.page import PageMargins
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Results'
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = 'C2'
    keys = ['day', 'sample_id', 'boundary_length_mm', 'vessel_area_mm2',
            'skeleton_length_mm', 'branch_point_count', 'branch_count']
    headers = ['Day', 'Sample', 'Boundary length (mm)', 'Vessel area (mm²)',
               'Skeleton length (mm)', 'Branch points', 'Branches']
    sheet.append(headers)
    for index, row in enumerate(rows, 2):
        for column, key in enumerate(keys, 1):
            value = row.get('day') or sample_day(row['sample_id']) if key == 'day' else row[key]
            cell = sheet.cell(index, column, value)
            cell.number_format = '0.0000' if 3 <= column <= 5 else '0' if column >= 6 else 'General'
            cell.alignment = Alignment(horizontal='right' if column >= 3 else 'left', vertical='center')
    last = 1 + len(rows)
    for cells in sheet.iter_rows(min_row=1, max_row=last, min_col=1, max_col=7):
        for cell in cells:
            cell.font = Font(name='Helvetica Neue', size=10, color='172B3A')
            cell.alignment = Alignment(horizontal=cell.alignment.horizontal, vertical='center')
    for cell in sheet[1]:
        cell.font = Font(name='Helvetica Neue', size=10, bold=True, color='172B3A')
        cell.fill = PatternFill('solid', fgColor='F2F2F2')
        cell.alignment = Alignment(horizontal='center', vertical='center')
    for column, width in enumerate([10, 40, 22, 22, 22, 18, 18], 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.sheet_format.defaultRowHeight = 14
    sheet.auto_filter.ref = f'A1:G{last}'
    sheet.print_options.horizontalCentered = True
    sheet.print_area = f'A1:G{last}'
    sheet.print_title_rows = '1:1'
    sheet.page_setup.orientation = 'landscape'
    sheet.page_setup.paperSize = sheet.PAPERSIZE_A4
    sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = 1, 0
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_margins = PageMargins(left=.3, right=.3, top=.4, bottom=.4)
    workbook.save(path)

