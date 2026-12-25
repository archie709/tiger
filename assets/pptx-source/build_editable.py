"""Rebuild the companion SVG using native, editable PowerPoint objects."""
import math
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
SCALE = 9525
prs = Presentation()
prs.slide_width, prs.slide_height = Emu(1540*SCALE), Emu(900*SCALE)
slide = prs.slides.add_slide(prs.slide_layouts[6])

def unit(v): return Emu(round(float(v)*SCALE))
def color(v):
    v = v.lstrip('#')
    if v == 'white': v = 'ffffff'
    if len(v) == 3: v = ''.join(c*2 for c in v)
    return RGBColor.from_string(v.upper())

def paint(shape, fill, stroke='none', width=1.3):
    shape._element.spPr.append(OxmlElement('a:effectLst'))
    if fill == 'none': shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = color(fill)
    if stroke == 'none': shape.line.fill.background()
    else:
        shape.line.color.rgb = color(stroke)
        shape.line.width = unit(width)

def poly(points, fill='none', stroke='#657789', width=1.7, closed=False):
    builder = slide.shapes.build_freeform(points[0][0], points[0][1], scale=SCALE)
    builder.add_line_segments(points[1:], close=closed)
    shape = builder.convert_to_shape()
    paint(shape, fill, stroke, width)
    return shape

def points(d):
    tokens = re.findall(r'[MHV]|-?\d+(?:\.\d+)?', d)
    result, i, x, y = [], 0, 0, 0
    while i < len(tokens):
        cmd = tokens[i]
        i += 1
        if cmd == 'M': x, y = float(tokens[i]), float(tokens[i+1]); i += 2
        elif cmd == 'H': x = float(tokens[i]); i += 1
        elif cmd == 'V': y = float(tokens[i]); i += 1
        result.append((x, y))
    return result

root = ET.parse(ROOT/'mini-tiger-information-flow.svg').getroot()
for index, node in enumerate(root):
    kind = node.tag.rsplit('}', 1)[-1]
    a = node.attrib
    if kind == 'rect':
        x, y, w, h = (float(a.get(k, 0)) for k in ('x', 'y', 'width', 'height'))
        radius = float(a.get('rx', 0))
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, unit(x), unit(y), unit(w), unit(h))
        if radius: shape.adjustments[0] = radius/min(w, h)
        paint(shape, a.get('fill', '#fff'), a.get('stroke', 'none'), float(a.get('stroke-width', 0)))
        shape.name = f'Panel or token {index}'
    elif kind == 'text':
        cls = a.get('class', 'small')
        size = {'small':16, 'label':19, 'heading':22}[cls]
        bold = cls != 'small'
        value = re.sub(r'\s+', ' ', node.text or '')
        font = ImageFont.truetype('/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf' if bold else '/usr/share/fonts/Arial.ttf', size*10)
        width = font.getlength(value)/10 + 10
        x, y = float(a['x']), float(a['y'])
        anchor = a.get('text-anchor', 'start')
        if anchor == 'middle': x -= width/2
        elif anchor == 'end': x -= width
        shape = slide.shapes.add_textbox(unit(x), unit(y-size*0.91), unit(width), unit(size*1.5))
        shape.name = value
        tf = shape.text_frame
        tf.clear()
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.TOP
        p = tf.paragraphs[0]
        p.alignment = {'start':PP_ALIGN.LEFT, 'middle':PP_ALIGN.CENTER, 'end':PP_ALIGN.RIGHT}[anchor]
        p.space_before = p.space_after = Pt(0)
        run = p.add_run()
        run.text = value
        run.font.name, run.font.size, run.font.bold = 'Arial', Pt(size*0.75), bold
        run.font.color.rgb = color('#657789' if cls == 'small' else '#293b4b')
        # Disable Office character-spacing adjustments and automatic text resizing.
        run._r.get_or_add_rPr().set('kern', '0')
        tf._txBody.bodyPr.append(OxmlElement('a:noAutofit'))
    elif kind == 'path':
        pts = points(a['d'])
        lookup = a.get('class') == 'lookup'
        shape = poly(pts, stroke='#7b9b94' if lookup else '#657789')
        shape.name = 'Lookup dependency' if lookup else 'Data-flow line'
        if lookup:
            ln = shape.line._get_or_add_ln()
            dash = OxmlElement('a:custDash')
            ds = OxmlElement('a:ds')
            ds.set('d', str(round(6/1.7*100000)))
            ds.set('sp', str(round(5/1.7*100000)))
            dash.append(ds)
            ln.append(dash)
        x,y = pts[-1]
        px,py = pts[-2]
        length = math.hypot(x-px,y-py)
        dx,dy = (x-px)/length,(y-py)/length
        def at(u,v): return (x+dx*u-dy*v, y+dy*u+dx*v)
        arrow = poly([at(-10.4125,-5.95),at(1.4875,0),at(-10.4125,5.95)], '#657789', 'none', closed=True)
        arrow.name = 'Editable arrowhead'

prs.core_properties.title = 'Mini TIGER information flow — editable native objects'
prs.core_properties.subject = 'Faithful reconstruction of mini-tiger-information-flow.svg'
prs.save(ROOT/'mini-tiger-information-flow-editable.pptx')
print(f'Saved {len(slide.shapes)} editable shapes; no embedded images.')
