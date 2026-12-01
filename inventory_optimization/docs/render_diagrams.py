"""Экспорт учебных схем в SVG и PNG. Для экспорта нужен Pillow."""
from html import escape
from math import atan2, cos, sin
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent


def render(folder, name, nodes, links):
    out = ROOT / folder
    out.mkdir(parents=True, exist_ok=True)
    width, height = 1000, max(y for _, _, y, *_ in nodes) + 70
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('DejaVuSans.ttf', 15) if Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf').exists() else ImageFont.truetype('arial.ttf', 15)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/>']
    ink = '#25354a'

    def poly(points, fill='none'):
        svg.append(f'<polygon points="{" ".join(f"{x},{y}" for x,y in points)}" fill="{fill}" stroke="{ink}"/>')
        draw.polygon(points, fill=None if fill == 'none' else fill, outline=ink)

    def line(points):
        svg.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y in points)}" fill="none" stroke="{ink}"/>')
        draw.line(points, fill=ink, width=1)

    def text(x, y, label):
        svg.append(f'<text x="{x}" y="{y}" dominant-baseline="central" text-anchor="middle" font-family="Arial,sans-serif" font-size="15">{escape(label)}</text>')
        draw.text((x, y), label, font=font, anchor='mm', fill=ink)

    for points, label in links:
        line(points)
        a, b = points[-2:]
        angle = atan2(b[1]-a[1], b[0]-a[0])
        poly([b, (b[0]-8*cos(angle-.45), b[1]-8*sin(angle-.45)),
              (b[0]-8*cos(angle+.45), b[1]-8*sin(angle+.45))], ink)
        if label:
            a, b = points[:2]
            text((a[0]+b[0])/2 + (25 if a[0] == b[0] else 0), (a[1]+b[1])/2 - 11, label)
    for label, x, y, kind in nodes:
        l, r, t, b = x-142, x+142, y-25, y+25
        fill = '#eef5ff'
        if kind in ('end', 'event'):
            if kind == 'event':
                l, r = x-24, x+24
            svg.append(f'<rect x="{l}" y="{t}" width="{r-l}" height="50" rx="25" fill="{fill}" stroke="{ink}"/>')
            draw.rounded_rectangle((l,t,r,b), radius=25, fill=fill, outline=ink)
        elif kind == 'decision':
            poly([(l,y),(x,t),(r,y),(x,b)], fill)
        elif kind == 'io':
            poly([(l+18,t),(r,t),(r-18,b),(l,b)], fill)
        else:
            poly([(l,t),(r,t),(r,b),(l,b)], fill)
            if kind == 'sub':
                line([(l+9,t),(l+9,b)])
                line([(r-9,t),(r-9,b)])
        for i, part in enumerate(label.split('|')):
            text(x, y+(i-(len(label.split('|'))-1)/2)*17, part)
    (out / f'{name}.svg').write_text('\n'.join(svg + ['</svg>']), encoding='utf-8')
    image.save(out / f'{name}.png')


def flow(name, rows, branches=()):
    nodes = [(label, 400, 55+i*94, kind) for i, (label, kind) in enumerate(rows)]
    links = [([(400,a[2]+25),(400,b[2]-25)], 'Да' if a[3] == 'decision' else '')
             for a,b in zip(nodes,nodes[1:])]
    for source, target, label, detail in branches:
        y = nodes[source][2]
        if detail:
            nodes.append((detail, 747, y, 'io'))
            links.append(([(542,y),(605,y)], label))
        else:
            yy = nodes[target][2]
            links.append(([(542,y),(710,y),(710,yy),(542,yy)], label))
    render('diagrams', name, nodes, links)


if __name__ == '__main__':
    flow('main', [('Начало','end'),('Прочитать JSON и параметры','io'),('Вход допустим?','decision'),
                  ('Рассчитать пару: метод и режим','sub'),('Проверить ограничения','process'),
                  ('Все пары готовы?','decision'),('Записать отчёт','io'),('Конец','end')],
         [(2,None,'Нет','Ошибка → выход с кодом 2'),(5,3,'Нет',None)])
    flow('lagrange', [('Начало','end'),('Интервал и сценарии','io'),('Собрать изломы и границы','process'),
                      ('Обработать очередной участок','process'),('Все участки готовы?','decision'),
                      ('Выбрать лучшего кандидата','process'),('Вернуть партию','io'),('Конец','end')],
         [(4,3,'Нет',None)])
    # Ветка разбиения: выход из ромба, затем обратный переход к оценке.
    rows = [('Начало','end'),('Интервал, L, точность, лимит','io'),('Обновить оценки зазора','process'),
            ('Пора завершить?','decision'),('Вернуть партию и статус','io'),('Конец','end')]
    nodes = [(text,400,55+i*94,kind) for i,(text,kind) in enumerate(rows)] + [('Разбить лучший интервал',755,337,'process')]
    render('diagrams','broken',nodes,
           [([(400,a[2]+25),(400,b[2]-25)],'Да' if a[3]=='decision' else '') for a,b in zip(nodes[:6],nodes[1:6])]
           + [([(542,337),(613,337)],'Нет'), ([(755,312),(755,243),(542,243)],'')])
