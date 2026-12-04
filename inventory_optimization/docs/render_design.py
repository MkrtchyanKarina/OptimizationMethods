"""Исходные данные диаграмм ПрИС и экспорт их изображений."""
from render_diagrams import render

FOLDER = 'design/diagrams'


def vertical(name, items, labels):
    nodes = [(text, 500, 60+i*107, kind) for i, (text, kind) in enumerate(items)]
    render(FOLDER, name, nodes, [([(500,a[2]+25),(500,b[2]-25)], label)
                                for a,b,label in zip(nodes,nodes[1:],labels)])


def idef(name, steps, mechanism, output, context=False):
    centers = [500] if context else [180,500,820]
    nodes = [(step,x,195,'process') for x,step in zip(centers, steps)]
    links = []
    for x in centers:
        links.extend([([(x,95),(x,170)], 'Правила'), ([(x,295),(x,220)], mechanism)])
    if context:
        links += [([(70,195),(358,195)], 'Складские данные'), ([(642,195),(965,195)], output)]
    else:
        links += [([(x+142,195),(y-142,195)], '') for x,y in zip(centers,centers[1:])]
        links += [([(10,195),(38,195)], ''), ([(962,195),(990,195)], '')]
    render(FOLDER,name,nodes + [('Вход слева, выход справа',500,365,'io')],links)


idef('01-as-is-context',['A0 Подобрать складской план'], 'Кладовщик', 'Таблица плана', True)
idef('02-as-is-detail',['A1 Собрать исходные числа','A2 Сравнить планы вручную','A3 Оформить решение'], 'Кладовщик','')
idef('03-to-be-context',['A0 Рассчитать складской план'], 'Кладовщик + CLI', 'JSON-отчёт', True)
idef('04-to-be-detail',['A1 Проверить исходный JSON','A2 Рассчитать варианты','A3 Проверить и оформить отчёт'], 'CLI Python','')
vertical('05-context', [('Кладовщик [пользователь]','process'),('Складской решатель [система]','process'),('Исходные данные и отчёты [ФС]','io')], ['Команда CLI','JSON / файловый ввод-вывод'])
vertical('06-containers', [('Пользователь [терминал]','process'),('Решатель [процесс Python]','process'),('Локальные файлы [UTF-8]','io')], ['Аргументы argv','Чтение и запись JSON'])
vertical('07-components', [('CLI [cli.main]','process'),('Оркестратор [cli.solve]','process'),('Методы [methods.METHODS]','process'),('Модель [model.Problem]','process')], ['План запуска / Python','Вызов по ключу / Python','cost и weights / Python'])
vertical('08-classes', [('Сценарий JSON|rate, lead, prob','process'),('Problem|capacity, min_order, scenarios','process'),('Запись runs[]|order, reserve, gap, status','process')], ['1..100 → 1: from_json','1 → 0..4: solve'])
vertical('09-deployment', [('ПК кладовщика [узел]','process'),('Python 3.10+ [среда исполнения]','process'),('app.src.cli [артефакт]','process'),('example.json / result.json [артефакты]','io')], ['размещает','выполняет','локальная ФС'])
vertical('10-sequence', [('1. Пользователь → CLI: аргументы','process'),('2. CLI → ФС: прочитать UTF-8','io'),('3. CLI → Problem: from_json','process'),('4. CLI → solve → METHODS: расчёт','sub'),('5. solve → Problem: check, cost','process'),('6. CLI → ФС: сохранить runs','io')], ['затем','данные','модель','план','отчёт'])
vertical('11-states', [('Ожидание запуска','end'),('Валидация','process'),('Вычисление','process'),('Экспорт','process'),('Готово','end')], ['команда','вход принят','планы проверены','файл записан'])
