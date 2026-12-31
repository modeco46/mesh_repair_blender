"""Short escaped report. The complete diagnostic trail remains available in JSON."""
from html import escape


def report_html(report):
    before = report.get('before') or report.get('info')
    if not before:
        return '<p>Нажмите «Проверить» или «Исправить выбранное».</p>'
    lines = []

    def section(text):
        lines.append('<h3>'+escape(text)+'</h3>')

    def line(text):
        lines.append('<p>'+escape(text)+'</p>')

    def fmt(value):
        return '—' if value is None else f'{value:.6g}'.replace('.', ',')

    after = report.get('after') or {}
    verdict = report.get('verdict', {})
    check = report.get('operation') == 'check'
    section('Что сделано')
    if check:
        line(f"Проверена исходная сетка. Граней {before['triangles']:,}.")
    elif report.get('error'):
        line(str(report['error']))
    elif after:
        line(f"Граней {before['triangles']:,} → {after['triangles']:,}. "
             f"Тел {before.get('components', '—')} → {after.get('components', '—')}.")
        if report.get('requires_confirmation'):
            line('Вариант ожидает вашего решения.')
        elif report.get('confirmed_by_user'):
            line('Вариант принят вручную.')
        if report.get('plane_repair', {}).get('accepted') or report.get('algorithm') == 'projected_relief':
            line('Тыл рельефа закрыт плоскостью.')
        if report.get('voxel_passes'):
            line('Поверхность перестроена вокселями.')
        if report.get('attribute_transfer'):
            transfer = report['attribute_transfer']
            line(f"Атрибуты скопированы на {transfer['exact']} граней, спроецированы на {transfer['projected']}.")
    else:
        line(report.get('algorithm_reason') or 'Готового результата пока нет.')
    protected = report.get('cavities')
    if protected:
        line(f"В исходной сетке найдено {protected['found']}.")
        if after and 'preserved' in protected:
            line(f"В исправленной сетке сохранено {protected['preserved']}.")
    section('Что проверено')
    data = after or before
    line(f"Открытых контуров {fmt(data.get('boundary_loops'))}. "
         f"Пересекающихся граней {fmt(data.get('self_intersecting_faces'))}.")
    if report.get('output_intersections', {}).get('accepted'):
        line('Итоговая сетка прошла независимую проверку пересечений.')
    if verdict.get('class'):
        line('Класс '+verdict['class']+'. '+('Верхняя граница доказана.' if verdict.get('bound_valid')
             else 'Указаны измеренные значения.' if verdict.get('max_mm') is not None else 'Измерение неполное.'))
    section('Где отклонение')
    if check:
        hint = report.get('tolerance_advice') or {}
        if hint.get('surface_mm'):
            line(f"Ориентир по детализации {fmt(hint['surface_mm'])} мм.")
        line('До ремонта отклонение результата не измеряется.')
    else:
        q = report.get('tolerance', {}).get('q')
        line(f"Допуск {fmt(q)} мм. Максимум {fmt(verdict.get('max_mm'))} мм.")
        for hit in report.get('regions', [])[:5]:
            if 'point_mm' in hit:
                line('XYZ в мм  '+' / '.join(map(fmt, hit['point_mm']))+' · '+fmt(hit.get('distance_mm'))+' мм.')
    for warning in report.get('warnings', [])[:3]:
        line(str(warning))
    return ''.join(lines)
