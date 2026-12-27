# Сторонние компоненты

- **MeshLib / meshlib-core 3.1.4.297** — нативная обработка сеток, многопоточный CPU-код и CUDA bindings.
  [Репозиторий и условия](https://github.com/MeshInspector/MeshLib). Это source-available продукт; получение
  бинарников через pip не даёт дополнительных коммерческих прав. Для коммерческого распространения проверьте
  условия MeshInspector отдельно.
- **NumPy 2.2.4** — передача больших массивов между Blender и worker.
  [Лицензия BSD-3-Clause](https://numpy.org/doc/stable/license.html).
- **SciPy 1.16.3** — нативные разреженные графы согласования ориентации.
  [Лицензия BSD-3-Clause](https://github.com/scipy/scipy/blob/v1.16.3/LICENSE.txt).
- **libigl 2.6.3 и модуль CGAL** — точные пересечения треугольников и построение наружной
  поверхности. Автономная программа `surface_solver.py` обменивается с рабочим процессом массивами NPY.
  Исходный код программы и уведомления MPL-2.0 и GPL-3.0 входят в ZIP.
  [Исходники привязок](https://github.com/libigl/libigl-python-bindings) · [Исходники libigl](https://github.com/libigl/libigl) · [Условия CGAL](https://www.cgal.org/license.html).
- **Manifold 3.5.5** — объединение замкнутых тел рельефа с отслеживанием исходных граней.
  [Исходники и лицензия Apache-2.0](https://github.com/elalish/manifold).
- **Blender 5.3 / Python 3.13** — хост, UI, сцена и отображение результата.
  Blender распространяется по GPL; Python — по Python Software Foundation License.
- **3D Print Toolbox 1.5.0** послужил образцом для применения операции Blender Fill Holes.
  Скрипт `blender_caps.py` вызывает штатную операцию BMesh на копии выделенных контуров.
  [Исходники 3D Print Toolbox и лицензия GPL-3.0-or-later](https://projects.blender.org/extensions/print3d_toolbox).

Release ZIP включает бинарные пакеты MeshLib, NumPy, SciPy, Manifold и модуля libigl/CGAL для конкретной платформы. При распространении
сборок необходимо сохранять уведомления и соблюдать условия всех поставляемых компонентов.
