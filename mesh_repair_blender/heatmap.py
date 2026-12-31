"""Persistent per-vertex distances and reversible Solid viewport colouring."""
import numpy as np

DISTANCE = "MeshRepair deviation (mm)"
COLOR = "MeshRepair deviation colors"
_VIEW = None


def available(obj):
    return bool(obj and obj.type == "MESH" and DISTANCE in obj.data.attributes and COLOR in obj.data.color_attributes)


def active(obj=None):
    return _VIEW is not None and (obj is None or _VIEW["object"] == obj)


def colors(distances, quality):
    # Linear RGB: blue -> cyan -> green (tolerance) -> yellow -> red (2*tolerance).
    palette = np.array([[.015, .08, .8], [0, .7, 1], [.03, .8, .06], [1, .75, 0], [.95, .015, .005]])
    t = np.clip(np.asarray(distances) / (2 * quality), 0, 1)
    rgba = np.ones((len(t), 4), dtype=np.float32)
    for channel in range(3):
        rgba[:, channel] = np.interp(t, np.linspace(0, 1, 5), palette[:, channel])
    return rgba


def attach(obj, values, quality, *, regions=(), mm_per_unit=1.):
    values = np.asarray(values, dtype=np.float32)
    if len(values) != len(obj.data.vertices) or not np.isfinite(values).all():
        raise ValueError("Геометрия результата изменилась. Выполните ремонт заново.")
    for name in (DISTANCE, COLOR):
        existing = obj.data.attributes.get(name)
        if existing:
            obj.data.attributes.remove(existing)
    attribute = obj.data.attributes.new(DISTANCE, "FLOAT", "POINT")
    attribute.data.foreach_set("value", values)
    attribute = obj.data.color_attributes.new(name=COLOR, type="FLOAT_COLOR", domain="POINT")
    rgba = colors(values, quality)
    # A bridge can violate q in the middle of an edge with both endpoints
    # exactly on the reference. Keep the numeric distance channel untouched.
    for region in regions:
        if region["distance_mm"] <= quality:
            continue
        position = np.asarray(region["point_mm"])/mm_per_unit
        found, _, _, face = obj.closest_point_on_mesh(tuple(position))
        if found and 0 <= face < len(obj.data.polygons):
            rgba[list(obj.data.polygons[face].vertices)] = (1., 0., .65, 1.)
    attribute.data.foreach_set("color", rgba.ravel())
    obj["mesh_repair_map_quality_mm"] = quality
    obj["mesh_repair_map_max_mm"] = float(values.max())
    obj.data.update()


def hide():
    global _VIEW
    if _VIEW is None:
        return
    if previewing():
        import bpy
        bpy.types.SpaceView3D.draw_handler_remove(_VIEW["handler"], 'WINDOW')
        _VIEW = None
        return
    for space, settings in _VIEW["spaces"]:
        try:
            for key, value in settings.items():
                setattr(space.shading, key, value)
        except ReferenceError:
            pass
    try:
        obj = _VIEW["object"]
        previous = obj.data.color_attributes.get(_VIEW["color"])
        if previous:
            obj.data.color_attributes.active_color = previous
    except ReferenceError:
        pass
    _VIEW = None


def show(context, obj):
    global _VIEW
    hide()
    if not available(obj):
        raise ValueError("У объекта нет карты отклонений.")
    previous = obj.data.color_attributes.active_color
    state = {"object": obj, "color": previous.name if previous else "", "spaces": []}
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                shading = space.shading
                settings = {key: getattr(shading, key) for key in ("type", "color_type", "light", "show_shadows", "show_cavity")}
                state["spaces"].append((space, settings))
                shading.type, shading.color_type, shading.light = "SOLID", "VERTEX", "FLAT"
                shading.show_shadows = shading.show_cavity = False
                area.tag_redraw()
    obj.data.color_attributes.active_color = obj.data.color_attributes.get(COLOR)
    _VIEW = state


def previewing():
    return _VIEW is not None and 'handler' in _VIEW


def preview(context, job, values):
    """Draw a review candidate without linking it into the scene or touching source data."""
    global _VIEW
    import bpy
    import gpu
    from gpu_extras.batch import batch_for_shader
    hide()
    if bpy.app.background:
        raise ValueError("Для просмотра карты нужен 3D-вид.")
    vertices = np.load(job['vertices'], allow_pickle=False)/job['mm_per_unit']
    faces = np.load(job['faces'], allow_pickle=False)
    if len(values) != len(vertices) or not np.isfinite(values).all():
        raise ValueError("Не удалось сопоставить отклонения и вершины.")
    rgba = colors(values, job['quality_mm'])
    shader = gpu.shader.from_builtin('SMOOTH_COLOR')
    batch = batch_for_shader(shader, 'TRIS', {'pos': vertices, 'color': rgba}, indices=faces)
    points = [r['point_mm'] for r in job.get('regions', ()) if r.get('distance_mm', 0) > job['quality_mm']]
    markers = None
    if points:
        xyz = np.asarray(points, np.float32)/job['mm_per_unit']
        markers = batch_for_shader(shader, 'POINTS', {'pos': xyz, 'color': [(1., 0., .65, 1.)]*len(xyz)})
    scene_uid = context.scene.session_uid

    def draw():
        if bpy.context.scene.session_uid != scene_uid:
            return
        old_depth, old_mask = gpu.state.depth_test_get(), gpu.state.depth_mask_get()
        try:
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(True)
            shader.bind()
            batch.draw(shader)
            if markers:
                gpu.state.depth_test_set('NONE')
                gpu.state.point_size_set(6.)
                markers.draw(shader)
        finally:
            if markers:
                gpu.state.point_size_set(1.)
            gpu.state.depth_mask_set(old_mask)
            gpu.state.depth_test_set(old_depth)

    handler = bpy.types.SpaceView3D.draw_handler_add(draw, (), 'WINDOW', 'POST_VIEW')
    _VIEW = dict(handler=handler, object=None)
