
import open3d as o3d
import numpy as np
from pathlib import Path

path = Path("outputs/standalone_adaptive_rgb.ply")

pcd = o3d.io.read_point_cloud(str(path))

# Remove normals temporarily
pcd.normals = o3d.utility.Vector3dVector()

# Force all points to red
pcd.paint_uniform_color([1.0, 0.0, 0.0])

print("Points:", len(pcd.points))
print("Has colors:", pcd.has_colors())
print("Has normals:", pcd.has_normals())

# Verify that the colors were actually changed
print("Colors after painting:")
print(np.asarray(pcd.colors)[:10])

# Use Open3D's simpler visualization function
visualizer = o3d.visualization.Visualizer()

visualizer.create_window(
    window_name="Red Point Cloud Test",
    width=1280,
    height=800
)

visualizer.add_geometry(pcd)

render_option = visualizer.get_render_option()
render_option.point_size = 5.0
render_option.background_color = [1.0, 1.0, 1.0]

# Explicitly select RGB colors
render_option.point_color_option = (
    o3d.visualization.PointColorOption.Color
)

try:
    visualizer.run()
finally:
    visualizer.destroy_window()