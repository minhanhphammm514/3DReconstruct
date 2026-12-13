import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


# Spherical Harmonics DC normalization constant used by 3D Gaussian Splatting
SH_C0 = 0.28209479177387814


def convert_ply(input_path: Path, output_path: Path):
    print(f"Reading: {input_path}")

    ply = PlyData.read(str(input_path))
    vertex = ply["vertex"].data

    property_names = vertex.dtype.names

    # Check required position properties
    for name in ("x", "y", "z"):
        if name not in property_names:
            raise ValueError(f"Missing required property: {name}")

    # Check Gaussian Splatting DC color properties
    dc_names = ("f_dc_0", "f_dc_1", "f_dc_2")

    if not all(name in property_names for name in dc_names):
        raise ValueError(
            "PLY does not contain f_dc_0, f_dc_1, f_dc_2. "
            "Cannot decode Gaussian Splatting DC colors."
        )

    # Extract positions
    xyz = np.column_stack([
        vertex["x"],
        vertex["y"],
        vertex["z"],
    ]).astype(np.float32)

    # Convert SH DC coefficients to RGB
    f_dc = np.column_stack([
        vertex["f_dc_0"],
        vertex["f_dc_1"],
        vertex["f_dc_2"],
    ]).astype(np.float32)

    rgb = 0.5 + SH_C0 * f_dc
    rgb = np.clip(rgb, 0.0, 1.0)

    # Convert [0, 1] floating-point RGB to [0, 255] uint8
    rgb_uint8 = np.rint(rgb * 255).astype(np.uint8)

    # Build a standard RGB point-cloud PLY
    output_dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
    ]

    # Preserve normals if available
    has_normals = all(
        name in property_names for name in ("nx", "ny", "nz")
    )

    if has_normals:
        output_dtype.extend([
            ("nx", "f4"),
            ("ny", "f4"),
            ("nz", "f4"),
        ])

    output_dtype.extend([
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ])

    output_data = np.empty(len(vertex), dtype=output_dtype)

    output_data["x"] = xyz[:, 0]
    output_data["y"] = xyz[:, 1]
    output_data["z"] = xyz[:, 2]

    if has_normals:
        output_data["nx"] = vertex["nx"]
        output_data["ny"] = vertex["ny"]
        output_data["nz"] = vertex["nz"]

    output_data["red"] = rgb_uint8[:, 0]
    output_data["green"] = rgb_uint8[:, 1]
    output_data["blue"] = rgb_uint8[:, 2]

    # Write binary PLY
    output_vertex = PlyElement.describe(output_data, "vertex")
    output_ply = PlyData([output_vertex], text=False)
    output_ply.write(str(output_path))

    print(f"Converted {len(vertex):,} points.")
    print(f"Output: {output_path}")
    print("Properties: x, y, z, red, green, blue")

    if has_normals:
        print("Normals: preserved")


def main():
    parser = argparse.ArgumentParser(
        description="Convert a Gaussian Splatting PLY into an RGB point-cloud PLY."
    )

    parser.add_argument("input", type=Path, help="Input Gaussian PLY")
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output RGB PLY path",
    )

    args = parser.parse_args()

    output_path = args.output or args.input.with_name(
        args.input.stem + "_rgb.ply"
    )

    convert_ply(args.input, output_path)


if __name__ == "__main__":
    main()
