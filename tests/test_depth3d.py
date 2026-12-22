import os
import tempfile
import unittest

import numpy as np

from depth3d import (
    depth_to_mesh,
    depth_to_points,
    normalize_depth,
    point_cloud_stats,
    write_obj,
    write_ply,
)


def read_ply(path):
    with open(path, "rb") as handle:
        data = handle.read()
    marker = b"end_header\n"
    split = data.index(marker) + len(marker)
    header = data[:split].decode("ascii")
    count = int([line for line in header.splitlines() if line.startswith("element vertex")][0].split()[-1])
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    records = np.frombuffer(data[split:], dtype=dtype)
    assert len(records) == count
    return header, records


class NormalizeDepthTests(unittest.TestCase):
    def test_scales_to_zero_one(self):
        out = normalize_depth([[2.0, 4.0], [6.0, 10.0]])
        np.testing.assert_allclose(out, [[0.0, 0.25], [0.5, 1.0]], atol=1e-6)
        self.assertEqual(out.dtype, np.float32)

    def test_constant_map_becomes_zeros(self):
        out = normalize_depth(np.full((3, 3), 5.0))
        np.testing.assert_allclose(out, np.zeros((3, 3)))

    def test_nan_is_handled(self):
        out = normalize_depth([[np.nan, 1.0], [3.0, 5.0]])
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertEqual(float(out[0, 0]), 0.0)
        self.assertEqual(float(out[1, 1]), 1.0)


class PointCloudTests(unittest.TestCase):
    def test_center_pixel_projects_to_the_optical_axis(self):
        depth = np.ones((3, 3), dtype=np.float32)
        rgb = np.zeros((3, 3, 3), dtype=np.uint8)
        rgb[..., 0] = 255

        points, colors = depth_to_points(depth, rgb, fov_deg=60.0, scene_depth=2.0)

        self.assertEqual(points.shape, (9, 3))
        self.assertEqual(colors.shape, (9, 3))
        np.testing.assert_allclose(points[4], [0.0, 0.0, 2.0], atol=1e-6)
        np.testing.assert_allclose(colors[4], [1.0, 0.0, 0.0], atol=1e-6)

        fx = 1.5 / np.tan(np.deg2rad(30.0))
        np.testing.assert_allclose(points[0], [(-1.0) * 2.0 / fx, 2.0 / fx, 2.0], atol=1e-5)

    def test_closer_pixels_have_bigger_depth_and_spread(self):
        depth = np.array([[0.2, 0.2], [1.0, 1.0]], dtype=np.float32)
        rgb = np.zeros((2, 2, 3), dtype=np.float32)
        points, _ = depth_to_points(depth, rgb)
        # index 0 is the top-left pixel (depth 0.2), index 2 the bottom-left (depth 1.0)
        self.assertAlmostEqual(float(points[0, 2]), 0.4, places=5)
        self.assertAlmostEqual(float(points[2, 2]), 2.0, places=5)
        self.assertGreater(abs(float(points[2, 1])), abs(float(points[0, 1])))

    def test_wider_fov_spreads_points_more(self):
        depth = np.ones((3, 3), dtype=np.float32)
        rgb = np.zeros((3, 3, 3), dtype=np.uint8)
        narrow, _ = depth_to_points(depth, rgb, fov_deg=30.0)
        wide, _ = depth_to_points(depth, rgb, fov_deg=100.0)
        self.assertGreater(abs(float(wide[0, 0])), abs(float(narrow[0, 0])))

    def test_invalid_inputs_raise(self):
        depth = np.ones((3, 3), dtype=np.float32)
        rgb = np.zeros((3, 3, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            depth_to_points(np.ones(3), rgb)
        with self.assertRaises(ValueError):
            depth_to_points(depth, np.zeros((2, 2, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            depth_to_points(depth, rgb, fov_deg=0)
        with self.assertRaises(ValueError):
            depth_to_points(depth, np.zeros((3, 3), dtype=np.uint8))

    def test_point_cloud_stats(self):
        points = np.array([[0.0, 1.0, -2.0], [3.0, 2.0, 2.0]], dtype=np.float32)
        stats = point_cloud_stats(points)
        self.assertEqual(stats["points"], 2)
        self.assertEqual(stats["min"], [0.0, 1.0, -2.0])
        self.assertEqual(stats["max"], [3.0, 2.0, 2.0])
        self.assertEqual(stats["size"], [3.0, 1.0, 4.0])
        with self.assertRaises(ValueError):
            point_cloud_stats(np.zeros((0, 3)))


class PlyTests(unittest.TestCase):
    def test_write_and_read_back(self):
        points = np.array([[0.0, 0.0, 1.0], [0.5, -0.25, 2.5]], dtype=np.float32)
        colors = np.array([[1.0, 0.0, 0.5], [0.0, 0.25, 1.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cloud.ply")
            count = write_ply(path, points, colors)
            self.assertEqual(count, 2)

            header, records = read_ply(path)

        self.assertIn("format binary_little_endian 1.0", header)
        self.assertIn("element vertex 2", header)
        np.testing.assert_allclose(records["x"], points[:, 0], atol=1e-6)
        np.testing.assert_allclose(records["y"], points[:, 1], atol=1e-6)
        np.testing.assert_allclose(records["z"], points[:, 2], atol=1e-6)
        np.testing.assert_array_equal(records["red"], [255, 0])
        np.testing.assert_array_equal(records["green"], [0, 64])
        np.testing.assert_array_equal(records["blue"], [128, 255])

    def test_uint8_colors_are_accepted(self):
        points = np.zeros((1, 3), dtype=np.float32)
        colors = np.array([[255, 128, 0]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.ply")
            write_ply(path, points, colors)
            _, records = read_ply(path)
        np.testing.assert_array_equal(records["red"], [255])
        np.testing.assert_array_equal(records["green"], [128])
        np.testing.assert_array_equal(records["blue"], [0])

    def test_invalid_inputs_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.ply")
            with self.assertRaises(ValueError):
                write_ply(path, np.zeros((2, 2)), np.zeros((2, 3)))
            with self.assertRaises(ValueError):
                write_ply(path, np.zeros((2, 3)), np.zeros((3, 3)))


class MeshTests(unittest.TestCase):
    def test_flat_plane_produces_expected_grid(self):
        depth = np.ones((5, 5), dtype=np.float32)
        rgb = np.zeros((5, 5, 3), dtype=np.uint8)

        vertices, colors, faces = depth_to_mesh(depth, rgb, step=1, max_jump=0.05)

        self.assertEqual(vertices.shape, (25, 3))
        self.assertEqual(colors.shape, (25, 3))
        self.assertEqual(faces.shape, (32, 3))  # 4 x 4 quads, two triangles each
        self.assertGreaterEqual(int(faces.min()), 0)
        self.assertLess(int(faces.max()), 25)

    def test_step_subsamples_the_grid(self):
        depth = np.ones((5, 5), dtype=np.float32)
        rgb = np.zeros((5, 5, 3), dtype=np.uint8)
        vertices, _, faces = depth_to_mesh(depth, rgb, step=2)
        self.assertEqual(vertices.shape, (9, 3))  # rows/cols 0, 2, 4
        self.assertEqual(faces.shape, (8, 3))

    def test_depth_jumps_remove_crossing_quads(self):
        depth = np.full((5, 5), 0.1, dtype=np.float32)
        depth[:, 2:] = 0.9
        rgb = np.zeros((5, 5, 3), dtype=np.uint8)

        _, _, faces = depth_to_mesh(depth, rgb, step=1, max_jump=0.05)
        # 4 rows x 1 column-boundary quad are culled: 16 - 4 = 12 quads -> 24 tris
        self.assertEqual(faces.shape, (24, 3))

        _, _, all_faces = depth_to_mesh(depth, rgb, step=1, max_jump=1.0)
        self.assertEqual(all_faces.shape, (32, 3))

    def test_mismatched_shapes_and_bad_step_raise(self):
        depth = np.ones((3, 3), dtype=np.float32)
        rgb = np.zeros((3, 3, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            depth_to_mesh(depth, np.zeros((2, 2, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            depth_to_mesh(depth, rgb, step=0)

    def test_write_obj_round_trip(self):
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        colors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tri.obj")
            count = write_obj(path, vertices, colors, faces)
            with open(path, encoding="ascii") as handle:
                lines = handle.read().splitlines()

        self.assertEqual(count, 1)
        vertex_lines = [line for line in lines if line.startswith("v ")]
        face_lines = [line for line in lines if line.startswith("f ")]
        self.assertEqual(len(vertex_lines), 3)
        self.assertEqual(len(face_lines), 1)
        self.assertEqual(len(vertex_lines[0].split()), 7)  # x y z r g b -> "v" + 6
        self.assertEqual(face_lines[0], "f 1 2 3")

    def test_write_obj_rejects_bad_faces(self):
        vertices = np.zeros((3, 3), dtype=np.float32)
        colors = np.zeros((3, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.obj")
            with self.assertRaises(ValueError):
                write_obj(path, vertices, colors, np.array([[0, 1, 3]]))
            with self.assertRaises(ValueError):
                write_obj(path, vertices, colors, np.array([[0, 1, -1]]))
            with self.assertRaises(ValueError):
                write_obj(path, vertices, colors, np.array([[0, 1]]))
            with self.assertRaises(ValueError):
                write_obj(path, vertices, np.zeros((2, 3)), np.array([[0, 1, 2]]))


if __name__ == "__main__":
    unittest.main()
