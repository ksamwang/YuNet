import unittest

import numpy as np

from face_detection import detect_faces


class FakeDetector:
    def __init__(self):
        self.sizes = []

    def setInputSize(self, size):
        self.sizes.append(size)

    def detect(self, image):
        height, width = image.shape[:2]
        if width > 480:
            # First face overlaps the scaled result; second represents a small face.
            rows = [[201, 99, 199, 200] + [0] * 10 + [0.91],
                    [20, 20, 30, 40] + [0] * 10 + [0.93]]
        else:
            rows = [[width * .2, height * .2, width * .2, height * .4]
                    + [width * .25, height * .25] * 5 + [0.96]]
        return 1, np.array(rows, dtype=np.float32)


class MultiScaleTests(unittest.TestCase):
    def test_scales_coordinates_and_merges_duplicate_faces(self):
        detector = FakeDetector()
        faces = detect_faces(detector, np.zeros((500, 1000, 3), dtype=np.uint8))
        self.assertEqual(detector.sizes, [(1000, 500), (480, 240)])
        self.assertEqual(len(faces), 2)
        np.testing.assert_allclose(faces[0][:4], [200, 100, 200, 200], atol=0.001)
        np.testing.assert_allclose(faces[0][4:6], [250, 125], atol=0.001)
        np.testing.assert_allclose(faces[1][:4], [20, 20, 30, 40], atol=0.001)

    def test_small_image_is_processed_once(self):
        detector = FakeDetector()
        detect_faces(detector, np.zeros((200, 300, 3), dtype=np.uint8))
        self.assertEqual(detector.sizes, [(300, 200)])


if __name__ == "__main__":
    unittest.main()
