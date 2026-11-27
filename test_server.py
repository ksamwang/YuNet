import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from server import app


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        ok, data = cv2.imencode(".png", np.zeros((200, 300, 3), dtype=np.uint8))
        assert ok
        cls.blank = data.tobytes()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_blank_and_invalid_images(self):
        response = self.client.post("/detect", files={"file": ("blank.png", self.blank, "image/png")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"image_width": 300, "image_height": 200, "faces": []})
        self.assertEqual(self.client.post("/detect", files={"file": ("bad.jpg", b"bad", "image/jpeg")}).status_code, 400)
        self.assertEqual(self.client.post("/detect").status_code, 422)

    def test_documentation_and_schema(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("免费人脸检测", home.text)
        self.assertIn('href="./openapi"', home.text)
        self.assertIn('src="./assets/demo-portrait.jpg"', home.text)
        self.assertEqual(self.client.get("/assets/demo-portrait.jpg").status_code, 200)
        self.assertIn('href="mailto:ethanwanglv@outlook.com"', home.text)
        self.assertIn('src="./assets/wechat-support.png"', home.text)
        self.assertEqual(self.client.get("/assets/wechat-support.png").status_code, 200)
        page = self.client.get("/openapi")
        self.assertEqual(page.status_code, 200)
        self.assertIn("/openapi.json", page.text)
        self.assertIn("/static/swagger-ui/swagger-ui-bundle.js", page.text)
        self.assertNotIn("cdn.jsdelivr.net", page.text)
        self.assertEqual(self.client.get("/static/swagger-ui/swagger-ui-bundle.js").status_code, 200)
        self.assertEqual(self.client.get("/static/swagger-ui/swagger-ui.css").status_code, 200)
        self.assertEqual(self.client.get("/docs", follow_redirects=False).headers["location"], "/openapi")
        spec = self.client.get("/openapi.json").json()
        self.assertIn("/detect", spec["paths"])
        self.assertIn("/health", spec["paths"])
        self.assertIn("multipart/form-data", spec["paths"]["/detect"]["post"]["requestBody"]["content"])
        self.assertTrue({"200", "400", "413", "422"} <= set(spec["paths"]["/detect"]["post"]["responses"]))
        self.assertIn("width", spec["components"]["schemas"]["Face"]["properties"])

    def test_upload_limit(self):
        response = self.client.post("/detect", files={"file": ("large.bin", b"x" * (10 * 1024 * 1024 + 1))})
        self.assertEqual(response.status_code, 413)

    def test_homepage_example_matches_detection(self):
        image = self.client.get("/assets/demo-portrait.jpg")
        response = self.client.post("/detect", files={"file": ("example.jpg", image.content, "image/jpeg")})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual((result["image_width"], result["image_height"]), (1200, 1800))
        self.assertEqual(len(result["faces"]), 1)
        face = result["faces"][0]
        for key, expected in {"x": 347, "y": 445, "width": 486, "height": 656}.items():
            self.assertAlmostEqual(face[key], expected, delta=30)
        self.assertAlmostEqual(face["confidence"], 0.9424, delta=0.03)

    def test_score_parameter_is_applied_per_request(self):
        class Detector:
            def __init__(self):
                self.thresholds = []

            def setScoreThreshold(self, value):
                self.thresholds.append(value)

            def setInputSize(self, size):
                pass

            def detect(self, image):
                return 1, None

        detector = Detector()
        files = {"file": ("blank.png", self.blank, "image/png")}
        with patch("server.detector", detector):
            self.assertEqual(self.client.post("/detect", files=files).status_code, 200)
            self.assertEqual(self.client.post("/detect?score=0.9", files=files).status_code, 200)
            self.assertEqual(self.client.post("/detect?score=1.1", files=files).status_code, 422)
            self.assertEqual(self.client.post("/detect?score=-0.1", files=files).status_code, 422)
        self.assertEqual(detector.thresholds, [0.8, 0.9])

    def test_concurrent_different_sizes(self):
        def request(size):
            w, h = size
            _, image = cv2.imencode(".png", np.zeros((h, w, 3), dtype=np.uint8))
            return self.client.post("/detect", files={"file": ("blank.png", image.tobytes())}).json()
        sizes = [(120, 200), (300, 100)] * 5
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(request, sizes))
        self.assertEqual([(r["image_width"], r["image_height"]) for r in results], sizes)
        self.assertTrue(all(not r["faces"] for r in results))

    def test_local_sample_if_available(self):
        sample = Path(__file__).parent / "samples" / "lena.jpg"
        if not sample.exists():
            self.skipTest("local sample is not included in the repository")
        response = self.client.post("/detect", files={"file": ("lena.jpg", sample.read_bytes())})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertGreaterEqual(len(result["faces"]), 1)
        for face in result["faces"]:
            self.assertGreater(face["width"], 0)
            self.assertGreater(face["height"], 0)
            self.assertLessEqual(face["x"] + face["width"], result["image_width"])
            self.assertLessEqual(face["y"] + face["height"], result["image_height"])


if __name__ == "__main__":
    unittest.main()
