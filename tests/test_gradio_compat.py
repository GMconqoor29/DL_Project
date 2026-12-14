"""Check where each supported Gradio API receives appearance options."""

import os
import unittest
from unittest.mock import patch

from app import main


class GradioAppearanceTest(unittest.TestCase):
    def test_blocks_and_launch_options_for_gradio_5_and_6(self):
        class Blocks5:
            def __init__(self, title=None, css=None, theme=None):
                self.title, self.css, self.theme = title, css, theme
                self.queued = False

            def queue(self):
                self.queued = True
                return self

            def launch(self, server_name=None, server_port=None, share=None):
                self.launch_options = locals().copy()

        class Blocks6:
            def __init__(self, title=None, **kwargs):
                self.title, self.blocks_options = title, kwargs
                self.queued = False

            def queue(self):
                self.queued = True
                return self

            def launch(self, server_name=None, server_port=None, share=None,
                       css=None, theme=None):
                self.launch_options = locals().copy()

        for version, blocks_class in ((5, Blocks5), (6, Blocks6)):
            with self.subTest(gradio=version), patch.object(main.gr, "Blocks", blocks_class):
                demo = main._new_blocks("Demo")
                with patch.dict(os.environ, {"GRADIO_SERVER_NAME": "0.0.0.0"}):
                    main.launch_demo(demo)

                self.assertEqual(demo.title, "Demo")
                self.assertTrue(demo.queued)
                self.assertEqual(demo.launch_options["server_name"], "0.0.0.0")
                self.assertEqual(demo.launch_options["server_port"], 7860)
                self.assertIs(demo.launch_options["share"], False)
                if version == 5:
                    self.assertEqual(demo.css, main.CSS)
                    self.assertIsInstance(demo.theme, main.gr.themes.Soft)
                    self.assertNotIn("css", demo.launch_options)
                    self.assertNotIn("theme", demo.launch_options)
                else:
                    self.assertEqual(demo.blocks_options, {})
                    self.assertEqual(demo.launch_options["css"], main.CSS)
                    self.assertIsInstance(demo.launch_options["theme"], main.gr.themes.Soft)


if __name__ == "__main__":
    unittest.main()
