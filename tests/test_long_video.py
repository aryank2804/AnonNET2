import unittest

from pipeline.long_video import is_long, padded_length, windows


class WindowTests(unittest.TestCase):
    def test_routing(self):
        for n in (1, 80, 81, 82, 154, 155):
            self.assertEqual(is_long(None, n), n > 81)

    def test_boundaries(self):
        for n, sizes in [(82, [81, 9]), (83, [81, 13]), (154, [81, 81]),
                         (155, [81, 81, 9]), (227, [81, 81, 81])]:
            self.assertEqual([padded_length(len(f)) for f, _ in windows(range(n))], sizes)

    def test_source_context_and_discard(self):
        for n in range(82, 501):
            output = []
            for index, (frames, drop) in enumerate(windows(iter(range(n)))):
                start = index * 73
                self.assertEqual(frames, list(range(start, min(start + 81, n))))
                self.assertEqual(drop, 8 if index else 0)
                size = padded_length(len(frames))
                self.assertTrue(len(frames) <= size <= 81 and size % 4 == 1)
                output.extend(frames[drop:])
            self.assertEqual(output, list(range(n)))


if __name__ == "__main__":
    unittest.main()
