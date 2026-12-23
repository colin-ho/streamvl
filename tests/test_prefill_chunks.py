import unittest
from unittest.mock import Mock
from scripts.prefill_chunks import append_group_batch, chunks


class PrefillChunks(unittest.TestCase):
    def test_questions(self):
        session = Mock(newest=-1)
        session.state.length = 0
        session.stamp.side_effect = str
        sizes = []
        for stop in (30, 50, 50, 90):
            for indices in chunks(session.newest + 1, stop, 16):
                append_group_batch(session, indices, list(indices))
                sizes.append(len(indices))
                session.state.length += len(indices)
            self.assertEqual(session.newest, stop-1)
        self.assertEqual(sizes, [16, 14, 16, 4, 16, 16, 8])
        self.assertEqual(session.memory_start, 0)
        calls = session._append.call_args_list
        self.assertEqual([s for c in calls for s in c.args[0]], list(map(str, range(90))))
        self.assertEqual([x for c in calls for x in c.args[1]], list(range(90)))

    def test_invalid(self):
        for bounds in ((0, 4, 0), (2, 1, 2), (-1, 2, 1)):
            with self.assertRaises(ValueError):
                list(chunks(*bounds))
        for indices, features in [(range(1,3), [1,2]), (range(2), [1]), (range(0), [])]:
            with self.assertRaises(ValueError):
                append_group_batch(Mock(newest=-1), indices, features)

    def test_offline_defaults_and_legacy_rows(self):
        from scripts.prefill_chunks import check_size, offline_size
        self.assertEqual(offline_size(), 4)
        self.assertEqual(offline_size(accuracy_only=False), 1)
        self.assertEqual(offline_size(1), 1)
        self.assertEqual(check_size({}), 1)
        self.assertEqual(check_size({"chunk_size": 4}), 4)
        with self.assertRaises(ValueError):
            offline_size(4, accuracy_only=False)
        with self.assertRaises(ValueError):
            check_size({}, 4)
        with self.assertRaises(ValueError):
            check_size({"chunk_size": 1, "prefill_groups": 4})
