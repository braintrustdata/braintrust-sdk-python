import multiprocessing
import os
import threading
import unittest
import warnings

import pytest

from .util import LazyValue, mask_api_key, merge_dicts_with_paths, slugify


class TestLazyValue(unittest.TestCase):
    def test_evaluates_exactly_once(self):
        call_count = 0

        def compute_value():
            nonlocal call_count
            call_count += 1
            return "test"

        lazy = LazyValue(compute_value, use_mutex=True)

        self.assertEqual(call_count, 0)
        self.assertFalse(lazy.has_succeeded)

        # First access should compute
        value1 = lazy.get()
        self.assertEqual(value1, "test")
        self.assertEqual(call_count, 1)
        self.assertTrue(lazy.has_succeeded)

        # Second access should use cached value
        value2 = lazy.get()
        self.assertEqual(value2, "test")
        self.assertEqual(call_count, 1)
        self.assertTrue(lazy.has_succeeded)

    def test_has_succeeded_only_set_after_success(self):
        def failing_compute():
            raise ValueError("test error")

        lazy = LazyValue(failing_compute, use_mutex=True)

        self.assertFalse(lazy.has_succeeded)
        self.assertIsNone(lazy.value)

        with self.assertRaises(ValueError) as ctx:
            lazy.get()

        self.assertEqual(str(ctx.exception), "test error")
        self.assertFalse(lazy.has_succeeded)
        self.assertIsNone(lazy.value)

    def test_thread_safety(self):
        import threading
        import time

        # This will be used to track if multiple threads try to compute simultaneously
        computing = threading.Event()

        def compute_value():
            # If computing is already set when we enter, another thread
            # is also trying to compute - this should never happen
            if computing.is_set():
                raise RuntimeError("Concurrent computation detected!")

            computing.set()
            try:
                # Sleep briefly to increase chance of race conditions
                time.sleep(0.1)
                return "test result"
            finally:
                computing.clear()

        lazy = LazyValue(compute_value, use_mutex=True)

        # Launch multiple threads that all try to get() simultaneously
        threads: list[threading.Thread] = []
        results: list[str] = []
        errors: list[Exception] = []

        def worker():
            try:
                results.append(lazy.get())
            except Exception as e:
                errors.append(e)

        for _ in range(10):
            t = threading.Thread(target=worker)
            threads.append(t)
            t.start()

        # Wait for all threads to complete
        for t in threads:
            t.join()

        # Verify no errors occurred
        self.assertEqual(errors, [])

        # Verify all threads got the same result
        self.assertEqual(len(results), 10)
        self.assertTrue(all(r == "test result" for r in results))

        # Verify the computation is marked succeeded.
        self.assertTrue(lazy.has_succeeded)


if __name__ == "__main__":
    unittest.main()


def test_get_sync():
    call_count = 0

    def compute_value():
        nonlocal call_count
        call_count += 1
        return "test"

    lazy = LazyValue(compute_value, use_mutex=True)

    # Before resolution
    is_resolved, value = lazy.get_sync()
    assert is_resolved is False
    assert value is None
    assert call_count == 0  # Should not call the function

    # Resolve with get()
    result = lazy.get()
    assert result == "test"
    assert call_count == 1

    # After resolution
    is_resolved, value = lazy.get_sync()
    assert is_resolved is True
    assert value == "test"
    assert call_count == 1  # Should not call the function again


def test_get_sync_error():
    def failing_compute():
        raise ValueError("test error")

    lazy = LazyValue(failing_compute, use_mutex=True)

    # Before attempting to resolve
    is_resolved, value = lazy.get_sync()
    assert is_resolved is False
    assert value is None

    # Try to resolve with get() (which should fail)
    with pytest.raises(ValueError, match="test error"):
        lazy.get()

    # get_sync() should still return unresolved after failed resolution
    is_resolved, value = lazy.get_sync()
    assert is_resolved is False
    assert value is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_lazy_value_computes_after_fork():
    parent_pid = os.getpid()
    computing = threading.Event()
    release = threading.Event()

    def compute_value():
        if os.getpid() == parent_pid:
            computing.set()
            release.wait(20)
        return os.getpid()

    def get_in_child():
        assert lazy.get() == os.getpid()

    lazy = LazyValue(compute_value, use_mutex=True)
    parent_get = threading.Thread(target=lazy.get, daemon=True)
    child = multiprocessing.get_context("fork").Process(target=get_in_child)
    try:
        # Fork while another parent thread holds the mutex.
        parent_get.start()
        assert computing.wait(5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            child.start()
        child.join(timeout=8)
        assert child.exitcode == 0, "child hung or failed to compute the value"
        release.set()
        parent_get.join(5)
        assert lazy.get() == parent_pid
    finally:
        release.set()
        if child.is_alive():
            child.kill()
        if child.pid is not None:
            child.join()
        child.close()


def test_mask_api_key():
    assert mask_api_key("1234567890") == "12******90"
    assert mask_api_key("12345") == "12*45"
    for i in ["", "1", "12", "123", "1234"]:
        assert mask_api_key(i) == "*" * len(i)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("my_eval-my_eval-sandbox", "my-eval-my-eval-sandbox"),
        ("  --Q&A: don't stop!--  ", "q-a-don-t-stop"),
        ("1,000 rows", "1000-rows"),
        ("Café naïve résumé", "cafe-naive-resume"),
        ("Straße Łódź Ærøskøbing Œuvre", "strasse-lodz-aeroskobing-oeuvre"),
        ("ﬁle ２０２６", "file-2026"),
        ("emoji 🚀 test", "emoji-test"),
        ("Привет 测试", ""),
        ("R&amp;D", "r-d"),
        ("Jos&#233; &#x41;", "jose-a"),
        ("don&#39;t", "dont"),
    ],
)
def test_slugify(text, expected):
    assert slugify(text) == expected


class TestTagsSetUnionMerge:
    def test_tags_arrays_are_merged_as_sets_by_default(self):
        a = {"tags": ["a", "b"]}
        b = {"tags": ["b", "c"]}
        merge_dicts_with_paths(a, b, (), set())
        assert set(a["tags"]) == {"a", "b", "c"}

    def test_tags_merge_deduplicates_values(self):
        a = {"tags": ["a", "b", "c"]}
        b = {"tags": ["a", "b", "c", "d"]}
        merge_dicts_with_paths(a, b, (), set())
        assert set(a["tags"]) == {"a", "b", "c", "d"}

    def test_tags_merge_works_when_merge_into_has_no_tags(self):
        a = {"other": "data"}
        b = {"tags": ["a", "b"]}
        merge_dicts_with_paths(a, b, (), set())
        assert set(a["tags"]) == {"a", "b"}

    def test_tags_merge_works_when_merge_from_has_no_tags(self):
        a = {"tags": ["a", "b"]}
        b = {"other": "data"}
        merge_dicts_with_paths(a, b, (), set())
        assert set(a["tags"]) == {"a", "b"}

    def test_tags_are_replaced_when_included_in_merge_paths(self):
        a = {"tags": ["a", "b"]}
        b = {"tags": ["c", "d"]}
        merge_dicts_with_paths(a, b, (), {("tags",)})
        assert a["tags"] == ["c", "d"]

    def test_empty_tags_array_clears_tags_when_in_merge_paths(self):
        a = {"tags": ["a", "b"]}
        b = {"tags": []}
        merge_dicts_with_paths(a, b, (), {("tags",)})
        assert a["tags"] == []

    def test_none_tags_replaces_tags(self):
        a = {"tags": ["a", "b"]}
        b = {"tags": None}
        merge_dicts_with_paths(a, b, (), set())
        assert a["tags"] is None

    def test_set_union_only_applies_to_top_level_tags_field(self):
        a = {"metadata": {"tags": ["a", "b"]}}
        b = {"metadata": {"tags": ["c", "d"]}}
        merge_dicts_with_paths(a, b, (), set())
        assert a["metadata"]["tags"] == ["c", "d"]
