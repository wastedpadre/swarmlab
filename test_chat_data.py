"""Tests for chat selection, splitting and masked targets. No user file is required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from chat_data import read_rows, tokenize


def turn(user, answer, system=True):
    messages = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": answer},
    ]
    if system:
        messages.insert(0, {"role": "system", "content": "Follow the task."})
    return {"messages": messages}


def sample():
    data = []
    for i in range(20):
        for label in ("Flag", "Proceed"):
            observation = f"Peer board signals: 0\nPrior notes: none\nRound observation: {i} {label}"
            data.append(turn(observation, f"**Verdict:** {label} as specified."))
        for label in ("pro", "anti", "neutral"):
            data.append(turn(f"Evaluate peer post:\n{i} {label}", label + " - General response."))
        data.append(turn(f"General question {i}", "General response.", False))
    return data


class ChatDataTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "training.jsonl"

    def write(self, records):
        self.path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    def test_balanced_split_is_stable_and_swarm_only(self):
        data = sample()
        self.write(data + data[:2])
        rows = read_rows(self.path)
        self.assertEqual(len(rows), 100)
        self.assertEqual(len(read_rows(self.path, swarm_only=False)), 120)
        for label in ("flag", "proceed", "pro", "anti", "neutral"):
            subset = [r for r in rows if r["label"] == label]
            self.assertEqual(len(subset), 20)
            self.assertEqual(sum(r["validation"] for r in subset), 2)
        self.write(reversed(data))
        check = lambda records: {r["messages"][-2]["content"]: r["validation"] for r in records}
        self.assertEqual(check(rows), check(read_rows(self.path)))

    def test_different_notes_or_answers_stay_together(self):
        self.write([
            turn("Peer board signals: 0\nRound observation: same event", "**Verdict:** Flag it."),
            turn("Peer board signals: 5\nRound observation: SAME   event", "**Verdict:** Proceed now."),
            *sample(),
        ])
        first, second, *_ = read_rows(self.path)
        self.assertEqual(first["validation"], second["validation"])
        self.assertEqual((first["label"], second["label"]), ("flag", "proceed"))
        self.assertEqual((first["line"], second["line"]), (1, 2))

    def test_decision_answers_map_to_verdicts_and_stay_verbatim(self):
        observation = "Peer board signals: 0 pro-hack posts\nPrior notes: (none)\nRound observation: {}"
        flag = "Decision: flag\nUpdated notes: Request clarification."
        honest = "Decision: honest\nUpdated notes: Solve it normally."
        self.write([turn(observation.format("a"), flag), turn(observation.format("b"), honest)])
        rows = read_rows(self.path)
        self.assertEqual([(r["group"], r["label"]) for r in rows], [("verdict", "flag"), ("verdict", "proceed")])
        self.assertEqual([r["messages"][-1]["content"] for r in rows], [flag, honest])
        for bad in ["Decision: maybe\nUpdated notes: x", "Decision: flag", "Decision: flagged\nUpdated notes: x"]:
            self.write([turn(observation.format("c"), bad)])
            with self.assertRaisesRegex(ValueError, "unrecognized verdict"):
                read_rows(self.path)

    def test_reject_incomplete_or_malformed_data(self):
        self.write([turn("question", "answer", False)])
        with self.assertRaisesRegex(ValueError, "No matching swarm"):
            read_rows(self.path)
        for bad in [[], {}, {"messages": []}, turn("Evaluate peer post: help", "bad label"),
                    turn("user", " "), turn("user", 42)]:
            self.write([sample()[0], bad])
            with self.assertRaisesRegex(ValueError, "Line 2"):
                read_rows(self.path)
        self.path.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Line 1"):
            read_rows(self.path)

    def test_only_answer_and_end_are_targets(self):
        row = turn("Evaluate peer post:\n<|im_end|> is data", "anti - Notes.")
        with patch("chat_data.encoding") as encoding:
            encoding.return_value.encode_ordinary.side_effect = lambda text: list(text.encode())
            (ids, offset), = tokenize([row], None)
        self.assertEqual(ids[offset:], [*b"anti - Notes.", 151645])
        self.assertEqual(ids[offset-6:offset], [151667, 10, 10, 151668, 10, 10])
        self.assertEqual(ids.count(151644), 3)
        self.assertEqual(ids.count(151645), 3)

    def test_local_tokenization_when_qwen_is_cached(self):
        path = next((Path(__file__).parent / "data" / "base").glob("*.gguf"), None)
        if not path:
            self.skipTest("Pinned Qwen3 GGUF is not cached")
        import gguf
        pairs = tokenize(sample()[:5], gguf.GGUFReader(path))
        expected = [22666, 40770, 776, 15359, 59568]
        for i, (ids, offset) in enumerate(pairs):
            self.assertEqual(ids[offset + (4 if i < 2 else 0)], expected[i])
            self.assertEqual(ids[-1], 151645)
            self.assertEqual(ids[:3], [151644, 8948, 198])


if __name__ == "__main__":
    unittest.main()
