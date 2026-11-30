"""Unit and fuzz tests for Codec v2 and EditorState."""

import random
import unittest

from typr.codec import (
    CodecError,
    EditorState,
    SPECIAL_TOKENS,
    decode_v1,
    decode_v2,
    parse_v2,
    serialize_v2,
    v1_to_v2,
    v2_to_v1,
)


class TestCodecV2(unittest.TestCase):
    def test_special_tokens_unique(self):
        self.assertEqual(len(SPECIAL_TOKENS), len(set(SPECIAL_TOKENS)))
        self.assertLessEqual(len(SPECIAL_TOKENS), 40)

    def test_basic_roundtrip_and_anchors(self):
        v1 = (
            "Hello wonderful world of typing!<W_1s>"
            "<MOVE_-20><DEL_10>amazing "
            "<MOVE_+20><W_500> Yes, <PASTE>copied \\<tag><END>"
        )
        v2 = v1_to_v2(v1)
        self.assertIn("<AT>", v2)
        self.assertIn("<JUMP_END>", v2)
        self.assertEqual(decode_v2(v2, trim=False), decode_v1(v1, trim=False))
        v1_back = v2_to_v1(v2)
        self.assertEqual(decode_v1(v1_back, trim=False), decode_v1(v1, trim=False))

    def test_move_coalescing_and_cancellation(self):
        v1 = "abcdef<MOVE_-1><MOVE_-1><MOVE_-1><MOVE_+1><MOVE_+1><MOVE_+1>g"
        v2 = v1_to_v2(v1)
        self.assertNotIn("MOVE", v2)
        self.assertEqual(decode_v2(v2, trim=False), "abcdefg")

    def test_escapes_inside_anchor_and_text(self):
        v1 = "prefix a\\<b\\\\c suffix 12345678901234567890<MOVE_-28>X<MOVE_+28>"
        v2 = v1_to_v2(v1)
        self.assertEqual(decode_v2(v2, trim=False), decode_v1(v1, trim=False))
        self.assertEqual(decode_v1(v2_to_v1(v2), trim=False), decode_v1(v1, trim=False))

    def test_invalid_streams_raise(self):
        bad_streams = [
            "<DEL_1>",
            "<DEL>5</>",
            "<MOVE_+1>",
            "<MOVE_->1</>",
            "<SEL>1</>",
            "<FDEL_1>",
            "<PASTE>abc",
            "<END>",
            "<AT>nonexistent</>",
            "<DEL>0</>",
            "<DEL>abc</>",
            "\\q",
            "<UNKNOWN>",
        ]
        for s in bad_streams:
            with self.assertRaises(CodecError, msg=f"should fail: {s!r}"):
                decode_v2(s)

    def test_fuzz_v1_v2_roundtrip(self):
        rng = random.Random(1337)
        alphabet = "abcdef xyz\\<>\n.,!"
        for _ in range(50):
            text = ""
            cursor = 0
            v1_parts: list[str] = []
            for _step in range(80):
                action = rng.choice(["text", "text", "wait", "del", "fdel", "sel", "move", "paste"])
                if action == "text":
                    chunk = "".join(rng.choices(alphabet, k=rng.randint(1, 12)))
                    text = text[:cursor] + chunk + text[cursor:]
                    cursor += len(chunk)
                    v1_parts.append(chunk.replace("\\", "\\\\").replace("<", "\\<"))
                elif action == "wait":
                    v1_parts.append(rng.choice(["<W_500>", "<W_1s>", "<W_2s>", "<W_5s>"]))
                elif action == "del" and cursor > 0:
                    d = rng.randint(1, min(15, cursor))
                    text = text[: cursor - d] + text[cursor:]
                    cursor -= d
                    v1_parts.append(f"<DEL_{d}>")
                elif action == "fdel" and cursor < len(text):
                    d = rng.randint(1, min(10, len(text) - cursor))
                    text = text[:cursor] + text[cursor + d :]
                    v1_parts.append(f"<FDEL_{d}>")
                elif action == "sel" and cursor < len(text):
                    d = rng.randint(1, min(20, len(text) - cursor))
                    text = text[:cursor] + text[cursor + d :]
                    v1_parts.append(f"<SEL_{d}>")
                elif action == "move" and len(text) > 0:
                    target = rng.randint(0, len(text))
                    if target != cursor:
                        v1_parts.append(f"<MOVE_{target - cursor:+d}>")
                        cursor = target
                elif action == "paste":
                    chunk = "".join(rng.choices("hello world!<>\\", k=rng.randint(1, 8)))
                    text = text[:cursor] + chunk + text[cursor:]
                    cursor += len(chunk)
                    esc = chunk.replace("\\", "\\\\").replace("<", "\\<")
                    v1_parts.append(f"<PASTE>{esc}<END>")

            v1 = "".join(v1_parts)
            self.assertEqual(decode_v1(v1, trim=False), text)
            v2 = v1_to_v2(v1)
            self.assertEqual(decode_v2(v2, trim=False), text)
            self.assertEqual(decode_v1(v2_to_v1(v2), trim=False), text)

    def test_editor_state_illegal_tokens(self):
        st = EditorState()
        ill = st.illegal_special_tokens()
        self.assertIn("<DEL_1>", ill)
        self.assertIn("<END>", ill)
        self.assertIn("<JUMP_START>", ill)
        self.assertIn("<JUMP_END>", ill)
        st.apply("TEXT", "hello world")
        ill2 = st.illegal_special_tokens()
        self.assertNotIn("<DEL_1>", ill2)
        self.assertNotIn("<JUMP_START>", ill2)
        self.assertIn("<JUMP_END>", ill2)  # already at end
        self.assertIn("<FDEL_1>", ill2)
        st.apply("PASTE")
        ill3 = st.illegal_special_tokens()
        self.assertNotIn("<END>", ill3)
        self.assertIn("<DEL_1>", ill3)
        self.assertIn("<W_500>", ill3)


if __name__ == "__main__":
    unittest.main()
