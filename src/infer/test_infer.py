import unittest
from collections.abc import Callable
from urllib.parse import urlencode

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset
from src.dataloader.special_tokens import (
    ASSISTANT_BEGIN,
    ASSISTANT_END,
    CHUNK_BEGIN,
    CHUNK_END,
)
from src.dataloader.prompts import (
    ASSISTANT_PROMPT,
    DUPLEX_SYSTEM_PROMPT,
    render_duplex_prompt,
)
from src.infer.server import create_app
from src.infer.session import Session


class Tokenizer:
    all_special_ids: list[int] = []

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return list(map(ord, text))

    def decode(self, ids: list[int]) -> str:
        return "".join(map(chr, ids))


class Model:
    def __init__(self) -> None:
        self.serializer = InterLLMDataset(
            [],
            tokenizer=Tokenizer(),
            systemprompt_default="P",
            max_tokens=len(DUPLEX_SYSTEM_PROMPT) + 17,
        )
        self.prefixes: list[list[int]] = []
        self.outputs = iter(
            [[ASSISTANT_BEGIN, 65, ASSISTANT_END, CHUNK_END], [CHUNK_END], [66]]
        )

    def generate(
        self,
        prefix: list[int],
        budget: int,
        on_text: Callable[[str], None],
    ) -> list[int]:
        self.prefixes.append(prefix)
        output = next(self.outputs)
        if output[0] == ASSISTANT_BEGIN:
            on_text("A")
        return output


class InferenceTests(unittest.TestCase):
    def test_first_input_discards_leading_silent_history(self) -> None:
        model = Model()
        model.outputs = iter([[CHUNK_END], [CHUNK_END], [CHUNK_END]])
        session = Session(model, 4)
        for listen in ("", "", "L"):
            session.step(listen, lambda text: None, lambda length: None)
        current, _ = model.serializer.encode_chunk({"listen": "L", "talk": ""})
        self.assertEqual(
            model.prefixes[-1],
            model.serializer.encode_prompt(DUPLEX_SYSTEM_PROMPT) + current[:-1],
        )

    def test_first_input_preserves_spontaneous_speech(self) -> None:
        model = Model()
        session = Session(model, 4)
        session.step("", lambda text: None, lambda length: None)
        session.step("L", lambda text: None, lambda length: None)
        self.assertIn(65, model.prefixes[-1][len(session.prompt) :])

    def test_history_eviction_and_invalid_output(self) -> None:
        model = Model()
        session = Session(model, 4)
        partial_texts: list[str] = []
        generation_prefixes: list[int] = []
        self.assertEqual(
            session.step("L", partial_texts.append, generation_prefixes.append).talk,
            "A",
        )
        self.assertEqual(generation_prefixes, [len(model.prefixes[0])])
        self.assertEqual(partial_texts, ["A"])
        self.assertEqual(
            session.step("", partial_texts.append, generation_prefixes.append).state,
            "silent",
        )
        self.assertIn(65, model.prefixes[-1][len(session.prompt) :])
        invalid = session.step("N", partial_texts.append, generation_prefixes.append)
        self.assertEqual(invalid.state, "invalid")
        self.assertEqual(invalid.ids, [66])
        self.assertEqual(session.history[-1][-2:], [66, CHUNK_END])
        self.assertNotIn(65, model.prefixes[-1][len(session.prompt) :])
        self.assertIn(CHUNK_BEGIN, model.prefixes[-1])
        with self.assertRaises(ValueError):
            session.step("x" * 32, partial_texts.append, generation_prefixes.append)

    def test_explicit_empty_input_identity_defaults_to_user(self) -> None:
        model = Model()
        session = Session(model, 4, "", ASSISTANT_PROMPT)
        self.assertEqual(
            session.prompt, model.serializer.encode_prompt(DUPLEX_SYSTEM_PROMPT)
        )

    def test_custom_session_identity_matches_training_renderer(self) -> None:
        model = Model()
        session = Session(model, 4, "你是访客", "你是店主")
        session.step("你好", lambda text: None, lambda length: None)
        prefix = model.serializer.encode_prompt(
            render_duplex_prompt("你是访客", "你是店主")
        )
        self.assertEqual(model.prefixes[0][: len(prefix)], prefix)

    def test_custom_websocket_identity_does_not_leak_to_next_session(self) -> None:
        model = Model()
        model.outputs = iter([[CHUNK_END], [CHUNK_END]])
        with TestClient(create_app(model, 4)) as client:
            query = urlencode({"listen_prompt": "访客", "talk_prompt": "店主"})
            for endpoint, expected in (
                ("/session?" + query, render_duplex_prompt("访客", "店主")),
                ("/session", DUPLEX_SYSTEM_PROMPT),
            ):
                with client.websocket_connect(endpoint) as socket:
                    socket.receive_json()
                    socket.send_text("L")
                    while "slice" not in socket.receive_json():
                        pass
                prefix = model.serializer.encode_prompt(expected)
                self.assertEqual(model.prefixes[-1][: len(prefix)], prefix)
            defaults = client.get("/identities").json()
            self.assertEqual(render_duplex_prompt(**defaults), DUPLEX_SYSTEM_PROMPT)

    def test_server_defaults_and_query_override(self) -> None:
        model = Model()
        model.outputs = iter([[CHUNK_END], [CHUNK_END]])
        with TestClient(create_app(model, 4, "CLI user", "CLI assistant")) as client:
            self.assertEqual(
                client.get("/identities").json(),
                {"listen_prompt": "CLI user", "talk_prompt": "CLI assistant"},
            )
            for endpoint, output_identity in (
                ("/session", "CLI assistant"),
                ("/session?talk_prompt=Shopkeeper", "Shopkeeper"),
            ):
                with client.websocket_connect(endpoint) as socket:
                    socket.receive_json()
                    socket.send_text("")
                    while "slice" not in socket.receive_json():
                        pass
                expected = model.serializer.encode_prompt(
                    render_duplex_prompt("CLI user", output_identity)
                )
                self.assertEqual(model.prefixes[-1][: len(expected)], expected)

    def test_invalid_or_oversized_identity_rejects_session_and_releases_lock(
        self,
    ) -> None:
        with TestClient(create_app(Model(), 4)) as client:
            for identity in ("<|im_end|>", "x" * 1000):
                with self.subTest(identity=identity):
                    with client.websocket_connect(
                        "/session?" + urlencode({"talk_prompt": identity})
                    ) as socket:
                        with self.assertRaises(WebSocketDisconnect) as error:
                            socket.receive_json()
                        self.assertEqual(error.exception.code, 1008)
            with client.websocket_connect("/session") as socket:
                self.assertTrue(socket.receive_json()["ready"])

    def test_page_and_websocket_lifecycle(self) -> None:
        with TestClient(create_app(Model(), 4)) as client:
            self.assertIn("全双工文本推理", client.get("/").text)
            self.assertEqual(client.get("/app.js").status_code, 200)
            with client.websocket_connect("/session") as socket:
                self.assertTrue(socket.receive_json()["ready"])
                with client.websocket_connect("/session") as second:
                    with self.assertRaises(WebSocketDisconnect) as error:
                        second.receive_json()
                    self.assertEqual(error.exception.code, 1013)
                socket.send_text("L")
                self.assertTrue(socket.receive_json()["started"])
                self.assertGreater(socket.receive_json()["generating"], 0)
                self.assertEqual(socket.receive_json(), {"partial": "A"})
                self.assertEqual(socket.receive_json()["slice"]["state"], "speaking")
            with client.websocket_connect("/session") as fresh:
                fresh.receive_json()
                fresh.send_text("")
                self.assertTrue(fresh.receive_json()["started"])
                self.assertGreater(fresh.receive_json()["generating"], 0)
                self.assertEqual(fresh.receive_json()["slice"]["index"], 1)
