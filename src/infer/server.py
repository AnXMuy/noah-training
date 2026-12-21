import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from src.dataloader.prompts import USER_PROMPT, ASSISTANT_PROMPT, render_duplex_prompt
from src.infer.session import Generator, Session


def create_app(
    model: Generator,
    budget: int,
    listen_prompt: str = USER_PROMPT,
    talk_prompt: str = ASSISTANT_PROMPT,
) -> FastAPI:
    app = FastAPI()
    active = asyncio.Lock()

    @app.get("/identities")
    async def identities() -> dict[str, str]:
        return {"listen_prompt": listen_prompt, "talk_prompt": talk_prompt}

    @app.websocket("/session")
    async def conversation(socket: WebSocket) -> None:
        origin = socket.headers.get("origin")
        if origin and urlsplit(origin).netloc != socket.headers.get("host"):
            await socket.close()
            return
        await socket.accept()
        if active.locked():
            await socket.close(code=1013, reason="Another session is active.")
            return
        async with active:
            try:
                session_listen = socket.query_params.get("listen_prompt", listen_prompt)
                session_talk = socket.query_params.get("talk_prompt", talk_prompt)
                session = Session(model, budget, session_listen, session_talk)
                await socket.send_json({"ready": True})
                while True:
                    listen = await socket.receive_text()
                    await socket.send_json({"started": True})
                    loop = asyncio.get_running_loop()
                    generation_events: asyncio.Queue[tuple[str, str | int]] = (
                        asyncio.Queue()
                    )

                    def report_partial(text: str) -> None:
                        asyncio.run_coroutine_threadsafe(
                            generation_events.put(("partial", text)), loop
                        ).result()

                    def report_generation_start(prefix_tokens: int) -> None:
                        asyncio.run_coroutine_threadsafe(
                            generation_events.put(("generating", prefix_tokens)),
                            loop,
                        ).result()

                    generation = asyncio.create_task(
                        asyncio.to_thread(
                            session.step,
                            listen,
                            report_partial,
                            report_generation_start,
                        )
                    )
                    event = asyncio.create_task(generation_events.get())
                    while True:
                        completed, _ = await asyncio.wait(
                            (generation, event),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if event in completed:
                            event_type, event_value = event.result()
                            await socket.send_json({event_type: event_value})
                            event = asyncio.create_task(generation_events.get())
                        else:
                            event.cancel()
                            await asyncio.gather(event, return_exceptions=True)
                            while not generation_events.empty():
                                event_type, event_value = generation_events.get_nowait()
                                await socket.send_json({event_type: event_value})
                            await socket.send_json({"slice": asdict(await generation)})
                            break
            except WebSocketDisconnect:
                return
            except ValueError as error:
                await socket.close(code=1008, reason=str(error)[:100])

    app.mount(
        "/",
        StaticFiles(directory=Path(__file__).with_name("web"), html=True),
        name="demo",
    )
    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start the local full-duplex text demo."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--base-model", type=Path, default=Path("checkpoints/qwen4_35b_a3b_modified")
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--listen-prompt", default=USER_PROMPT, help="Input speaker identity."
    )
    parser.add_argument(
        "--talk-prompt", default=ASSISTANT_PROMPT, help="Model output identity."
    )
    args = parser.parse_args()
    if not args.model.is_dir() or not 0 < args.max_new_tokens < args.max_tokens:
        parser.error(
            "Supply a local checkpoint directory and a generation budget smaller than the context."
        )
    render_duplex_prompt(args.listen_prompt, args.talk_prompt)
    # Note (Codex): Defer ms-swift model imports so CLI help needs no model runtime.
    from src.infer.model import DuplexModel

    with TemporaryDirectory(prefix="duplex-infer-") as temporary:
        model = DuplexModel(
            args.model,
            args.base_model,
            Path(temporary) / "merged_model",
            args.max_tokens,
        )
        uvicorn.run(
            create_app(
                model, args.max_new_tokens, args.listen_prompt, args.talk_prompt
            ),
            host="127.0.0.1",
            port=args.port,
            ws_max_size=16384,
        )


if __name__ == "__main__":
    main()
