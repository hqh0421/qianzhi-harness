"""Run a synthetic A2A round trip without any external model or service.

Install: pip install '.[a2a]'
Run: python examples/a2a_loopback.py
Server is loopback only. The demonstration token is randomly generated and
never printed or reused. This is not a production deployment configuration.
"""

import asyncio
import secrets
import socket
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from a2a.types import a2a_pb2 as proto

from qianzhi_harness import AIMessage, ChatModelBase, run_react
from qianzhi_harness.a2a import A2AClient, A2ADurableTaskStore, A2APeer, create_local_a2a_app


class LocalSyntheticModel(ChatModelBase):
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return AIMessage(content=f"Local synthetic response: {messages[-1].content}")


async def runner(principal: str, text: str) -> str:
    # Host callback receives a verified principal, not a model-supplied identity.
    # Each invocation has its own state.
    result = await run_react(
        model=LocalSyntheticModel(), prompt=text, thread_id=f"{principal}-{uuid.uuid4()}", max_steps=3
    )
    return result["messages"][-1].content


async def main():
    token = secrets.token_urlsafe(24)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        endpoint = f"http://127.0.0.1:{port}/a2a"
        app = create_local_a2a_app(
            endpoint=endpoint, name="example", version="1", skill_id="text",
            runner=runner, bearer_principals={token: "demo"},
        )
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=port, proxy_headers=False, access_log=False,
            lifespan="off", log_level="warning",
        ))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if serving.done():
                        await serving
                        raise RuntimeError("Local server exited")
                    await asyncio.sleep(0.01)
            peer = A2APeer(endpoint, "example", "1", "text", token, allow_loopback_http=True)
            secret = secrets.token_bytes(32)
            with TemporaryDirectory(prefix="qianzhi-a2a-demo-") as directory:
                path = Path(directory) / "receipts.db"
                async with A2AClient(peer, task_store=A2ADurableTaskStore(path, "demo", secret)) as client:
                    result = await client.send_text("hello")
                    if not isinstance(result, proto.Task):
                        raise TypeError("Expected a task")
                # The server is still running. Open a new client without resending.
                async with A2AClient(peer, task_store=A2ADurableTaskStore(path, "demo", secret)) as restored:
                    task = await restored.get_task(result.id)
                    assert task.status.state == proto.TaskState.TASK_STATE_COMPLETED
                    print(task.artifacts[0].parts[0].text)
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=5)


if __name__ == "__main__":
    asyncio.run(main())
