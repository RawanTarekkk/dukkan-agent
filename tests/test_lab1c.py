"""Lab 1c: support agent tools and confirmation (scripted model, no keys)."""

from google.genai import types

from dukkan.testing import ScriptedLlm, call, run_turns, text


def _tool_responses(events, name):
    out = []
    for ev in events:
        for p in (ev.content.parts if ev.content else []) or []:
            if p.function_response and p.function_response.name == name:
                out.append(p.function_response.response)
    return out


async def test_support_agent_answers_from_tool():
    from dukkan_support.agent import root_agent

    root_agent.model = ScriptedLlm(
        replies=[call("get_order_status", order_id="DK-10482"), text("Your order is out for delivery.")],
        requests=[],
    )
    events, _, _ = await run_turns(root_agent, ["Where is DK-10482?"])
    resp = _tool_responses(events, "get_order_status")[0]
    assert resp["status"] == "out_for_delivery"
    assert "customer_id" not in resp


async def test_unknown_order_returns_error_not_exception():
    from dukkan_support.agent import root_agent

    root_agent.model = ScriptedLlm(
        replies=[call("get_order_status", order_id="DK-1O482"), text("I couldn't find that order.")], requests=[]
    )
    events, _, _ = await run_turns(root_agent, ["fein DK 1O482?"])
    assert "error" in _tool_responses(events, "get_order_status")[0]


async def test_ticket_waits_for_confirmation(ticket_dir):
    from dukkan_support.agent import root_agent

    root_agent.model = ScriptedLlm(
        replies=[
            call("create_ticket", summary="Customer asks to cancel DK-10533", priority="normal", order_id="DK-10533"),
            text("Please confirm the ticket."),
            text("Your ticket has been created."),
        ],
        requests=[],
    )
    events, sid, service = await run_turns(root_agent, ["Cancel order DK-10533 now"])
    assert list(ticket_dir.glob("T-*.json")) == []  # nothing written before confirmation

    req = next(
        p.function_call
        for ev in events
        for p in (ev.content.parts if ev.content else []) or []
        if p.function_call and p.function_call.name == "adk_request_confirmation"
    )
    from google.adk.runners import Runner

    runner = Runner(app_name="test", agent=root_agent, session_service=service)
    approve = types.Content(
        role="user",
        parts=[types.Part(function_response=types.FunctionResponse(
            id=req.id, name="adk_request_confirmation", response={"confirmed": True}))],
    )
    async for _ in runner.run_async(user_id="u1", session_id=sid, new_message=approve):
        pass
    assert len(list(ticket_dir.glob("T-*.json"))) == 1
