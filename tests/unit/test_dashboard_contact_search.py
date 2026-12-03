"""Contact search resolves a name only inside the authenticated owner scope."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.schemas.rag import ChatRequest, RetrievalConfig
from app.services.dashboard_service import scope_contact_question


async def test_contact_name_scopes_conversation_without_changing_owner():
    repo=SimpleNamespace(contact_conversations=AsyncMock(return_value=[
        ("Cinara", "123@s.whatsapp.net"),
    ]))
    request=ChatRequest(question="Cinara ilə söhbətim nə olub?")
    result=await scope_contact_question(repo,"tenant","owner",request)
    assert result.conversation_id=="123@s.whatsapp.net"
    assert result.question==request.question
    repo.contact_conversations.assert_awaited_once_with("tenant","owner")


async def test_ambiguous_name_does_not_pick_a_conversation():
    repo=SimpleNamespace(contact_conversations=AsyncMock(return_value=[
        ("Cinara", "123@s.whatsapp.net"), ("Cinara", "456@s.whatsapp.net"),
    ]))
    request=ChatRequest(question="Cinara ilə söhbətim nə olub?")
    assert (await scope_contact_question(repo,"tenant","owner",request)).conversation_id is None


async def test_existing_conversation_filter_is_preserved():
    repo=SimpleNamespace(contact_conversations=AsyncMock())
    request=ChatRequest(question="Cinara nə deyib?", retrieval=RetrievalConfig(conversation_id="explicit"))
    assert await scope_contact_question(repo,"tenant","owner",request)==request
    repo.contact_conversations.assert_not_awaited()
