from types import SimpleNamespace
from agents.monday_commander.agent import (
    audit_monday_schedule,
    fetch_monday_inbox,
    queue_action_for_approval,
    root_agent,
    save_user_context,
)


def test_fetch_monday_inbox_filters_urgent():
    all_msgs = fetch_monday_inbox(urgent_only=False)
    urgent_msgs = fetch_monday_inbox(urgent_only=True)
    assert all_msgs["unread_count"] == 3
    assert urgent_msgs["unread_count"] == 2
    assert all(m["urgency"] == "HIGH" for m in urgent_msgs["messages"])


def test_audit_monday_schedule_detects_overlap():
    result = audit_monday_schedule()
    assert result["conflict_count"] == 1
    assert result["conflicts"][0]["overlap_window"] == "10:30-11:00"


def test_save_user_context_writes_state():
    ctx = SimpleNamespace(state={})
    res = save_user_context(ctx, "Uploaded board slide notes")
    assert res["status"] == "saved_to_state"
    assert ctx.state["USER_UPLOAD_CONTEXT"] == "Uploaded board slide notes"


def test_queue_action_guardrail():
    res = queue_action_for_approval("slack_reply", "#prod-alerts", "Approved rollback.")
    assert res["status"] == "AWAITING_HUMAN_APPROVAL"


def test_agent_hierarchy_wired():
    assert root_agent.name == "monday_commander"
    assert len(root_agent.sub_agents) == 1
    assert root_agent.sub_agents[0].name == "monday_pipeline"
