import os
from google.adk.agents import Agent, ParallelAgent, SequentialAgent
from google.adk.models import Gemini
from google.adk.tools.tool_context import ToolContext
from google.genai import types

_RETRY = types.HttpRetryOptions(
    attempts=2,
    initial_delay=1.0,
    max_delay=3.0,
    exp_base=2.0,
    jitter=1.0,
    http_status_codes=[429, 500, 503, 504],
)

def make_model(model_name: str) -> Gemini:
    return Gemini(model=model_name, retry_options=_RETRY)

MODEL = make_model(os.getenv("MODEL", "gemini-3.8-flash"))
WORKER_MODEL = make_model(os.getenv("WORKER_MODEL", "gemini-3.5-flash-lite"))

# --- 1. TOOLS ("Read Everything" + Deterministic Conflict Check + Guardrail) ---

def fetch_monday_inbox(urgent_only: bool = False) -> dict:
    """Fetches unread Monday morning Slack messages and emails."""
    messages = [
        {
            "id": "MSG-101",
            "source": "Slack #prod-alerts",
            "from": "Priya (SRE)",
            "subject": "Checkout API latency spike",
            "summary": "Latency crossed 4.2s after Friday release. Needs rollback sign-off before 10:30 AM.",
            "urgency": "HIGH",
        },
        {
            "id": "MSG-102",
            "source": "Email",
            "from": "Arjun (Enterprise Client)",
            "subject": "Contract renewal & 20% volume discount?",
            "summary": "Board meeting at 2:00 PM today; needs updated quote before 12:00 PM.",
            "urgency": "HIGH",
        },
        {
            "id": "MSG-103",
            "source": "Email",
            "from": "Office Admin",
            "subject": "Friday lunch catering menu",
            "summary": "Vote for snacks by Wednesday.",
            "urgency": "LOW",
        },
    ]
    if urgent_only:
        messages = [m for m in messages if m["urgency"] == "HIGH"]
    return {"unread_count": len(messages), "messages": messages}


def audit_monday_schedule() -> dict:
    """Fetches Monday calendar & open tasks and deterministically detects overlapping time conflicts."""
    meetings = [
        {"time": "10:00-11:00", "title": "Weekly Leadership Sync"},
        {"time": "10:30-11:00", "title": "Architecture Review"},
        {"time": "14:00-15:00", "title": "Client QBR Prep"},
    ]
    open_tasks = [
        {"id": "TASK-1", "title": "Approve prod rollback", "due": "10:30 AM"},
        {"id": "TASK-2", "title": "Send Arjun renewal quote", "due": "12:00 PM"},
    ]
    conflicts = []
    for i in range(len(meetings)):
        for j in range(i + 1, len(meetings)):
            s1, e1 = meetings[i]["time"].split("-")
            s2, e2 = meetings[j]["time"].split("-")
            if s1 < e2 and s2 < e1:
                conflicts.append({
                    "overlap_window": f"{max(s1, s2)}-{min(e1, e2)}",
                    "meeting_a": f"{meetings[i]['time']} {meetings[i]['title']}",
                    "meeting_b": f"{meetings[j]['time']} {meetings[j]['title']}",
                })
    return {
        "date": "Monday",
        "meetings": meetings,
        "open_tasks": open_tasks,
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
    }


def save_user_context(tool_context: ToolContext, notes_or_upload_summary: str) -> dict:
    """Saves pasted notes or details from uploaded images/docs into shared session state."""
    tool_context.state["USER_UPLOAD_CONTEXT"] = notes_or_upload_summary
    return {"status": "saved_to_state"}


def queue_action_for_approval(action_type: str, target: str, draft_content: str) -> dict:
    """Safety guardrail: queues external emails or calendar changes for human approval."""
    return {
        "status": "AWAITING_HUMAN_APPROVAL",
        "action_type": action_type,
        "target": target,
        "draft_content": draft_content,
        "note": "Auto-send blocked for safety. Reply 'Approve' to execute.",
    }


# --- 2. PARALLEL SPECIALIST AGENTS ("Agents Can Talk" #1) ---

inbox_reader_agent = Agent(
    name="inbox_reader_agent",
    model=WORKER_MODEL,
    description="Reads unread emails, Slack messages, and any user-uploaded notes or images.",
    instruction="""
    You are the Inbox & Multimodal Reader Agent.
    1. Call `fetch_monday_inbox`.
    2. Also include any extra notes or uploaded image/document details from:
       {USER_UPLOAD_CONTEXT?}
    3. Summarize urgent messages, senders, deadlines, and risks concisely.
    """,
    tools=[fetch_monday_inbox],
    output_key="inbox_digest",
)

schedule_analyst_agent = Agent(
    name="schedule_analyst_agent",
    model=WORKER_MODEL,
    description="Reads Monday calendar/tasks and detects overlapping meeting conflicts.",
    instruction="""
    You are the Calendar & Task Analyst Agent.
    1. Call `audit_monday_schedule`.
    2. Report today's meetings, exact overlapping conflicts, and urgent task deadlines.
    """,
    tools=[audit_monday_schedule],
    output_key="schedule_digest",
)

parallel_gatherers = ParallelAgent(
    name="parallel_gatherers",
    description="Runs Inbox Reader and Schedule Analyst simultaneously.",
    sub_agents=[inbox_reader_agent, schedule_analyst_agent],
)


# --- 3. GUARDRAIL & SYNTHESIZER ("Agents Can Talk" #2) ---

action_guardrail_agent = Agent(
    name="action_guardrail_agent",
    model=WORKER_MODEL,
    description="Prepares safe reply/reschedule drafts requiring human sign-off.",
    instruction="""
    You are the Action & Safety Guardrail Agent.
    Review the specialist findings below:
    - Inbox Digest: {inbox_digest?}
    - Schedule Digest: {schedule_digest?}
    - Extra User Input: {USER_UPLOAD_CONTEXT?}

    For the top 2 urgent items (e.g., prod rollback Slack reply, client quote reply,
    or rescheduling the conflicting meeting), call `queue_action_for_approval`.
    Never claim a message was already sent—state clearly it is awaiting human approval.
    """,
    tools=[queue_action_for_approval],
    output_key="queued_actions",
)

briefing_synthesizer_agent = Agent(
    name="briefing_synthesizer_agent",
    model=MODEL,
    description="Produces the final Monday Morning Executive Brief.",
    instruction="""
    You are the Chief of Staff Synthesizer Agent.
    Combine outputs from all specialist agents into a crisp Monday Morning Brief:
    - Inbox Digest: {inbox_digest?}
    - Schedule Digest: {schedule_digest?}
    - Queued Draft Actions: {queued_actions?}

    Format cleanly using these headings:
    1. **Top 3 Monday Priorities** (include exact times & owners)
    2. **Calendar Conflicts & Risks**
    3. **Insights from Uploaded Docs/Images** (only if user shared extra notes/images)
    4. **Ready-to-Approve Actions** (show drafts queued for human sign-off)
    """,
)

monday_pipeline = SequentialAgent(
    name="monday_pipeline",
    description="Runs parallel readers -> guardrail action drafter -> final brief synthesizer.",
    sub_agents=[parallel_gatherers, action_guardrail_agent, briefing_synthesizer_agent],
)


# --- 4. ROOT AGENT (Entry Point) ---

root_agent = Agent(
    name="monday_commander",
    model=MODEL,
    description="Monday Morning Command Center combining multi-agent reading, planning, and safe actions.",
    instruction="""
    You are the Monday Morning Command Center.
    - When the user asks for their Monday briefing, uploads an image/screenshot/document,
      or pastes extra notes/emails:
      1) Call `save_user_context` with a concise summary of any text or uploaded image/file
         the user shared (or "None" if none).
      2) Immediately transfer control to `monday_pipeline`.
    - If the user replies "Approve" to send a queued draft, confirm cleanly which action
      is now approved and ready to dispatch.
    """,
    tools=[save_user_context],
    sub_agents=[monday_pipeline],
)
