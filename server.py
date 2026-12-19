"""
server.py
FastAPI backend for ReproBot's modern single-page web application.
Supports built-in demo_app/, arbitrary local directories, live GitHub repositories
(cloning + real-time GitHub issues), and a live custom code playground.
"""

import os
import sys
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from agent_layer.mcp_repo_server import MCPRepoServer
from agent_layer.graph import ReproBotGraph, ReproBotState
from agent_layer.repo_manager import (
    DEFAULT_DEMO_DIR,
    connect_local_repo,
    connect_github_repo,
    fetch_github_issues,
    create_custom_live_module,
)
from nlp_layer.hybrid_retriever import HybridDuplicateRetriever

app = FastAPI(title="ReproBot API", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-initialized engine singletons
_graph: Optional[ReproBotGraph] = None


def get_graph() -> ReproBotGraph:
    global _graph
    if _graph is None:
        retriever = HybridDuplicateRetriever()
        _graph = ReproBotGraph(repo_server=MCPRepoServer(), retriever=retriever)
    return _graph


# Plain-English + Technical Demo Scenarios
SCENARIOS = [
    {
        "id": "spam",
        "number": 1,
        "short_title": "Spam Blocker",
        "subtitle": "Blocks junk ads instantly",
        "icon": "🚫",
        "accent": "rose",
        "title": "Earn $5000 daily with crypto!! Click http://spam.link",
        "body": "Claim your free bitcoin bonus now! Guaranteed 500% returns in 24 hours. Contact telegram @fastcash or visit http://spam.link/airdrop to claim voucher immediately.",
        "non_tech_hook": "See how ReproBot blocks obvious junk messages before wasting any testing resources."
    },
    {
        "id": "incomplete",
        "number": 2,
        "short_title": "Missing Details",
        "subtitle": "Asks polite follow-ups",
        "icon": "⚠️",
        "accent": "amber",
        "title": "The pricing module gives wrong numbers sometimes.",
        "body": "Checkout calculation appears broken. It computes weird figures when discounts are applied on some orders.",
        "non_tech_hook": "See how ReproBot spots vague complaints and politely asks the user for missing details."
    },
    {
        "id": "duplicate",
        "number": 3,
        "short_title": "Same Bug, New Words",
        "subtitle": "Catches reworded duplicates",
        "icon": "🔁",
        "accent": "violet",
        "title": "Cart checkout turns into a minus balance if coupon exceeds 100 percent",
        "body": "When a promotional code of 110% is applied at checkout, the cart balance becomes negative instead of capping at zero or raising an invalid discount error.",
        "non_tech_hook": "See how ReproBot understands meaning—linking two reports that use completely different words."
    },
    {
        "id": "confirmed",
        "number": 4,
        "short_title": "Real Crash Finder",
        "subtitle": "Tests & proves real bugs",
        "icon": "💥",
        "accent": "emerald",
        "title": "Calling calculator.divide(10, 0) crashes with ZeroDivisionError instead of returning None.",
        "body": "Steps to reproduce:\n1. Call `calculator.divide(10, 0)` in Python 3.11\nExpected: Return None or handled error\nActual: Crashes immediately with unhandled ZeroDivisionError: division by zero",
        "non_tech_hook": "See ReproBot inspect the app, write a mini test, run it safely, and prove the crash is real."
    },
    {
        "id": "false_alarm",
        "number": 5,
        "short_title": "False Alarm Catcher",
        "subtitle": "Proves when app works fine",
        "icon": "🛡️",
        "accent": "blue",
        "title": "user_auth.validate_username('alice_99') crashes with KeyError.",
        "body": "Steps to reproduce:\n1. import demo_app.user_auth as auth\n2. auth.validate_username('alice_99')\nExpected: Return True\nActual: KeyError: 'user_id'",
        "non_tech_hook": "See ReproBot catch a user mistake—testing safely 3 times and proving no crash exists."
    }
]


class TriageRequest(BaseModel):
    title: str
    body: str = ""
    repo_root: Optional[str] = None
    is_custom_repo: bool = False
    alpha: float = 0.65
    threshold: float = 0.78
    max_retries: int = 3
    sandbox_mode: str = "subprocess"
    api_key: Optional[str] = None


class LocalRepoRequest(BaseModel):
    path: str


class GitHubRepoRequest(BaseModel):
    url: str


class CustomPlaygroundRequest(BaseModel):
    filename: str
    code: str


def _build_simple_phases(state: ReproBotState) -> Dict[str, Any]:
    """
    Translates technical LangGraph execution artifacts into 5 crystal-clear,
    jargon-free story phases for non-technical presenters and evaluators.
    """
    schema = state.extracted_schema
    prep = state.preprocessed
    comp = state.completeness
    top_dup = state.top_duplicate
    er = state.execution_result
    cat = schema.issue_category

    phases = []

    # Phase 1: Read & Clean
    trace_note = " Also set aside the technical error text cleanly." if prep.raw_trace else ""
    phases.append({
        "step": 1,
        "icon": "🧹",
        "title": "Read & Clean Message",
        "status": "done",
        "badge": "Done",
        "plain_text": f"Read the incoming message, stripped out links and formatting clutter, and extracted {len(prep.filtered_tokens)} meaningful words.{trace_note}"
    })

    # Phase 2: Understand Intent
    if cat == "spam":
        phases.append({
            "step": 2,
            "icon": "📋",
            "title": "Understand Intent",
            "status": "stopped",
            "badge": "Blocked Spam",
            "plain_text": "Immediately recognized promotional/scam patterns (like crypto ads or giveaway links). Stopped here so engineers never see this junk."
        })
    elif cat in ("question", "enhancement"):
        phases.append({
            "step": 2,
            "icon": "📋",
            "title": "Understand Intent",
            "status": "stopped",
            "badge": f"Tagged: {cat.title()}",
            "plain_text": f"Understood this is a user '{cat}' rather than a software crash. Tagged it neatly for the team without running any code tests."
        })
    else:
        err_part = f" Spotted specific error mention: '{schema.extracted_error_signal}'." if schema.extracted_error_signal else ""
        phases.append({
            "step": 2,
            "icon": "📋",
            "title": "Understand Intent",
            "status": "done",
            "badge": "Bug Report",
            "plain_text": f"Understood this is a bug report and pulled out key details (actions, expected outcome, and what actually went wrong).{err_part}"
        })

    # Phase 3: Quality & Duplicate Check
    if cat != "bug":
        phases.append({
            "step": 3,
            "icon": "🚦",
            "title": "Quality & Duplicate Check",
            "status": "skipped",
            "badge": "Not Needed",
            "plain_text": "Skipped — message was already handled in Step 2."
        })
    elif top_dup is not None:
        phases.append({
            "step": 3,
            "icon": "🚦",
            "title": "Quality & Duplicate Check",
            "status": "stopped",
            "badge": f"Duplicate of #{top_dup.issue_id}",
            "plain_text": f"Caught a match! Even though the user phrased it differently, the AI saw it means the exact same thing as past Issue #{top_dup.issue_id} ('{top_dup.title}') with {top_dup.semantic_score:.0%} meaning similarity."
        })
    elif comp and not comp.is_complete:
        phases.append({
            "step": 3,
            "icon": "🚦",
            "title": "Quality & Duplicate Check",
            "status": "stopped",
            "badge": "Missing Info",
            "plain_text": "Paused because the report is too vague to test—it didn't include sample inputs or exact steps. Drafted 2 polite questions to ask the user."
        })
    else:
        dup_msg = (
            "Checked that all required details are present for this connected repository."
            if state.is_custom_repo
            else "Confirmed this report has clear steps to test and is a brand-new issue not seen in past records."
        )
        phases.append({
            "step": 3,
            "icon": "🚦",
            "title": "Quality & Duplicate Check",
            "status": "done",
            "badge": "Ready to Test",
            "plain_text": dup_msg
        })

    # Phase 4: Safe Mini-Test
    if state.attempt_count == 0:
        phases.append({
            "step": 4,
            "icon": "🧪",
            "title": "Safe Mini-Test",
            "status": "skipped",
            "badge": "0 Runs (Saved Time)",
            "plain_text": "Skipped running any code tests! By catching this early in Steps 2–3, ReproBot saved 100% of server testing time and cost."
        })
    else:
        dur = er.execution_time_sec if er else 0.0
        if state.final_verdict == "CONFIRMED":
            phases.append({
                "step": 4,
                "icon": "🧪",
                "title": "Safe Mini-Test",
                "status": "done",
                "badge": f"Tested in {dur}s",
                "plain_text": f"Inspected {len(state.repo_files)} file(s) in the connected repository, wrote a custom test script, and ran it safely ({dur}s). The reported bug happened!"
            })
        else:
            phases.append({
                "step": 4,
                "icon": "🧪",
                "title": "Safe Mini-Test",
                "status": "done",
                "badge": f"{state.attempt_count} Tests Clean",
                "plain_text": f"Inspected {len(state.repo_files)} file(s) in the connected repository and ran {state.attempt_count} isolated tests ({dur}s). Every test passed cleanly with zero crashes!"
            })

    # Phase 5: Verify & Reply
    if state.attempt_count == 0:
        if cat == "spam":
            headline = "Spam Blocked Automatically"
            takeaway = "Junk removed instantly with zero human effort or testing cost."
            tone = "rose"
        elif top_dup is not None:
            headline = f"Duplicate Linked to Issue #{top_dup.issue_id}"
            takeaway = "Prevented engineers from investigating an already-known bug twice."
            tone = "violet"
        elif comp and not comp.is_complete:
            headline = "Polite Follow-Up Questions Drafted"
            takeaway = "Instead of wasting developer back-and-forth, the bot asked the user for the exact missing info."
            tone = "amber"
        else:
            headline = f"Categorized as {cat.title()}"
            takeaway = "Routed cleanly to the right folder."
            tone = "blue"

        phases.append({
            "step": 5,
            "icon": "⚖️",
            "title": "Verify & Reply",
            "status": "done",
            "badge": "Auto-Replied",
            "plain_text": "Applied the proper label and posted an instant, helpful response."
        })
    elif state.final_verdict == "CONFIRMED":
        headline = "Real Bug Confirmed With Proof!"
        takeaway = "ReproBot proved the bug is real and attached the exact failing test so engineers can fix it right away."
        tone = "emerald"
        phases.append({
            "step": 5,
            "icon": "⚖️",
            "title": "Verify & Reply",
            "status": "done",
            "badge": "Confirmed Bug",
            "plain_text": "Double-checked that the test error truly matched what the user complained about (not a test mistake). Posted verified proof!"
        })
    else:
        headline = "False Alarm Caught (App Works Fine)"
        takeaway = "Saved engineers from chasing a bug that doesn't exist—the app worked properly during safe testing."
        tone = "blue"
        phases.append({
            "step": 5,
            "icon": "⚖️",
            "title": "Verify & Reply",
            "status": "done",
            "badge": "Unconfirmed",
            "plain_text": "Verified that the error the user claimed never happened during safe testing. Marked as Unconfirmed."
        })

    if cat == "spam":
        simple_reply = "🚫 **Auto-Closed as Spam:** This message was flagged as promotional noise and hidden from the engineering queue."
    elif top_dup is not None:
        simple_reply = f"🔁 **Duplicate of Issue #{top_dup.issue_id}:** Thanks for reporting! Someone already reported this exact problem (*\"{top_dup.title}\"*). Please follow updates on **#{top_dup.issue_id}**."
    elif comp and not comp.is_complete:
        simple_reply = "⚠️ **More Details Needed:** Thanks for flagging this! Could you share the exact input numbers you used and what result you got? That will help us test it right away."
    elif state.final_verdict == "CONFIRMED":
        simple_reply = f"💥 **Bug Verified!** We safely ran a test script on the repository and reproduced the exact issue (`{schema.extracted_error_signal or 'verified defect'}`). Engineers now have a runnable test case ready!"
    elif state.final_verdict == "UNCONFIRMED":
        simple_reply = f"🛡️ **Could Not Reproduce:** We safely tested `{schema.steps_to_reproduce[0] if schema.steps_to_reproduce else 'your steps'}` {state.attempt_count} time(s) and the code worked properly with no crash. Could you double-check your version or share more details?"
    else:
        simple_reply = f"📌 **Tagged as {cat.title()}:** Thanks for reaching out! We've tagged this for the team."

    return {
        "headline": headline,
        "takeaway": takeaway,
        "tone": tone,
        "simple_reply": simple_reply,
        "phases": phases,
    }


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    index_path = os.path.join(BASE_DIR, "frontend", "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(index_path)


@app.get("/api/scenarios")
async def list_scenarios():
    return {"scenarios": SCENARIOS}


@app.get("/api/repo-files")
async def list_repo_files(repo_root: Optional[str] = None):
    server = MCPRepoServer(repo_root=repo_root)
    files = server.list_repo_files()
    result = []
    for f in files[:25]:
        try:
            result.append({"filename": f, "content": server.read_file(f)})
        except Exception:
            pass
    return {
        "repo_root": server.repo_root,
        "files": result,
        "total_files": len(files),
    }


@app.post("/api/repo/local")
async def api_connect_local(req: LocalRepoRequest):
    try:
        info = connect_local_repo(req.path or DEFAULT_DEMO_DIR)
        server = MCPRepoServer(repo_root=info["repo_root"])
        files = server.list_repo_files()
        return {**info, "file_count": len(files), "files": files[:25]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/repo/github")
async def api_connect_github(req: GitHubRepoRequest):
    try:
        info = connect_github_repo(req.url)
        server = MCPRepoServer(repo_root=info["repo_root"])
        files = server.list_repo_files()
        issues = []
        try:
            issues = fetch_github_issues(info["github_owner"], info["github_repo"], limit=6)
        except Exception:
            issues = []
        return {**info, "file_count": len(files), "files": files[:25], "live_issues": issues}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/repo/playground")
async def api_create_playground(req: CustomPlaygroundRequest):
    try:
        info = create_custom_live_module(req.filename, req.code)
        server = MCPRepoServer(repo_root=info["repo_root"])
        files = server.list_repo_files()
        return {**info, "file_count": len(files), "files": files[:25]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/triage")
async def run_triage(req: TriageRequest):
    if not req.title.strip():
        raise HTTPException(status_code=400, detail="Issue title cannot be empty.")

    graph = get_graph()
    state = ReproBotState(
        issue_title=req.title,
        issue_body=req.body,
        repo_root=req.repo_root,
        is_custom_repo=req.is_custom_repo,
        alpha=req.alpha,
        threshold=req.threshold,
        max_retries=req.max_retries,
        sandbox_mode=req.sandbox_mode,
        api_key=req.api_key if req.api_key and req.api_key.strip() else None,
    )
    res = graph.run(state)
    simple_story = _build_simple_phases(res)

    return {
        "verdict": res.final_verdict,
        "labels": res.labels,
        "transitions": res.transitions,
        "attempt_count": res.attempt_count,
        "simple_story": simple_story,
        "technical": {
            "preprocessed": {
                "cleaned_prose": res.preprocessed.cleaned_prose,
                "raw_trace": res.preprocessed.raw_trace,
                "tokens": res.preprocessed.tokens,
                "filtered_tokens": res.preprocessed.filtered_tokens,
                "lemmas": res.preprocessed.lemmas,
            },
            "schema": res.extracted_schema.model_dump(),
            "completeness": res.completeness.model_dump() if res.completeness else None,
            "duplicates": [m.model_dump() for m in res.duplicate_matches],
            "top_duplicate": res.top_duplicate.model_dump() if res.top_duplicate else None,
            "repo_files": res.repo_files,
            "repro_script": res.repro_script,
            "execution_result": res.execution_result.model_dump() if res.execution_result else None,
            "nli_result": res.nli_result.model_dump() if res.nli_result else None,
            "history": res.history,
            "maintainer_comment": res.maintainer_comment,
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
