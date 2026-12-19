"""
agent_layer/graph.py
LangGraph Cyclic State Machine Orchestrator for ReproBot.
Coordinates Layer 1 (Zero-ML NLP & Hybrid Retrieval) and Layer 2 (Dynamic MCP Inspection,
Autonomous Script Synthesis & NLI Verification Critic) across any Python repository.
"""

import os
import re
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from nlp_layer.preprocessor import preprocess_issue, PreprocessedIssue
from nlp_layer.schema_extractor import extract_issue_schema, IssueSchema
from nlp_layer.completeness import check_completeness, CompletenessResult
from nlp_layer.hybrid_retriever import HybridDuplicateRetriever, DuplicateMatch

from .mcp_repo_server import MCPRepoServer
from .repro_runner import run_reproduction_script, ReproExecutionResult
from .nli_verifier import verify_reproduction_log, NLIVerificationResult
from .comment_drafter import (
    draft_clarification_comment,
    draft_duplicate_comment,
    draft_non_bug_comment,
    draft_final_triage_summary,
)


class ReproBotState(BaseModel):
    """Complete execution state of the ReproBot triage graph."""
    # Inputs
    issue_title: str
    issue_body: str
    repo_root: Optional[str] = None
    is_custom_repo: bool = False
    sandbox_mode: str = "subprocess"
    alpha: float = 0.65
    threshold: float = 0.78
    max_retries: int = 3
    api_key: Optional[str] = None

    # Layer 1 NLP intermediate objects
    preprocessed: Optional[PreprocessedIssue] = None
    extracted_schema: Optional[IssueSchema] = None
    completeness: Optional[CompletenessResult] = None
    duplicate_matches: List[DuplicateMatch] = Field(default_factory=list)
    top_duplicate: Optional[DuplicateMatch] = None

    # Layer 2 Agentic Reproduction objects
    repo_files: List[str] = Field(default_factory=list)
    repo_symbols: List[Dict[str, Any]] = Field(default_factory=list)
    repro_script: Optional[str] = None
    execution_result: Optional[ReproExecutionResult] = None
    nli_result: Optional[NLIVerificationResult] = None
    attempt_count: int = 0
    history: List[Dict[str, Any]] = Field(default_factory=list)

    # Resolution outputs
    labels: List[str] = Field(default_factory=list)
    final_verdict: str = "PENDING"
    maintainer_comment: str = ""
    transitions: List[str] = Field(default_factory=list)


class ReproBotGraph:
    """
    Finite State Machine orchestrating Layer 1 NLP Triage and Layer 2 Reproduction Agent.
    Supports both the built-in demo_app/ and any external local or cloned GitHub repository.
    """

    def __init__(self, repo_server: Optional[MCPRepoServer] = None, retriever: Optional[HybridDuplicateRetriever] = None):
        self.repo_server = repo_server or MCPRepoServer()
        self.retriever = retriever or HybridDuplicateRetriever()

    def _get_active_repo_server(self, state: ReproBotState) -> MCPRepoServer:
        if state.repo_root:
            return MCPRepoServer(repo_root=state.repo_root)
        return self.repo_server

    def run(self, initial_state: ReproBotState) -> ReproBotState:
        """Executes the state machine synchronously through its nodes."""
        state = initial_state
        state.transitions.append("START")

        state = self._node_preprocess(state)
        state = self._node_extract_schema(state)
        state = self._node_gate(state)

        if "spam" in state.labels or "question" in state.labels or "enhancement" in state.labels:
            return self._node_non_bug_exit(state)

        if "duplicate" in state.labels:
            return self._node_duplicate_exit(state)

        if "needs-info" in state.labels:
            return self._node_clarification(state)

        # Layer 2: Dynamic Repo Inspection + Reproduction Loop
        state = self._node_inspect_repo(state)

        while state.attempt_count < state.max_retries:
            state.attempt_count += 1
            state = self._node_synthesize_repro(state)
            state = self._node_execute_repro(state)
            state = self._node_nli_verify(state)

            if state.nli_result and state.nli_result.verdict == "ENTAILS":
                break
            elif state.nli_result and state.nli_result.verdict == "AGENT_ERROR":
                if state.attempt_count < state.max_retries:
                    state.transitions.append(f"SELF_CORRECT (Attempt {state.attempt_count}/{state.max_retries})")
                    continue
                break
            elif state.nli_result and state.nli_result.verdict == "NEUTRAL":
                if state.attempt_count < state.max_retries:
                    state.transitions.append(f"SELF_CORRECT (Attempt {state.attempt_count}/{state.max_retries})")
                    continue
                break

        state = self._node_triage_summary(state)
        state.transitions.append("END")
        return state

    # --- Node Implementations ---

    def _node_preprocess(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append("PREPROCESS")
        state.preprocessed = preprocess_issue(state.issue_title, state.issue_body)
        return state

    def _node_extract_schema(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append("EXTRACT_SCHEMA")
        state.extracted_schema = extract_issue_schema(
            state.issue_title, state.issue_body, state.preprocessed, api_key=state.api_key
        )
        return state

    def _node_gate(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append("PRAGMATIC_GATE")

        # 1. Non-bug category check
        if state.extracted_schema.issue_category == "spam":
            state.labels.append("spam")
            return state
        elif state.extracted_schema.issue_category in ("question", "enhancement"):
            state.labels.append(state.extracted_schema.issue_category)
            return state

        # 2. Hybrid Duplicate Check (only against demo_app past_issues when using default repo)
        if not state.is_custom_repo:
            matches, dup_verdict = self.retriever.search(
                state.issue_title,
                state.issue_body,
                alpha=state.alpha,
                threshold=state.threshold
            )
            state.duplicate_matches = matches
            state.top_duplicate = dup_verdict

            if dup_verdict is not None:
                state.labels.append("duplicate")
                return state

        # 3. Completeness Check
        state.completeness = check_completeness(state.extracted_schema)
        if not state.completeness.is_complete:
            state.labels.append("needs-info")
            return state

        state.labels.append("bug")
        return state

    def _node_non_bug_exit(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append("NON_BUG_EXIT")
        state.final_verdict = f"RESOLVED_{state.extracted_schema.issue_category.upper()}"
        state.maintainer_comment = draft_non_bug_comment(state.extracted_schema)
        state.transitions.append("END")
        return state

    def _node_clarification(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append("AI_ASSIST_DRAFTER")
        state.final_verdict = "NEEDS_INFO"
        state.maintainer_comment = draft_clarification_comment(
            state.extracted_schema, state.completeness, state.issue_title
        )
        state.transitions.append("END")
        return state

    def _node_duplicate_exit(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append("DUPLICATE_EXIT")
        state.final_verdict = f"DUPLICATE_OF_#{state.top_duplicate.issue_id}"
        state.maintainer_comment = draft_duplicate_comment(
            state.top_duplicate, state.issue_title
        )
        state.transitions.append("END")
        return state

    def _node_inspect_repo(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append("MCP_INSPECT_REPO")
        active_repo = self._get_active_repo_server(state)
        state.repo_files = active_repo.list_repo_files()
        state.repo_symbols = active_repo.inspect_symbols()
        return state

    def _synthesize_via_gemini(
        self, state: ReproBotState, active_repo: MCPRepoServer, api_key: str
    ) -> Optional[str]:
        """Uses Gemini with MCP-read source files and prior error logs to write temp_repro.py."""
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)

            # Gather top relevant source files via MCP
            snippets = []
            combined_lower = f"{state.issue_title} {state.issue_body}".lower()
            ranked_files = sorted(
                state.repo_files,
                key=lambda fn: sum(1 for tok in re.findall(r"[a-zA-Z_]+", fn.lower()) if tok in combined_lower),
                reverse=True
            )
            for fn in ranked_files[:4]:
                if os.path.basename(fn) == "__init__.py":
                    continue
                content = active_repo.read_file(fn)
                snippets.append(f"### File: {fn}\n```python\n{content[:3000]}\n```")

            prev_feedback = ""
            if state.history:
                last = state.history[-1]
                prev_feedback = f"\nPrevious attempt failed with ({last['verdict']}):\n{last['stderr']}\nFix the import or call."

            prompt = f"""Write ONLY a standalone Python reproduction script (no markdown fences) that reproduces this issue against the repository files shown below.
Issue Title: {state.issue_title}
Issue Body: {state.issue_body}
Expected Behavior: {state.extracted_schema.expected_behavior}
Actual Behavior: {state.extracted_schema.actual_behavior}
{prev_feedback}

Repository Files:
{chr(10).join(snippets)}
"""
            model = genai.GenerativeModel("gemini-1.5-flash")
            resp = model.generate_content(prompt)
            code = resp.text.strip()
            code = re.sub(r"^```(?:python)?\n|\n```$", "", code, flags=re.DOTALL).strip()
            return code if len(code) > 10 else None
        except Exception:
            return None

    def _synthesize_dynamic_ast(self, state: ReproBotState) -> str:
        """
        Dynamic AST-driven reproduction synthesizer that works on ANY Python repository
        without hardcoded module names.
        """
        combined_text = f"{state.issue_title}\n{state.issue_body}"
        combined_lower = combined_text.lower()

        # 1. Extract explicit function call triggers like `bank.withdraw(100, 150)` or `divide(10, 0)`
        call_matches = re.findall(r"([a-zA-Z_][a-zA-Z0-9_\.]*)\(([^\)\n]*)\)", combined_text)

        func_symbols = [s for s in state.repo_symbols if s["kind"] == "function"]
        matched_sym = None
        call_args = ""

        for raw_target, raw_args in call_matches:
            short_fn = raw_target.split(".")[-1]
            # Try matching module + function name, or just function name
            for sym in func_symbols:
                if sym["name"] == short_fn:
                    matched_sym = sym
                    call_args = raw_args.strip()
                    break
            if matched_sym:
                break

        # 2. If no explicit call syntax was written, match by module/function/docstring keywords
        if not matched_sym and func_symbols:
            query_tokens = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", combined_lower))
            best_score = -1
            for sym in func_symbols:
                target_words = set(re.findall(
                    r"[a-zA-Z_][a-zA-Z0-9_]*",
                    f"{sym['file']} {sym['name']} {sym.get('docstring', '')}".lower()
                ))
                score = len(query_tokens & target_words)
                if sym["name"].lower() in combined_lower:
                    score += 5
                if score > best_score:
                    best_score = score
                    matched_sym = sym

            if matched_sym:
                # Synthesize arguments heuristically from parameter names & issue clues
                synth_args = []
                for idx, arg_name in enumerate(matched_sym["args"]):
                    an = arg_name.lower()
                    if "none" in combined_lower or "null" in combined_lower:
                        synth_args.append("None")
                    elif "year" in an:
                        yr = re.search(r"\b(19\d\d|20\d\d)\b", combined_text)
                        synth_args.append(yr.group(1) if yr else "2000")
                    elif any(k in an for k in ["pct", "percent", "discount"]):
                        synth_args.append("120.0")
                    elif idx == 1 and any(k in combined_lower for k in ["zero", "divide", "denominator"]):
                        synth_args.append("0")
                    elif any(k in an for k in ["price", "amount", "balance", "num", "a", "b", "x", "y"]):
                        synth_args.append("100.0" if idx == 0 else "150.0")
                    elif "name" in an or "str" in an or "text" in an:
                        synth_args.append("'test_input'")
                    else:
                        synth_args.append("None")
                call_args = ", ".join(synth_args)

        if matched_sym:
            mod_path = matched_sym["module"]
            fn_name = matched_sym["name"]

            # Build assertion / verification block if expected behavior mentions specific return value
            verify_block = ""
            exp = (state.extracted_schema.expected_behavior or "").lower()
            act = (state.extracted_schema.actual_behavior or "").lower()
            if "true" in exp and ("false" in act or "false" in combined_lower):
                verify_block = f"assert result is True, f'Expected True, but got {{result}}'"
            elif "false" in exp and "true" in act:
                verify_block = f"assert result is False, f'Expected False, but got {{result}}'"
            elif "negative" in act or "minus" in act:
                verify_block = "if isinstance(result, (int, float)) and result < 0:\n    print(f'Observed negative balance: {result}')"

            return f"""# Autonomous Reproduction Script (Synthesized via MCP + AST)
from {mod_path} import {fn_name}

print("ReproBot: Executing {mod_path}.{fn_name}({call_args}) [Attempt {state.attempt_count}]...")
result = {fn_name}({call_args})
print("Result:", result)
{verify_block}
""".strip()

        return f"""# Autonomous Reproduction Script (No matching Python symbol found)
print("ReproBot: Inspected {len(state.repo_files)} file(s), no callable symbol matched.")
print("Reported symptom: {state.extracted_schema.actual_behavior or 'N/A'}")
"""

    def _node_synthesize_repro(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append(f"REPRO_SYNTH_ATTEMPT_{state.attempt_count}")
        active_repo = self._get_active_repo_server(state)

        api_key = state.api_key or os.getenv("GEMINI_API_KEY")
        script = None
        if api_key and api_key.strip() and not api_key.startswith("your_"):
            script = self._synthesize_via_gemini(state, active_repo, api_key.strip())

        if not script:
            script = self._synthesize_dynamic_ast(state)

        state.repro_script = script
        return state

    def _node_execute_repro(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append(f"REPRO_EXEC_ATTEMPT_{state.attempt_count}")
        active_repo = self._get_active_repo_server(state)
        state.execution_result = run_reproduction_script(
            script_content=state.repro_script,
            timeout_sec=5.0,
            sandbox_mode=state.sandbox_mode,
            working_dir=active_repo.repo_root
        )
        return state

    def _node_nli_verify(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append(f"NLI_VERIFY_ATTEMPT_{state.attempt_count}")
        state.nli_result = verify_reproduction_log(
            schema=state.extracted_schema,
            exec_result=state.execution_result,
            script_content=state.repro_script
        )

        state.history.append({
            "attempt": state.attempt_count,
            "script": state.repro_script,
            "stdout": state.execution_result.stdout,
            "stderr": state.execution_result.stderr,
            "exit_code": state.execution_result.exit_code,
            "verdict": state.nli_result.verdict,
            "explanation": state.nli_result.explanation,
        })
        return state

    def _node_triage_summary(self, state: ReproBotState) -> ReproBotState:
        state.transitions.append("TRIAGE_SUMMARY")
        top_score = state.duplicate_matches[0].hybrid_score if state.duplicate_matches else 0.0

        if state.nli_result and state.nli_result.verdict == "ENTAILS":
            state.labels.append("reproduced-confirmed")
            state.final_verdict = "CONFIRMED"
        else:
            state.labels.append("unconfirmed")
            state.final_verdict = "UNCONFIRMED"

        state.maintainer_comment = draft_final_triage_summary(
            title=state.issue_title,
            schema=state.extracted_schema,
            labels=state.labels,
            repro_script=state.repro_script,
            exec_result=state.execution_result,
            nli_result=state.nli_result,
            top_duplicate_score=top_score,
            attempts=state.attempt_count
        )
        return state
