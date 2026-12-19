"""
agent_layer/mcp_repo_server.py
Model Context Protocol (MCP) standardized repository inspection server.
Exposes safe read-only operations (list_repo_files, read_file, inspect_symbols)
and blocks directory traversal (../) and source code modifications.
"""

import ast
import os
from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any]


class MCPRepoServer:
    """
    Standardized read-only repository inspection server following MCP patterns.
    Works on demo_app/ or any local/cloned Python repository.
    """

    def __init__(self, repo_root: Optional[str] = None):
        if repo_root is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.repo_root = os.path.join(base_dir, "demo_app")
        else:
            self.repo_root = os.path.abspath(repo_root)

    def get_tool_definitions(self) -> List[ToolDefinition]:
        """Returns MCP-compliant tool specifications."""
        return [
            ToolDefinition(
                name="list_repo_files",
                description="List all Python source files inside the repository.",
                parameters={
                    "type": "object",
                    "properties": {
                        "relative_path": {
                            "type": "string",
                            "description": "Subdirectory to list (defaults to root)."
                        }
                    }
                }
            ),
            ToolDefinition(
                name="read_file",
                description="Read contents of a file inside the repository with path boundary enforcement.",
                parameters={
                    "type": "object",
                    "properties": {
                        "filename": {
                            "type": "string",
                            "description": "Relative filename to read (e.g., calculator.py)."
                        }
                    },
                    "required": ["filename"]
                }
            ),
            ToolDefinition(
                name="inspect_symbols",
                description="Parse Python AST to list functions, classes, and signatures across the repository.",
                parameters={"type": "object", "properties": {}}
            )
        ]

    def _sanitize_path(self, relative_path: str) -> str:
        """Enforces path boundary to prevent path traversal security vulnerabilities."""
        clean_rel = os.path.normpath(relative_path).lstrip("/")
        if clean_rel == ".":
            clean_rel = ""
        full_path = os.path.abspath(os.path.join(self.repo_root, clean_rel))
        if not full_path.startswith(self.repo_root):
            raise PermissionError(f"Access denied: Path '{relative_path}' traverses outside repository root.")
        return full_path

    def list_repo_files(self, relative_path: str = "") -> List[str]:
        """Lists Python source files in repository."""
        target_dir = self._sanitize_path(relative_path)
        if not os.path.exists(target_dir):
            return []

        ignored_dirs = {"__pycache__", ".git", ".venv", "venv", "node_modules", ".pytest_cache", "dist", "build"}
        file_list = []
        for root, dirs, files in os.walk(target_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ignored_dirs]
            for f in files:
                if f.endswith(".py") and not f.startswith("."):
                    rel = os.path.relpath(os.path.join(root, f), self.repo_root)
                    file_list.append(rel)
        return sorted(file_list)[:100]

    def read_file(self, filename: str) -> str:
        """Safely reads file contents within the repository root."""
        full_path = self._sanitize_path(filename)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"File '{filename}' does not exist in repository.")
        with open(full_path, "r", encoding="utf-8") as f:
            return f.read()

    def inspect_symbols(self) -> List[Dict[str, Any]]:
        """
        Uses Python's built-in AST parser to discover modules, functions, and arguments
        across any arbitrary Python repository without executing untrusted code.
        """
        symbols: List[Dict[str, Any]] = []
        for rel_path in self.list_repo_files():
            if os.path.basename(rel_path) == "__init__.py":
                continue
            try:
                source = self.read_file(rel_path)
                tree = ast.parse(source)
            except Exception:
                continue

            # Derive importable module path (e.g., utils/math_ops.py -> utils.math_ops)
            mod_no_ext = os.path.splitext(rel_path)[0]
            parts = [p for p in mod_no_ext.split(os.sep) if p]
            if parts and parts[0] == "src" and len(parts) > 1:
                parts = parts[1:]
            module_name = ".".join(parts)

            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    args = [a.arg for a in node.args.args]
                    doc = ast.get_docstring(node) or ""
                    symbols.append({
                        "kind": "function",
                        "name": node.name,
                        "args": args,
                        "file": rel_path,
                        "module": module_name,
                        "docstring": doc,
                    })
                elif isinstance(node, ast.ClassDef):
                    methods = []
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef):
                            methods.append({
                                "name": item.name,
                                "args": [a.arg for a in item.args.args if a.arg != "self"],
                            })
                    symbols.append({
                        "kind": "class",
                        "name": node.name,
                        "methods": methods,
                        "file": rel_path,
                        "module": module_name,
                        "docstring": ast.get_docstring(node) or "",
                    })
        return symbols

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """MCP dispatcher executing tool calls safely."""
        if tool_name == "list_repo_files":
            return self.list_repo_files(arguments.get("relative_path", ""))
        elif tool_name == "read_file":
            return self.read_file(arguments["filename"])
        elif tool_name == "inspect_symbols":
            return self.inspect_symbols()
        else:
            raise ValueError(f"Unknown MCP tool: '{tool_name}'")
