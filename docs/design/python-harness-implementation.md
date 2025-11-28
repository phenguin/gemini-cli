# Python Harness Implementation for Sampling & Elicitation

## Overview

This document describes a Python-first implementation of sampling and elicitation patterns, with the Gemini CLI TypeScript layer serving as the orchestration and UI layer.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           USER / TERMINAL                                   │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    GEMINI CLI (TypeScript)                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  • User interaction / Terminal UI                                    │   │
│  │  • MCP client connections                                           │   │
│  │  • Tool confirmation / Policy engine                                │   │
│  │  • Elicitation UI handler                                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└────────────────────────────────┬────────────────────────────────────────────┘
                                 │ MCP (stdio/SSE/HTTP)
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PYTHON HARNESS SERVER (MCP)                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  HarnessContext                                                      │   │
│  │  ├── sample() → Gemini API / Local model                            │   │
│  │  ├── elicit() → MCP sampling request → CLI → User                   │   │
│  │  └── tools    → Registered tool functions                           │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │  CodeExecutor                                                        │   │
│  │  └── Runs agent-generated Python with sample()/elicit() injected    │   │
│  ├─────────────────────────────────────────────────────────────────────┤   │
│  │  AgentLoop                                                           │   │
│  │  └── Multi-turn reasoning with tool use                             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Python Implementation

### Project Structure

```
python-harness/
├── pyproject.toml
├── src/
│   └── gemini_harness/
│       ├── __init__.py
│       ├── context.py          # HarnessContext
│       ├── sampling.py         # Sampling implementations
│       ├── elicitation.py      # Elicitation via MCP
│       ├── executor.py         # Code execution
│       ├── agent.py            # Agent loop
│       ├── mcp_server.py       # MCP server entry point
│       └── tools/
│           ├── __init__.py
│           └── registry.py     # Tool registration
└── tests/
```

### Core Abstractions

#### 1. HarnessContext Protocol

```python
# src/gemini_harness/context.py

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, TypeVar, Generic
from enum import Enum
import uuid

T = TypeVar('T')


@dataclass
class SamplingOptions:
    """Options for LLM sampling requests."""
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[str] | None = None  # Tool names to enable
    model: str | None = None
    stop_sequences: list[str] | None = None


@dataclass
class SamplingResult:
    """Result from a sampling request."""
    content: str
    tool_calls: list[ToolCallResult] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    raw: Any = None


@dataclass
class ToolCallResult:
    """Result from a tool call during sampling."""
    name: str
    args: dict[str, Any]
    result: Any
    error: str | None = None


@dataclass
class ElicitOptions:
    """Options for user elicitation requests."""
    schema: dict[str, Any] | None = None  # JSON Schema for validation
    choices: list[str] | None = None       # Quick selection options
    default: Any = None                     # Default value on timeout
    timeout_seconds: float = 300.0         # 5 minute default
    multiline: bool = False                # Allow multiline input


class HarnessContext(ABC):
    """
    Abstract context providing sample() and elicit() primitives.

    Implementations can be:
    - DirectHarnessContext: Calls Gemini API directly
    - MCPHarnessContext: Routes through MCP for CLI integration
    - A2AHarnessContext: Routes through A2A protocol
    """

    def __init__(self, context_id: str | None = None):
        self.context_id = context_id or str(uuid.uuid4())
        self._conversation_history: list[dict[str, Any]] = []

    @abstractmethod
    async def sample(
        self,
        prompt: str,
        *,
        options: SamplingOptions | None = None,
    ) -> SamplingResult:
        """
        Request LLM reasoning on a prompt.

        The sampling implementation may use tools during response generation.
        Maintains conversation history for multi-turn interactions.

        Args:
            prompt: The user prompt to send
            options: Sampling configuration options

        Returns:
            SamplingResult with the model's response
        """
        ...

    @abstractmethod
    async def elicit(
        self,
        message: str,
        *,
        options: ElicitOptions | None = None,
    ) -> Any:
        """
        Request user input with optional validation.

        Args:
            message: The message to display to the user
            options: Elicitation configuration options

        Returns:
            The validated user response (coerced to schema type if provided)

        Raises:
            TimeoutError: If user doesn't respond within timeout
            ValidationError: If response doesn't match schema
        """
        ...

    def add_to_history(self, role: str, content: str) -> None:
        """Add a message to conversation history."""
        self._conversation_history.append({
            "role": role,
            "content": content,
        })

    def get_history(self) -> list[dict[str, Any]]:
        """Get conversation history."""
        return self._conversation_history.copy()

    def clear_history(self) -> None:
        """Clear conversation history."""
        self._conversation_history.clear()
```

#### 2. Direct Gemini API Implementation

```python
# src/gemini_harness/sampling.py

from __future__ import annotations
import os
from typing import Any
import google.generativeai as genai
from google.generativeai.types import GenerateContentResponse

from .context import (
    HarnessContext,
    SamplingOptions,
    SamplingResult,
    ElicitOptions,
    ToolCallResult,
)
from .tools.registry import ToolRegistry


class DirectHarnessContext(HarnessContext):
    """
    HarnessContext that calls Gemini API directly.

    Use this when running standalone or when the harness itself
    is the "outer" agent (not nested inside another agent).
    """

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str = "gemini-2.0-flash",
        tool_registry: ToolRegistry | None = None,
        context_id: str | None = None,
    ):
        super().__init__(context_id)

        # Configure Gemini
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be set")
        genai.configure(api_key=api_key)

        self.default_model = default_model
        self.tool_registry = tool_registry or ToolRegistry()
        self._model_cache: dict[str, genai.GenerativeModel] = {}

    def _get_model(
        self,
        model_name: str | None,
        system_prompt: str | None,
        tools: list[str] | None,
    ) -> genai.GenerativeModel:
        """Get or create a GenerativeModel instance."""
        model_name = model_name or self.default_model

        # Get tool declarations if tools are specified
        tool_declarations = None
        if tools:
            tool_declarations = self.tool_registry.get_declarations(tools)

        # Create model with configuration
        return genai.GenerativeModel(
            model_name=model_name,
            system_instruction=system_prompt,
            tools=tool_declarations,
        )

    async def sample(
        self,
        prompt: str,
        *,
        options: SamplingOptions | None = None,
    ) -> SamplingResult:
        """Sample from Gemini API with optional tool use."""
        options = options or SamplingOptions()

        model = self._get_model(
            options.model,
            options.system_prompt,
            options.tools,
        )

        # Build generation config
        generation_config = {}
        if options.temperature is not None:
            generation_config["temperature"] = options.temperature
        if options.max_tokens is not None:
            generation_config["max_output_tokens"] = options.max_tokens
        if options.stop_sequences:
            generation_config["stop_sequences"] = options.stop_sequences

        # Build messages from history + new prompt
        messages = self.get_history() + [{"role": "user", "content": prompt}]

        # Start chat session
        chat = model.start_chat(history=[
            {"role": m["role"], "parts": [m["content"]]}
            for m in messages[:-1]  # Exclude the current prompt
        ])

        # Send message and handle tool calls
        tool_calls: list[ToolCallResult] = []
        response = await chat.send_message_async(
            prompt,
            generation_config=generation_config or None,
        )

        # Process tool calls if any
        while response.candidates and self._has_function_calls(response):
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'function_call') and part.function_call:
                    fc = part.function_call
                    tool_result = await self._execute_tool(
                        fc.name,
                        dict(fc.args),
                    )
                    tool_calls.append(tool_result)

            # Send tool results back
            response = await chat.send_message_async(
                [self._build_function_response(tc) for tc in tool_calls[-len(response.candidates[0].content.parts):]]
            )

        # Extract final text content
        content = ""
        if response.candidates:
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'text') and part.text:
                    content += part.text

        # Update conversation history
        self.add_to_history("user", prompt)
        self.add_to_history("assistant", content)

        return SamplingResult(
            content=content,
            tool_calls=tool_calls,
            finish_reason=response.candidates[0].finish_reason.name if response.candidates else None,
            usage={
                "prompt_tokens": response.usage_metadata.prompt_token_count,
                "completion_tokens": response.usage_metadata.candidates_token_count,
            } if response.usage_metadata else None,
            raw=response,
        )

    def _has_function_calls(self, response: GenerateContentResponse) -> bool:
        """Check if response contains function calls."""
        if not response.candidates:
            return False
        for part in response.candidates[0].content.parts:
            if hasattr(part, 'function_call') and part.function_call:
                return True
        return False

    async def _execute_tool(self, name: str, args: dict[str, Any]) -> ToolCallResult:
        """Execute a tool and return the result."""
        try:
            result = await self.tool_registry.execute(name, args)
            return ToolCallResult(name=name, args=args, result=result)
        except Exception as e:
            return ToolCallResult(name=name, args=args, result=None, error=str(e))

    def _build_function_response(self, tool_result: ToolCallResult) -> dict:
        """Build a function response for sending back to the model."""
        return {
            "function_response": {
                "name": tool_result.name,
                "response": {
                    "result": tool_result.result,
                    "error": tool_result.error,
                }
            }
        }

    async def elicit(
        self,
        message: str,
        *,
        options: ElicitOptions | None = None,
    ) -> Any:
        """
        Elicit user input directly via stdin.

        For CLI integration, use MCPHarnessContext instead.
        """
        import asyncio

        options = options or ElicitOptions()

        # Display message and choices
        print(f"\n🤖 {message}")
        if options.choices:
            for i, choice in enumerate(options.choices, 1):
                print(f"  [{i}] {choice}")
            print(f"  Enter number or type response:")

        # Read input with timeout
        try:
            loop = asyncio.get_event_loop()
            response = await asyncio.wait_for(
                loop.run_in_executor(None, input, "  > "),
                timeout=options.timeout_seconds,
            )
        except asyncio.TimeoutError:
            if options.default is not None:
                return options.default
            raise TimeoutError(f"No response within {options.timeout_seconds}s")

        # Handle choice selection
        if options.choices and response.isdigit():
            idx = int(response) - 1
            if 0 <= idx < len(options.choices):
                response = options.choices[idx]

        # Validate and coerce based on schema
        return self._validate_response(response, options.schema)

    def _validate_response(self, value: str, schema: dict[str, Any] | None) -> Any:
        """Validate and coerce response based on JSON schema."""
        if not schema:
            return value

        schema_type = schema.get("type", "string")

        if schema_type == "integer":
            return int(value)
        elif schema_type == "number":
            return float(value)
        elif schema_type == "boolean":
            return value.lower() in ("true", "yes", "1", "y")
        elif schema_type == "array":
            import json
            return json.loads(value)
        elif schema_type == "object":
            import json
            return json.loads(value)

        return value
```

#### 3. Tool Registry

```python
# src/gemini_harness/tools/registry.py

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable, get_type_hints
import inspect
import json


@dataclass
class ToolDefinition:
    """Definition of a tool that can be used during sampling."""
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    handler: Callable[..., Awaitable[Any]] | Callable[..., Any]

    def to_declaration(self) -> dict[str, Any]:
        """Convert to Gemini function declaration format."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Registry for tools available during sampling."""

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str | None = None,
        description: str | None = None,
    ) -> Callable[[Callable], Callable]:
        """
        Decorator to register a function as a tool.

        @registry.register()
        async def search_web(query: str) -> str:
            '''Search the web for information.'''
            ...
        """
        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            tool_description = description or func.__doc__ or f"Tool: {tool_name}"

            # Infer parameters from type hints
            parameters = self._infer_parameters(func)

            self._tools[tool_name] = ToolDefinition(
                name=tool_name,
                description=tool_description,
                parameters=parameters,
                handler=func,
            )

            return func

        return decorator

    def _infer_parameters(self, func: Callable) -> dict[str, Any]:
        """Infer JSON Schema parameters from function signature."""
        hints = get_type_hints(func)
        sig = inspect.signature(func)

        properties = {}
        required = []

        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            param_type = hints.get(param_name, str)
            json_type = self._python_type_to_json(param_type)

            properties[param_name] = {"type": json_type}

            # Add description from docstring if available
            # (would need docstring parsing for real implementation)

            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }

    def _python_type_to_json(self, python_type: type) -> str:
        """Convert Python type to JSON Schema type."""
        type_map = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
        }

        # Handle Optional, Union, etc.
        origin = getattr(python_type, "__origin__", None)
        if origin is not None:
            # For Optional[X], get X
            args = getattr(python_type, "__args__", ())
            for arg in args:
                if arg is not type(None):
                    return self._python_type_to_json(arg)

        return type_map.get(python_type, "string")

    def get_declarations(self, tool_names: list[str] | None = None) -> list[dict]:
        """Get function declarations for specified tools (or all)."""
        if tool_names is None:
            tools = self._tools.values()
        else:
            tools = [self._tools[name] for name in tool_names if name in self._tools]

        return [tool.to_declaration() for tool in tools]

    async def execute(self, name: str, args: dict[str, Any]) -> Any:
        """Execute a tool by name with given arguments."""
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")

        tool = self._tools[name]
        handler = tool.handler

        if inspect.iscoroutinefunction(handler):
            return await handler(**args)
        else:
            return handler(**args)

    def get_tool_names(self) -> list[str]:
        """Get all registered tool names."""
        return list(self._tools.keys())
```

#### 4. Code Executor with Harness Injection

```python
# src/gemini_harness/executor.py

from __future__ import annotations
import ast
import asyncio
from dataclasses import dataclass, field
from typing import Any
import traceback

from .context import HarnessContext, SamplingOptions, ElicitOptions


@dataclass
class ExecutionResult:
    """Result from code execution."""
    success: bool
    output: Any = None
    error: str | None = None
    stdout: str = ""
    stderr: str = ""
    sampling_calls: int = 0
    elicitation_calls: int = 0
    execution_time_ms: float = 0


@dataclass
class ExecutorConfig:
    """Configuration for code execution."""
    enable_sampling: bool = True
    enable_elicitation: bool = True
    timeout_seconds: float = 300.0
    max_sampling_calls: int = 50
    max_elicitation_calls: int = 10
    allowed_imports: set[str] = field(default_factory=lambda: {
        "json", "re", "math", "datetime", "collections",
        "itertools", "functools", "typing", "dataclasses",
        "asyncio", "pathlib", "os.path",
    })


class CodeExecutor:
    """
    Executes Python code with harness primitives injected.

    Agent-generated code can use:
    - sample(prompt, **options) -> SamplingResult
    - elicit(message, **options) -> Any
    - Standard Python builtins (restricted)
    """

    def __init__(
        self,
        context: HarnessContext,
        config: ExecutorConfig | None = None,
    ):
        self.context = context
        self.config = config or ExecutorConfig()
        self._sampling_calls = 0
        self._elicitation_calls = 0

    async def execute(self, code: str) -> ExecutionResult:
        """
        Execute Python code with harness primitives available.

        The code can define an async main() function that will be called,
        or it can be a simple script that runs top-to-bottom.
        """
        import time
        import io
        import sys

        start_time = time.perf_counter()
        self._sampling_calls = 0
        self._elicitation_calls = 0

        # Capture stdout/stderr
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        old_stdout, old_stderr = sys.stdout, sys.stderr

        try:
            # Validate code safety
            self._validate_code(code)

            # Build execution environment
            exec_globals = self._build_globals()

            # Execute the code
            sys.stdout, sys.stderr = stdout_capture, stderr_capture

            exec(code, exec_globals)

            # If there's a main() function, call it
            output = None
            if "main" in exec_globals and callable(exec_globals["main"]):
                main_func = exec_globals["main"]
                if asyncio.iscoroutinefunction(main_func):
                    output = await asyncio.wait_for(
                        main_func(),
                        timeout=self.config.timeout_seconds,
                    )
                else:
                    output = main_func()

            return ExecutionResult(
                success=True,
                output=output,
                stdout=stdout_capture.getvalue(),
                stderr=stderr_capture.getvalue(),
                sampling_calls=self._sampling_calls,
                elicitation_calls=self._elicitation_calls,
                execution_time_ms=(time.perf_counter() - start_time) * 1000,
            )

        except asyncio.TimeoutError:
            return ExecutionResult(
                success=False,
                error=f"Execution timed out after {self.config.timeout_seconds}s",
                stdout=stdout_capture.getvalue(),
                stderr=stderr_capture.getvalue(),
                sampling_calls=self._sampling_calls,
                elicitation_calls=self._elicitation_calls,
                execution_time_ms=(time.perf_counter() - start_time) * 1000,
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                error=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}",
                stdout=stdout_capture.getvalue(),
                stderr=stderr_capture.getvalue(),
                sampling_calls=self._sampling_calls,
                elicitation_calls=self._elicitation_calls,
                execution_time_ms=(time.perf_counter() - start_time) * 1000,
            )
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr

    def _validate_code(self, code: str) -> None:
        """Validate code for safety before execution."""
        tree = ast.parse(code)

        for node in ast.walk(tree):
            # Check imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in self.config.allowed_imports:
                        raise SecurityError(f"Import not allowed: {alias.name}")

            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] not in self.config.allowed_imports:
                    raise SecurityError(f"Import not allowed: {node.module}")

            # Block dangerous builtins
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in ("eval", "exec", "compile", "__import__", "open"):
                        raise SecurityError(f"Builtin not allowed: {node.func.id}")

    def _build_globals(self) -> dict[str, Any]:
        """Build the global namespace for code execution."""
        import json
        import math
        import re
        from datetime import datetime, timedelta
        from collections import defaultdict, Counter
        from pathlib import Path

        globals_dict: dict[str, Any] = {
            # Standard builtins (safe subset)
            "print": print,
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            "sorted": sorted,
            "reversed": reversed,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "sum": sum,
            "min": min,
            "max": max,
            "abs": abs,
            "round": round,
            "isinstance": isinstance,
            "hasattr": hasattr,
            "getattr": getattr,
            "setattr": setattr,
            "type": type,
            "None": None,
            "True": True,
            "False": False,

            # Useful modules
            "json": json,
            "math": math,
            "re": re,
            "datetime": datetime,
            "timedelta": timedelta,
            "defaultdict": defaultdict,
            "Counter": Counter,
            "Path": Path,

            # Async support
            "asyncio": asyncio,
        }

        # Add harness primitives
        if self.config.enable_sampling:
            globals_dict["sample"] = self._create_sample_wrapper()
            globals_dict["SamplingOptions"] = SamplingOptions

        if self.config.enable_elicitation:
            globals_dict["elicit"] = self._create_elicit_wrapper()
            globals_dict["ElicitOptions"] = ElicitOptions

        return globals_dict

    def _create_sample_wrapper(self):
        """Create a sample() function that tracks calls and enforces limits."""
        async def sample(
            prompt: str,
            *,
            system: str | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
            tools: list[str] | None = None,
            model: str | None = None,
        ):
            self._sampling_calls += 1

            if self._sampling_calls > self.config.max_sampling_calls:
                raise RuntimeError(
                    f"Exceeded max sampling calls ({self.config.max_sampling_calls})"
                )

            options = SamplingOptions(
                system_prompt=system,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                model=model,
            )

            return await self.context.sample(prompt, options=options)

        return sample

    def _create_elicit_wrapper(self):
        """Create an elicit() function that tracks calls and enforces limits."""
        async def elicit(
            message: str,
            *,
            schema: dict | None = None,
            choices: list[str] | None = None,
            default: Any = None,
            timeout: float | None = None,
        ):
            self._elicitation_calls += 1

            if self._elicitation_calls > self.config.max_elicitation_calls:
                raise RuntimeError(
                    f"Exceeded max elicitation calls ({self.config.max_elicitation_calls})"
                )

            options = ElicitOptions(
                schema=schema,
                choices=choices,
                default=default,
                timeout_seconds=timeout or 300.0,
            )

            return await self.context.elicit(message, options=options)

        return elicit


class SecurityError(Exception):
    """Raised when code contains disallowed operations."""
    pass
```

#### 5. MCP Server Entry Point

```python
# src/gemini_harness/mcp_server.py

from __future__ import annotations
import asyncio
import json
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    Tool,
    TextContent,
    CallToolResult,
    CreateMessageRequest,
    CreateMessageResult,
    SamplingMessage,
    Role,
)

from .context import HarnessContext, SamplingOptions, ElicitOptions
from .sampling import DirectHarnessContext
from .executor import CodeExecutor, ExecutorConfig
from .tools.registry import ToolRegistry


class MCPHarnessServer:
    """
    MCP Server that exposes code execution with harness primitives.

    Connects to Gemini CLI via MCP protocol, enabling:
    - Code execution tool with sample()/elicit()
    - Direct sampling requests
    - Elicitation requests routed to CLI UI
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.0-flash",
    ):
        self.server = Server("gemini-harness")
        self.tool_registry = ToolRegistry()
        self.context = DirectHarnessContext(
            api_key=api_key,
            default_model=model,
            tool_registry=self.tool_registry,
        )

        self._setup_handlers()

    def _setup_handlers(self):
        """Set up MCP request handlers."""

        @self.server.list_tools()
        async def list_tools() -> list[Tool]:
            return [
                Tool(
                    name="execute_code",
                    description="""Execute Python code with harness primitives.

Available functions in executed code:
- sample(prompt, system=None, temperature=None, max_tokens=None, tools=None, model=None)
  Request LLM reasoning. Returns SamplingResult with .content and .tool_calls

- elicit(message, schema=None, choices=None, default=None, timeout=None)
  Request user input. Returns validated response.

Define an async main() function for complex logic:

```python
async def main():
    # Analyze data with LLM help
    analysis = await sample("How should I process this data?")

    # Get user confirmation
    proceed = await elicit(
        "Continue with this approach?",
        choices=["Yes", "No"],
    )

    if proceed == "Yes":
        return {"status": "completed", "result": analysis.content}
    return {"status": "cancelled"}
```""",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "code": {
                                "type": "string",
                                "description": "Python code to execute",
                            },
                            "enable_sampling": {
                                "type": "boolean",
                                "description": "Enable sample() function",
                                "default": True,
                            },
                            "enable_elicitation": {
                                "type": "boolean",
                                "description": "Enable elicit() function",
                                "default": True,
                            },
                        },
                        "required": ["code"],
                    },
                ),
                Tool(
                    name="sample",
                    description="Request LLM reasoning on a prompt (direct call)",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "prompt": {"type": "string"},
                            "system": {"type": "string"},
                            "temperature": {"type": "number"},
                            "max_tokens": {"type": "integer"},
                            "model": {"type": "string"},
                        },
                        "required": ["prompt"],
                    },
                ),
            ]

        @self.server.call_tool()
        async def call_tool(name: str, arguments: dict[str, Any]) -> CallToolResult:
            if name == "execute_code":
                return await self._handle_execute_code(arguments)
            elif name == "sample":
                return await self._handle_sample(arguments)
            else:
                return CallToolResult(
                    content=[TextContent(type="text", text=f"Unknown tool: {name}")],
                    isError=True,
                )

        # Handle sampling requests from the client (MCP sampling protocol)
        @self.server.create_message()
        async def create_message(request: CreateMessageRequest) -> CreateMessageResult:
            """Handle MCP sampling protocol requests."""
            # Extract prompt from messages
            prompt = ""
            for msg in request.messages:
                if msg.role == Role.user:
                    for content in msg.content:
                        if hasattr(content, 'text'):
                            prompt += content.text

            # Sample using our context
            result = await self.context.sample(
                prompt,
                options=SamplingOptions(
                    max_tokens=request.maxTokens,
                    system_prompt=request.systemPrompt,
                ),
            )

            return CreateMessageResult(
                role=Role.assistant,
                content=TextContent(type="text", text=result.content),
                model=self.context.default_model,
            )

    async def _handle_execute_code(self, arguments: dict[str, Any]) -> CallToolResult:
        """Handle code execution requests."""
        code = arguments.get("code", "")

        config = ExecutorConfig(
            enable_sampling=arguments.get("enable_sampling", True),
            enable_elicitation=arguments.get("enable_elicitation", True),
        )

        executor = CodeExecutor(self.context, config)
        result = await executor.execute(code)

        response = {
            "success": result.success,
            "output": result.output,
            "error": result.error,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "sampling_calls": result.sampling_calls,
            "elicitation_calls": result.elicitation_calls,
            "execution_time_ms": result.execution_time_ms,
        }

        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(response, indent=2))],
            isError=not result.success,
        )

    async def _handle_sample(self, arguments: dict[str, Any]) -> CallToolResult:
        """Handle direct sampling requests."""
        prompt = arguments.get("prompt", "")

        options = SamplingOptions(
            system_prompt=arguments.get("system"),
            temperature=arguments.get("temperature"),
            max_tokens=arguments.get("max_tokens"),
            model=arguments.get("model"),
        )

        result = await self.context.sample(prompt, options=options)

        response = {
            "content": result.content,
            "tool_calls": [
                {"name": tc.name, "args": tc.args, "result": tc.result}
                for tc in result.tool_calls
            ],
            "finish_reason": result.finish_reason,
        }

        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(response, indent=2))],
        )

    async def run(self):
        """Run the MCP server."""
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                self.server.create_initialization_options(),
            )


def main():
    """Entry point for the MCP server."""
    import os

    server = MCPHarnessServer(
        api_key=os.environ.get("GEMINI_API_KEY"),
        model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
    )

    asyncio.run(server.run())


if __name__ == "__main__":
    main()
```

#### 6. Agent Loop Implementation

```python
# src/gemini_harness/agent.py

from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable
from enum import Enum

from .context import HarnessContext, SamplingOptions, SamplingResult
from .tools.registry import ToolRegistry


class AgentTerminationReason(Enum):
    GOAL_REACHED = "goal_reached"
    MAX_TURNS = "max_turns"
    TIMEOUT = "timeout"
    ERROR = "error"
    ABORTED = "aborted"


@dataclass
class AgentConfig:
    """Configuration for agent execution."""
    system_prompt: str
    max_turns: int = 50
    timeout_seconds: float = 600.0
    temperature: float = 0.7
    model: str | None = None


@dataclass
class AgentResult:
    """Result from agent execution."""
    success: bool
    output: Any = None
    termination_reason: AgentTerminationReason = AgentTerminationReason.ERROR
    turns_executed: int = 0
    error: str | None = None


class Agent:
    """
    Multi-turn agent that runs until goal is reached.

    Uses HarnessContext for LLM interactions and can use tools
    during reasoning.
    """

    def __init__(
        self,
        context: HarnessContext,
        config: AgentConfig,
        tool_registry: ToolRegistry | None = None,
    ):
        self.context = context
        self.config = config
        self.tool_registry = tool_registry or ToolRegistry()

        # Register the completion tool
        @self.tool_registry.register(
            name="complete_task",
            description="Call this tool when you have completed the task. Pass your final answer.",
        )
        async def complete_task(answer: str) -> str:
            """Signal task completion with final answer."""
            return answer

    async def run(
        self,
        task: str,
        on_turn: Callable[[int, SamplingResult], Awaitable[None]] | None = None,
    ) -> AgentResult:
        """
        Run the agent on a task until completion.

        Args:
            task: The task description to accomplish
            on_turn: Optional callback after each turn

        Returns:
            AgentResult with the final output
        """
        turns = 0

        try:
            async with asyncio.timeout(self.config.timeout_seconds):
                while turns < self.config.max_turns:
                    turns += 1

                    # Build the prompt
                    if turns == 1:
                        prompt = task
                    else:
                        prompt = "Continue working on the task. Call complete_task when done."

                    # Sample with tools enabled
                    result = await self.context.sample(
                        prompt,
                        options=SamplingOptions(
                            system_prompt=self.config.system_prompt,
                            temperature=self.config.temperature,
                            model=self.config.model,
                            tools=self.tool_registry.get_tool_names(),
                        ),
                    )

                    if on_turn:
                        await on_turn(turns, result)

                    # Check if complete_task was called
                    for tool_call in result.tool_calls:
                        if tool_call.name == "complete_task":
                            return AgentResult(
                                success=True,
                                output=tool_call.result,
                                termination_reason=AgentTerminationReason.GOAL_REACHED,
                                turns_executed=turns,
                            )

                # Max turns reached
                return AgentResult(
                    success=False,
                    termination_reason=AgentTerminationReason.MAX_TURNS,
                    turns_executed=turns,
                    error=f"Reached max turns ({self.config.max_turns}) without completion",
                )

        except asyncio.TimeoutError:
            return AgentResult(
                success=False,
                termination_reason=AgentTerminationReason.TIMEOUT,
                turns_executed=turns,
                error=f"Timed out after {self.config.timeout_seconds}s",
            )
        except asyncio.CancelledError:
            return AgentResult(
                success=False,
                termination_reason=AgentTerminationReason.ABORTED,
                turns_executed=turns,
                error="Agent execution was cancelled",
            )
        except Exception as e:
            return AgentResult(
                success=False,
                termination_reason=AgentTerminationReason.ERROR,
                turns_executed=turns,
                error=str(e),
            )
```

---

## Gemini CLI Integration

### MCP Server Configuration

Add the Python harness server to Gemini CLI's MCP configuration:

```json
{
  "mcpServers": {
    "python-harness": {
      "command": "python",
      "args": ["-m", "gemini_harness.mcp_server"],
      "env": {
        "GEMINI_API_KEY": "${GEMINI_API_KEY}",
        "GEMINI_MODEL": "gemini-2.0-flash"
      }
    }
  }
}
```

### TypeScript Elicitation Handler

For elicitation requests to route through the CLI's UI, add handling in the CLI:

```typescript
// packages/cli/src/ui/hooks/usePythonHarnessElicitation.ts

// Listen for MCP sampling requests and route to user
messageBus.subscribe('mcp-sampling-request', async (request) => {
  if (request.metadata?.type === 'elicitation') {
    // Show elicitation UI
    const response = await showElicitationPrompt(request);
    // Send response back through MCP
    mcpClient.sendSamplingResponse(request.id, response);
  }
});
```

---

## Example Usage

### Simple Script with Harness

```python
async def main():
    # Get LLM analysis
    analysis = await sample(
        "What are the key themes in this text?",
        system="You are a literary analyst.",
    )
    print(f"Analysis: {analysis.content}")

    # Get user feedback
    satisfied = await elicit(
        f"Analysis complete. Result:\n{analysis.content}\n\nAre you satisfied?",
        choices=["Yes", "No, try again"],
    )

    if satisfied == "No, try again":
        return await sample("Please provide a more detailed analysis.")

    return analysis
```

### Data Processing Pipeline

```python
async def main():
    data = json.loads('''{"items": [1, 2, 3, 4, 5]}''')

    # Ask LLM how to process
    approach = await sample(
        f"I have data: {data}. How should I aggregate it? "
        f"Respond with a Python expression using 'data'.",
        temperature=0.3,
    )

    # Execute the suggestion (safely)
    result = eval(approach.content, {"data": data})

    # Confirm with user
    approved = await elicit(
        f"Result: {result}\nApprove this result?",
        schema={"type": "boolean"},
    )

    return {"result": result, "approved": approved}
```

---

## pyproject.toml

```toml
[project]
name = "gemini-harness"
version = "0.1.0"
description = "Python harness for Gemini CLI with sampling and elicitation primitives"
requires-python = ">=3.11"
dependencies = [
    "google-generativeai>=0.8.0",
    "mcp>=1.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24",
    "ruff>=0.6",
    "mypy>=1.11",
]

[project.scripts]
gemini-harness = "gemini_harness.mcp_server:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
asyncio_mode = "auto"

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.mypy]
python_version = "3.11"
strict = true
```
