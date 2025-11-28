# Sampling and Elicitation Patterns for Gemini CLI

## Executive Summary

This document explores how Model Context Protocol (MCP) patterns for **sampling** and **elicitation** could be implemented in Gemini CLI to enable more sophisticated code execution harnesses where generated code can request LLM reasoning or user input as first-class primitives.

The key insight from the ADK implementation is using **A2A (Agent-to-Agent) protocol** as the transport layer instead of implementing MCP's sampling protocol directly. Gemini CLI already has the building blocks for this pattern through its `@a2a-js/sdk` integration.

---

## Current Architecture Overview

### Relevant Components

| Component | Location | Purpose |
|-----------|----------|---------|
| A2A Server | `packages/a2a-server/` | Agent-to-agent communication |
| MCP Client | `packages/core/src/tools/mcp-client.ts` | MCP server connections |
| Agent Executor | `packages/core/src/agents/executor.ts` | Agent loop execution |
| MessageBus | `packages/core/src/confirmation-bus/` | Request-response mediation |
| Hook System | `packages/core/src/hooks/` | Event-driven extensibility |
| Shell Tool | `packages/core/src/tools/shell.ts` | Code execution |

### Existing Patterns We Can Build On

1. **MessageBus Request-Response** (`confirmation-bus/message-bus.ts:153-188`)
   - Already implements correlation-based request/response
   - Policy engine integration for authorization
   - Timeout handling

2. **A2A Agent Executor** (`a2a-server/src/agent/executor.ts`)
   - Task lifecycle management
   - EventBus for streaming responses
   - Tool call scheduling

3. **Non-Interactive Tool Execution** (`core/nonInteractiveToolExecutor.ts`)
   - Executes tools without user prompts
   - Used by agent executor for safe tools

---

## Proposed Implementation

### 1. HarnessContext Interface

Create a unified context that MCP tool implementations can use to access `sample()` and `elicit()`:

```typescript
// packages/core/src/harness/harness-context.ts

import type { Config } from '../config/config.js';
import type { ExecutionEventBus } from '@a2a-js/sdk/server';

export interface SamplingOptions {
  system?: string;
  temperature?: number;
  maxTokens?: number;
  tools?: string[];  // Tool names to enable
  model?: string;
}

export interface SamplingResult {
  content: string;
  toolCalls?: Array<{
    name: string;
    args: Record<string, unknown>;
    result: unknown;
  }>;
  raw?: unknown;
}

export interface ElicitOptions {
  schema?: Record<string, unknown>;  // JSON Schema
  timeout?: number;
  choices?: string[];  // Quick selection options
  defaultValue?: unknown;
}

export interface HarnessContext {
  /**
   * Request LLM reasoning on a prompt.
   * The sampling agent can use tools during the response.
   */
  sample(prompt: string, options?: SamplingOptions): Promise<SamplingResult>;

  /**
   * Request user input with optional validation.
   * Returns validated user response or default on timeout.
   */
  elicit<T = string>(message: string, options?: ElicitOptions): Promise<T>;

  /**
   * Context ID for maintaining conversation state
   */
  readonly contextId: string;
}
```

### 2. A2A-Based HarnessContext Implementation

```typescript
// packages/core/src/harness/a2a-harness-context.ts

import { v4 as uuidv4 } from 'uuid';
import type { Message as A2AMessage } from '@a2a-js/sdk';
import type { Config } from '../config/config.js';
import type { GeminiClient } from '../core/client.js';
import type { HarnessContext, SamplingOptions, SamplingResult, ElicitOptions } from './harness-context.js';
import { MessageBus } from '../confirmation-bus/message-bus.js';

// New message types for harness operations
export enum HarnessMessageType {
  SAMPLING_REQUEST = 'harness-sampling-request',
  SAMPLING_RESPONSE = 'harness-sampling-response',
  ELICITATION_REQUEST = 'harness-elicitation-request',
  ELICITATION_RESPONSE = 'harness-elicitation-response',
}

export interface SamplingRequest {
  type: HarnessMessageType.SAMPLING_REQUEST;
  correlationId: string;
  contextId: string;
  prompt: string;
  options?: SamplingOptions;
}

export interface SamplingResponse {
  type: HarnessMessageType.SAMPLING_RESPONSE;
  correlationId: string;
  success: boolean;
  result?: SamplingResult;
  error?: string;
}

export interface ElicitationRequest {
  type: HarnessMessageType.ELICITATION_REQUEST;
  correlationId: string;
  contextId: string;
  message: string;
  options?: ElicitOptions;
}

export interface ElicitationResponse {
  type: HarnessMessageType.ELICITATION_RESPONSE;
  correlationId: string;
  success: boolean;
  value?: unknown;
  error?: string;
}

/**
 * A2A-based implementation of HarnessContext.
 *
 * This can operate in two modes:
 * 1. In-process: Directly uses GeminiClient for sampling
 * 2. Remote: Uses A2A protocol to reach external agents
 */
export class A2AHarnessContext implements HarnessContext {
  readonly contextId: string;

  constructor(
    private readonly config: Config,
    private readonly messageBus: MessageBus,
    private readonly geminiClient?: GeminiClient,  // For in-process sampling
    private readonly samplingAgentUrl?: string,    // For remote sampling
    contextId?: string,
  ) {
    this.contextId = contextId ?? uuidv4();
  }

  async sample(prompt: string, options?: SamplingOptions): Promise<SamplingResult> {
    // Prefer in-process sampling if GeminiClient is available
    if (this.geminiClient) {
      return this.sampleInProcess(prompt, options);
    }

    // Fall back to A2A remote sampling
    return this.sampleViaA2A(prompt, options);
  }

  private async sampleInProcess(
    prompt: string,
    options?: SamplingOptions
  ): Promise<SamplingResult> {
    // Use the existing agent executor pattern for in-process sampling
    const { AgentExecutor } = await import('../agents/executor.js');

    // Create a lightweight agent definition for sampling
    const samplingAgentDef = {
      name: 'sampling_agent',
      promptConfig: {
        systemPrompt: options?.system ?? 'You are a helpful assistant.',
        query: prompt,
      },
      modelConfig: {
        model: options?.model ?? this.config.getModelAlias('main'),
        temperature: options?.temperature,
      },
      runConfig: {
        max_time_minutes: 5,
        max_turns: 10,
      },
      toolConfig: options?.tools ? { tools: options.tools } : undefined,
    };

    const executor = await AgentExecutor.create(
      samplingAgentDef as any,
      this.config,
    );

    const result = await executor.run({}, new AbortController().signal);

    return {
      content: result.result,
      raw: result,
    };
  }

  private async sampleViaA2A(
    prompt: string,
    options?: SamplingOptions
  ): Promise<SamplingResult> {
    const correlationId = uuidv4();

    const request: SamplingRequest = {
      type: HarnessMessageType.SAMPLING_REQUEST,
      correlationId,
      contextId: this.contextId,
      prompt,
      options,
    };

    const response = await this.messageBus.request<
      SamplingRequest,
      SamplingResponse
    >(
      request,
      HarnessMessageType.SAMPLING_RESPONSE,
      options?.maxTokens ? options.maxTokens * 10 : 60000,  // Rough timeout estimate
    );

    if (!response.success) {
      throw new Error(response.error ?? 'Sampling failed');
    }

    return response.result!;
  }

  async elicit<T = string>(
    message: string,
    options?: ElicitOptions
  ): Promise<T> {
    const correlationId = uuidv4();

    const request: ElicitationRequest = {
      type: HarnessMessageType.ELICITATION_REQUEST,
      correlationId,
      contextId: this.contextId,
      message,
      options,
    };

    const response = await this.messageBus.request<
      ElicitationRequest,
      ElicitationResponse
    >(
      request,
      HarnessMessageType.ELICITATION_RESPONSE,
      options?.timeout ?? 300000,  // 5 minute default for user input
    );

    if (!response.success) {
      if (options?.defaultValue !== undefined) {
        return options.defaultValue as T;
      }
      throw new Error(response.error ?? 'Elicitation failed or timed out');
    }

    return this.validateAndCoerce<T>(response.value, options?.schema);
  }

  private validateAndCoerce<T>(value: unknown, schema?: Record<string, unknown>): T {
    if (!schema) {
      return value as T;
    }

    // Basic type coercion based on schema
    const schemaType = schema.type as string;

    if (schemaType === 'integer' || schemaType === 'number') {
      return Number(value) as T;
    }
    if (schemaType === 'boolean') {
      if (typeof value === 'string') {
        return (value.toLowerCase() === 'true' || value === '1' || value === 'yes') as T;
      }
      return Boolean(value) as T;
    }
    if (schemaType === 'array' && typeof value === 'string') {
      return JSON.parse(value) as T;
    }

    return value as T;
  }
}
```

### 3. Code Executor MCP Tool with Harness Support

```typescript
// packages/core/src/tools/code-executor.ts

import { BaseDeclarativeTool, BaseToolInvocation, Kind } from './tools.js';
import type { HarnessContext } from '../harness/harness-context.js';
import type { Config } from '../config/config.js';
import type { MessageBus } from '../confirmation-bus/message-bus.js';
import { A2AHarnessContext } from '../harness/a2a-harness-context.js';

export interface CodeExecutorParams {
  code: string;
  language: 'javascript' | 'typescript';
  enableSampling?: boolean;
  enableElicitation?: boolean;
}

export interface CodeExecutorResult {
  success: boolean;
  output?: unknown;
  error?: string;
  samplingCalls?: number;
  elicitationCalls?: number;
}

export class CodeExecutorInvocation extends BaseToolInvocation<
  CodeExecutorParams,
  CodeExecutorResult
> {
  constructor(
    private readonly config: Config,
    params: CodeExecutorParams,
    messageBus?: MessageBus,
  ) {
    super(params, messageBus);
  }

  getDescription(): string {
    return `Execute ${this.params.language} code with harness context`;
  }

  async execute(signal: AbortSignal): Promise<CodeExecutorResult> {
    let samplingCalls = 0;
    let elicitationCalls = 0;

    // Create harness context for this execution
    const harnessContext = new A2AHarnessContext(
      this.config,
      this.messageBus!,
      this.config.getGeminiClient(),
    );

    // Build the execution environment
    const executionGlobals: Record<string, unknown> = {
      // Harness primitives (conditionally enabled)
      sample: this.params.enableSampling
        ? async (prompt: string, options?: any) => {
            samplingCalls++;
            return harnessContext.sample(prompt, options);
          }
        : undefined,
      elicit: this.params.enableElicitation
        ? async (message: string, options?: any) => {
            elicitationCalls++;
            return harnessContext.elicit(message, options);
          }
        : undefined,

      // Standard utilities
      console: {
        log: (...args: unknown[]) => console.log('[CodeExecutor]', ...args),
        error: (...args: unknown[]) => console.error('[CodeExecutor]', ...args),
      },
      fetch: globalThis.fetch,
      AbortSignal: signal,
    };

    try {
      // Use vm module for sandboxed execution
      const vm = await import('node:vm');

      const wrappedCode = `
        (async function() {
          ${this.params.code}

          // If the code defines a main function, call it
          if (typeof main === 'function') {
            return await main();
          }
        })()
      `;

      const context = vm.createContext(executionGlobals);
      const script = new vm.Script(wrappedCode);

      const output = await script.runInContext(context, {
        timeout: 300000,  // 5 minute timeout
      });

      return {
        success: true,
        output,
        samplingCalls,
        elicitationCalls,
      };
    } catch (error) {
      return {
        success: false,
        error: error instanceof Error ? error.message : String(error),
        samplingCalls,
        elicitationCalls,
      };
    }
  }
}

export class CodeExecutorTool extends BaseDeclarativeTool<
  CodeExecutorParams,
  CodeExecutorResult
> {
  static readonly Name = 'code_executor';

  constructor(
    private readonly config: Config,
    messageBus?: MessageBus,
  ) {
    super(
      CodeExecutorTool.Name,
      'Code Executor',
      `Execute JavaScript/TypeScript code with optional access to harness primitives:
       - sample(prompt, options): Request LLM reasoning
       - elicit(message, options): Request user input

       The code can define a main() function that will be automatically called.`,
      Kind.Execute,
      {
        type: 'object',
        properties: {
          code: {
            type: 'string',
            description: 'The code to execute',
          },
          language: {
            type: 'string',
            enum: ['javascript', 'typescript'],
            description: 'The programming language',
          },
          enableSampling: {
            type: 'boolean',
            description: 'Enable sample() function for LLM reasoning',
          },
          enableElicitation: {
            type: 'boolean',
            description: 'Enable elicit() function for user input',
          },
        },
        required: ['code', 'language'],
      },
      false,
      false,
      messageBus,
    );
  }

  protected createInvocation(
    params: CodeExecutorParams,
    messageBus?: MessageBus,
  ) {
    return new CodeExecutorInvocation(this.config, params, messageBus);
  }
}
```

### 4. UI Handler for Elicitation

```typescript
// packages/cli/src/ui/hooks/useElicitationHandler.ts

import { useCallback, useEffect } from 'react';
import type { MessageBus } from '@google/gemini-cli-core';
import { HarnessMessageType } from '@google/gemini-cli-core';
import type { ElicitationRequest, ElicitationResponse } from '@google/gemini-cli-core';

interface UseElicitationHandlerProps {
  messageBus: MessageBus;
  onElicitationRequest: (
    request: ElicitationRequest,
    respond: (value: unknown) => void,
    reject: (error: string) => void,
  ) => void;
}

export function useElicitationHandler({
  messageBus,
  onElicitationRequest,
}: UseElicitationHandlerProps) {
  useEffect(() => {
    const handleRequest = (request: ElicitationRequest) => {
      const respond = (value: unknown) => {
        const response: ElicitationResponse = {
          type: HarnessMessageType.ELICITATION_RESPONSE,
          correlationId: request.correlationId,
          success: true,
          value,
        };
        messageBus.publish(response);
      };

      const reject = (error: string) => {
        const response: ElicitationResponse = {
          type: HarnessMessageType.ELICITATION_RESPONSE,
          correlationId: request.correlationId,
          success: false,
          error,
        };
        messageBus.publish(response);
      };

      onElicitationRequest(request, respond, reject);
    };

    messageBus.subscribe(HarnessMessageType.ELICITATION_REQUEST, handleRequest);

    return () => {
      messageBus.unsubscribe(HarnessMessageType.ELICITATION_REQUEST, handleRequest);
    };
  }, [messageBus, onElicitationRequest]);
}
```

---

## Architecture Comparison

### ADK Approach (from provided implementation)

```
┌─────────────────────────────────────┐
│  Agent-Generated Code               │
│  sample() / elicit()                │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  MCP Code Executor Server           │
│  (A2AHarnessContext)                │
└──────────────┬──────────────────────┘
               │ A2A Protocol
               ▼
┌─────────────────────────────────────┐
│  ADK Sampling Agent (A2aAgentExecutor)
│  or Human-in-Loop Agent             │
└─────────────────────────────────────┘
```

### Gemini CLI Approach (proposed)

```
┌─────────────────────────────────────┐
│  Agent-Generated Code               │
│  sample() / elicit()                │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  CodeExecutorTool                   │
│  (A2AHarnessContext)                │
└──────────────┬──────────────────────┘
               │
    ┌──────────┴──────────┐
    │                     │
    ▼                     ▼
┌─────────────────┐   ┌─────────────────────┐
│  In-Process     │   │  MessageBus         │
│  AgentExecutor  │   │  → UI (elicitation) │
│  (sampling)     │   │  → Remote A2A       │
└─────────────────┘   └─────────────────────┘
```

### Key Differences

| Aspect | ADK Approach | Gemini CLI Approach |
|--------|--------------|---------------------|
| Transport | A2A over HTTP | MessageBus (in-process) + optional A2A |
| Sampling | Remote ADK agent | In-process AgentExecutor |
| Elicitation | Remote A2A agent | UI handler via MessageBus |
| Tool Support | A2A agent has tools | AgentExecutor has tools |
| Decoupling | Fully decoupled | Tight integration possible |

---

## Integration Points

### 1. Hook System Integration

Register harness events with the hook system for extensibility:

```typescript
// New hook events
export enum HookEventName {
  // ... existing events
  BeforeSampling = 'beforeSampling',
  AfterSampling = 'afterSampling',
  BeforeElicitation = 'beforeElicitation',
  AfterElicitation = 'afterElicitation',
}
```

### 2. Policy Engine Integration

Add policy checks for sampling and elicitation:

```toml
# Example policy configuration
[harness]
allow_sampling = true
allow_elicitation = true
max_sampling_calls_per_execution = 10
sampling_timeout_seconds = 300
elicitation_timeout_seconds = 300
```

### 3. A2A Server Extension

Extend CoderAgentExecutor to handle sampling requests:

```typescript
// In packages/a2a-server/src/agent/executor.ts

// Handle incoming sampling requests from MCP tools
if (userMessage.metadata?.type === 'sampling_request') {
  // Route to internal agent for processing
  const samplingResult = await this.handleSamplingRequest(
    userMessage,
    eventBus,
  );
  return samplingResult;
}
```

---

## Example Usage

### Agent-Generated Code with Harness

```javascript
async function main() {
  // Load some data
  const data = await fetch('/api/data').then(r => r.json());

  // Ask the LLM how to analyze it
  const analysis = await sample(
    `I have this data structure: ${JSON.stringify(data.columns)}
     What's the best way to analyze it for trends?`,
    { temperature: 0.7 }
  );

  // Execute the suggested approach
  const result = eval(analysis.content);

  // Get user confirmation
  const approved = await elicit(
    `Here's the analysis result:\n${JSON.stringify(result, null, 2)}\n\nDoes this look correct?`,
    { schema: { type: 'boolean' }, choices: ['Yes', 'No'] }
  );

  if (!approved) {
    // Ask for improvement
    const improvement = await sample(
      `User rejected the analysis. Original result: ${JSON.stringify(result)}
       How can we improve this?`
    );
    return eval(improvement.content);
  }

  return result;
}
```

---

## Benefits

1. **Reuses Existing Infrastructure**: Builds on MessageBus, AgentExecutor, and A2A
2. **Flexible Deployment**: In-process or remote sampling/elicitation
3. **Policy Integration**: Leverages existing policy engine
4. **Hook Extensibility**: Integrates with hook system for customization
5. **Type Safety**: Full TypeScript support
6. **Graceful Degradation**: Falls back to defaults on timeout

## Considerations

1. **Security**: Code execution requires sandboxing (vm module or Docker)
2. **Rate Limiting**: Sampling calls should be rate-limited
3. **Context Management**: Multi-turn conversations need state management
4. **Error Handling**: Nested agent failures need proper propagation
5. **Observability**: Telemetry for sampling/elicitation calls

---

## Next Steps

1. Implement `HarnessContext` interface and `A2AHarnessContext`
2. Add new message types to MessageBus
3. Create `CodeExecutorTool` with harness support
4. Build UI components for elicitation handling
5. Add policy configuration for harness operations
6. Integrate with hook system
7. Add telemetry and observability
