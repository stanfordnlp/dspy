# Tools, Development, and Deployment

These tutorials cover the runtime features needed to build, debug, and serve DSPy programs in production.

## Integration and Tooling

### [Custom LM Engines](../custom_lm_engines/index.md)
Declare a custom HTTP provider or implement a `complete(Request) -> Response` engine for non-HTTP backends.

### [Use MCP in DSPy](../mcp/index.md)
Connect a Model Context Protocol (MCP) server to a `dspy.ReAct` agent with `dspy.Tool.from_mcp_tool`.

### [Output Refinement](../output_refinement/best-of-n-and-refine.md)
Run inference-time output checks and retries with `dspy.BestOfN` and `dspy.Refine`.

## Data Management and Persistence

### [Saving and Loading](../saving/index.md)
Save and restore optimized program state as JSON, or save whole programs to a directory.

### [Cache](../cache/index.md)
Configure DSPy's in-memory and on-disk caches, provider-side prompt caching, and custom cache keys.

## Production Deployment

### [Deployment](../deployment/index.md)
Serve DSPy programs with FastAPI or package and serve them with MLflow.

### [Streaming](../streaming/index.md)
Stream output field tokens and intermediate status messages with `dspy.streamify`.

### [Async](../async/index.md)
Run built-in modules, tools, and custom `aforward` modules asynchronously.

## Monitoring and Optimization

### [Debugging & Observability](../observability/index.md)
Inspect prompts with `dspy.inspect_history`, capture traces in MLflow, and write custom callbacks.

### [Tracking DSPy Optimizers](../optimizer_tracking/index.md)
Log optimizer hyperparameters, intermediate candidates, metrics, and traces with MLflow autologging.
