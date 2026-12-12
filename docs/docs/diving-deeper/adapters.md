# Adapters: how signatures become prompts

## Intent

An adapter is the layer between a `Signature` and the LM. It formats the signature's instructions, fields, and demos into chat messages, sends the call, and parses the LM's response back into typed Python values. Because adapters own formatting and parsing, your signatures stay free of output-format instructions and model-specific promptese (see [Principles of AI programming](../why-dspy/principles.md)). Different adapters use different wire formats (XML tags, JSON, or chat markers), so the same Signature runs across models with different formatting strengths.

Read this when you want to know what the prompt looks like on the wire, why a typed field parses one way and not another, where `[[ ## field_name ## ]]` markers come from, or which adapter to choose.

## Design decisions

### 1. Adapters are pluggable

Same Signature, different prompt shape, no Signature changes. LMs vary a lot in what they prefer to read and produce: a model trained on instruction-following with markers loves ChatAdapter’s `[[ ## field ## ]]` format; a model with native structured-output mode does best with JSONAdapter; XMLAdapter is the default for text-formatted outputs. Putting this decision behind one interface means Signatures, modules, and optimizers don’t have to know which family of LM they’re running against.

### 2. XMLAdapter is the default

When no adapter is configured, DSPy uses `XMLAdapter(use_native_function_calling=True)`: XML-style field tags for text, native tool calling when the LM supports it, and text otherwise. DSPy parses and validates XML outputs; the provider does not enforce their structure.

### 3. Every adapter follows a fixed lifecycle

preprocess → format → LM call → postprocess → parse. You can debug any adapter by walking these five steps. Preprocess adapts the signature for native LM features (function calling, reasoning). Format builds a `Prompt`: the system text plus the conversation as `dspy.lm15` messages. The LM call turns that into one lm15 `Request` and returns lm15 `Response` objects. Postprocess pulls tool calls and native-typed responses (Reasoning, Citations) out of each `Response`. Parse converts declared output fields to typed values.

### 4. Type coercion is centralized

Adapters use `dspy/adapters/utils.py::parse_value` for text. XML containers use Pydantic validation by field name with `strict=False`, since their scalar values arrive as text.

### 5. Custom types own their own serialization

`Image`, `Audio`, `Code`, `Reasoning`, `Tool`, `ToolCalls`, and any user subclass of `dspy.Type` plug in their own `format()` and optional `parse_lm_response()`. The adapter doesn't special-case images or audio. When a field's annotation is a `dspy.Type` subclass, the adapter calls `type.format()` to render it as a string or `dspy.lm15` content parts (`ImagePart`, `AudioPart`, `DocumentPart`, ...) and `type.parse_lm_response(response)` to read it back from the lm15 `Response`. Adding a new modality means writing a new `dspy.Type` subclass with no adapter changes, because each engine serializes the canonical parts in its own dialect.

### 6. Native LM features are surfaced through types

Function calling, structured outputs, and reasoning ride on `adapt_to_native_lm_feature()` and `parse_lm_response()` hooks on the type. A `dspy.Reasoning` output field tells the adapter to enable native reasoning on supported LMs and read the reasoning from the response's `ThinkingPart`s instead of parsing it from text. Model-specific feature integration lives at the type layer, where it is reusable across adapters.

### 7. `XMLAdapter` and `ChatAdapter` fall back to `JSONAdapter` on parse error

Toggleable and on by default (`XMLAdapter` subclasses `ChatAdapter`). When the LM produces malformed output, the adapter catches `AdapterParseError` and re-runs the request through `JSONAdapter`. Set `use_json_adapter_fallback=False` in tests or when you need a strict call budget (since `num_retries=0` disables LM retries, not adapter fallback).

### 8. JSONAdapter prefers structured output mode

It checks `lm.supports_response_schema` and falls through tiers: native `json_schema` structured outputs first, then `json_object` mode, then plain text JSON. The first tier constrains decoding rather than relying on instructions alone.

### 9. TwoStepAdapter splits generation from extraction

!!! warning "Deprecated in DSPy 3.5"

    `dspy.TwoStepAdapter` will be removed in DSPy 3.6. Use `dspy.JSONAdapter()` for models supporting structured outputs, or `dspy.XMLAdapter()` otherwise. `JSONAdapter` automatically requests native structured outputs when the LM and output schema support them. Neither replacement uses a separate extraction LM; migration changes the prompting and extraction strategy.

TwoStepAdapter remains available until removal. Stage one: the main LM gets the task as plain prose, no field markers, and produces free-form text. Stage two: a smaller extractor LM with ChatAdapter reads the output and pulls out the declared fields.

### 10. Field marker format is hard-coded

`ChatAdapter` uses `[[ ## name ## ]]` markers, chosen for low collision and clean regex parsing. There is no config knob to change the markers. `XMLAdapter` and `JSONAdapter` use their own formats; to define a different wire format, subclass `Adapter`.

### 11. Finetuning data export is per-adapter

`format_finetune_data` is implemented on `ChatAdapter` (OpenAI message format) and inherited by `XMLAdapter`; `JSONAdapter` raises `NotImplementedError`, and `TwoStepAdapter` does not support it either. If you use `BootstrapFinetune`, use `XMLAdapter`, `ChatAdapter`, or implement `format_finetune_data` on your custom adapter.

## API walkthrough

Grouped by what you're trying to do.

### The adapters

**`dspy.XMLAdapter(callbacks=None, use_native_function_calling=False, native_response_types=None, use_json_adapter_fallback=True, parallel_tool_calls=None)`**  
The implicit default passes `use_native_function_calling=True`; explicit construction leaves it disabled unless requested. Subclasses `ChatAdapter` and uses `<field_name>...</field_name>` tags, with nested fields for objects and `<item>` for lists. Supports streaming and leading reasoning blocks. Use `<field/>` for null and `<field></field>` for an empty string. Untyped (`Any`) values still require user validation.

Container-closing tag sequences are reserved inside strings. Undeclared object fields are rejected unless the schema allows extras.

**`dspy.JSONAdapter(callbacks=None, use_native_function_calling=True, parallel_tool_calls=None)`**  
Outputs structured JSON. Internally extends `ChatAdapter`, asking for JSON output and parsing with `json_repair`, while requesting native `json_schema` structured outputs when supported. Enables native function calling by default.

**`dspy.ChatAdapter(callbacks=None, use_native_function_calling=False, native_response_types=None, use_json_adapter_fallback=True, parallel_tool_calls=None)`**  
An explicit alternative to `XMLAdapter`. Builds a chat-style prompt with `[[ ## field ## ]]` markers, parses responses with regex, and falls back to `JSONAdapter` on parse errors unless `use_json_adapter_fallback=False`.

**`dspy.TwoStepAdapter(extraction_model: BaseLM, **kwargs)`**  
Deprecated in DSPy 3.5; scheduled for removal in DSPy 3.6. Prefer `dspy.JSONAdapter()` or `dspy.XMLAdapter()` (see section 9). Runs two LM calls per inference with a separate extraction LM using `ChatAdapter`. Does not support fine-tuning.

**`dspy.adapters.baml_adapter.BAMLAdapter`**  
Import via `from dspy.adapters.baml_adapter import BAMLAdapter` (not exported on top-level `dspy`). Extends `JSONAdapter` and renders the output schema in BAML-style commented Pydantic form. Worth trying when `JSONAdapter`'s raw JSON schema is too verbose for complex nested types (does not support recursive Pydantic models).

**`dspy.Adapter`**  
The base class. Subclass it to define a new prompt shape by implementing `format()`, `parse()`, and optionally `format_finetune_data()`.

### Adapter lifecycle

You only override these methods when writing a custom adapter, though reading them helps when debugging a malformed prompt or parse failure.

**`Adapter.__call__(lm, lm_kwargs, signature, demos, inputs)` / `Adapter.acall(...)`**  
Public entry. The flow inside is preprocess → format → LM call → postprocess. `lm_kwargs` (temperature, max_tokens, response_format, etc.) is where adapters reach during preprocess to request structured output or function calling. The rendered `Prompt` and these options become one lm15 `Request` (`dspy.clients.requests.build_request`). Each candidate is a separate `lm(request)` / `await lm.acall(request)` call, with its own rollout identity, callbacks, history, and usage accounting.

**`Adapter.format(signature, demos, inputs)` → `dspy.adapters.Prompt`**  
Turns the signature, demos, and inputs into a `Prompt(system=..., messages=(...))` of lm15 `Message`s. The pieces it composes from:

- `format_system_message(signature)`: the system message (field descriptions, format template, and instructions).
- `format_field_description(signature)`: the per-field list with types and constraints.
- `format_field_structure(signature)`: the explanation of the output format.
- `format_task_description(signature)`: `signature.instructions`.
- `format_demos(signature, demos)`: each demo becomes a user/assistant pair of lm15 messages.
- `format_user_message_content(signature, inputs)`: the current call's inputs as text; custom-type markers expand into content parts.
- `format_assistant_message_content(signature, outputs)`: used inside demos.
- `format_conversation_history(signature, history)`: expands a `dspy.History` field into turn messages (including native tool-call and tool-result messages) instead of flattening it into one field value.

**`Adapter.parse(signature, completion)` → `dict`**  
Extracts typed field values from the LM's response. `XMLAdapter` walks tags, `JSONAdapter` parses the JSON object and pulls values by key, and `ChatAdapter` regex-matches markers and delegates values to `parse_value`.

**`Adapter.format_finetune_data(signature, demos, inputs, outputs)`**  
Serializes a demo into the LM provider's fine-tuning format. Implemented on `ChatAdapter` (and inherited by `XMLAdapter`) in OpenAI message format; `JSONAdapter` raises `NotImplementedError`.

### Type coercion

The single function adapters call when turning an LM-produced string into a typed value.

**`parse_value(value, annotation)` in `dspy/adapters/utils.py`**  
Strategy: if the annotation is `str`, pass through. If it's an `Enum` or `Literal`, match against allowed values. Otherwise: try `json_repair.loads`, fall back to `ast.literal_eval`, fall back to the raw string; then validate with `TypeAdapter(annotation)`. If validation fails and the annotation is a `dspy.Type` subclass, retry with the raw value so the type's own parser can run.

Other helpers in the same file you'll see in tracebacks:

- `format_field_value(field_info, value, assume_text=True)`: the inverse of parse, serializing a typed value for the prompt.
- `serialize_for_json(value)`: Pydantic-aware JSON serialization, used by `JSONAdapter` and `XMLAdapter`.
- `translate_field_type(field_info)`: generates the constraint string shown in the prompt ("greater than: 0").
- `get_field_description_string(fields)`: the field-list rendering.
- `find_enum_member(enum_cls, raw)`: resolves an enum by name or value.

### Custom type wrappers

Types adapters know how to render and parse beyond Python's standard ones. Each implements `format()`; some implement `parse_lm_response()` and `adapt_to_native_lm_feature()` for native LM hooks.

**`dspy.adapters.types.Type`**  
The base class. Subclass it (it's a `pydantic.BaseModel`) and implement `format()` to plug in a new type, returning a string or a list of `dspy.lm15` content parts. Adapters wrap the parts with `<<CUSTOM-TYPE-START-IDENTIFIER>>...<<END-IDENTIFIER>>` while rendering the field text, then expand the markers back into parts of the user message.

**`dspy.Image(source)`**

URL reference, data URI, bytes, or PIL image. `format()` returns one lm15 `ImagePart` (a URL reference or inline base64 data). Ordinary construction and adapter parsing never access the filesystem or network. Use `Image.from_path(path)` to read a local file or `Image.from_url(url, verify=...)` to download and base64-encode a remote resource. The constructor no longer accepts `download` or `verify`; use `Image(url)` for a non-downloading URL reference.

**`dspy.Audio(source)`**

A data URI, in-memory bytes, or array data; raw base64 must be passed as `Audio(data=..., audio_format=...)`. Renders as one lm15 `AudioPart`. Use `Audio.from_path(path)` or `Audio.from_url(url)` for resource loading.

**`dspy.File(file_data=None, file_id=None, filename=None)`**

Either in-memory bytes, a data URI, or a file ID (some providers preupload files and reference them by ID). Use `File.from_path(path)` to read a local file.

**`dspy.Code(code, language="python")`**  
Code with a class-level `language` parameter. `dspy.Code["java"]` produces a Code subclass typed for Java. `format()` returns the raw string with no wrapper or fencing.

**`dspy.History(messages)`**  
Conversation turns. When the adapter sees this type on a field, it expands the messages into real user/assistant messages instead of stuffing them into one field's value. Use this when you want the LM to see prior turns as messages.

**`dspy.Reasoning(content)`**  
String-like wrapper. When `lm.supports_reasoning` is true and native reasoning has not been explicitly disabled, `Reasoning.adapt_to_native_lm_feature()` enables native reasoning (defaulting to `reasoning_effort="low"` when no explicit reasoning or thinking option is set) and removes the field from the prompt signature; `parse_lm_response()` reads `ThinkingPart`s from the response (returning `None` if the provider returns no summary). When the LM does not support native reasoning, it falls back to a text field.

**`dspy.Tool(func, name=None, desc=None, args=None, arg_types=None, arg_desc=None)`**  
Wraps a Python callable and auto-introspects the function signature when `args`/`arg_types`/`arg_desc` are omitted. Used by `ReAct`, `RLM`, and `Flex`. See [Tools and MCP](tools.md) and [ReAct](react.md).

**`dspy.adapters.types.tool.ToolCalls.from_dict_list(...)`**  
The list of tool calls the LM produced, parsed from native function-calling responses.

**`dspy.adapters.types.Citations`**  
Declared as a default native response type. The field is always asked for in the prompt and parsed from the answer; when the provider also returns `CitationPart`s in the response, `parse_lm_response` takes those instead.

### Migrating resource loading in 3.3

In DSPy 3.3, constructing or validating `Image`, `Audio`, and `File` values no longer interprets locator-shaped strings as instructions to read a local file or fetch a remote URL. This keeps LM output parsing and other validation paths from implicitly granting access to the host. Resource loading now requires an explicit factory:

| Before 3.3 | 3.3 replacement | Behavior |
| --- | --- | --- |
| `Image(path)` | `Image.from_path(path)` | Read and embed a local image |
| `Image(url, download=True, verify=...)` | `Image.from_url(url, verify=...)` | Download and embed a remote image |
| `Image(url, download=False)` | `Image(url)` | Keep a non-downloading URL reference |
| `Image.from_url(url)` or `Image.from_url(url, download=False)` | `Image(url)` | Keep a non-downloading URL reference |
| `Audio(path)` | `Audio.from_path(path)` | Read and embed a local audio file |
| `Audio(url)` | `Audio.from_url(url)` | Download and embed remote audio |
| `File(path)` | `File.from_path(path)` | Read and embed a local file |
| `Image.from_file(path)` | `Image.from_path(path)` | Replace the removed alias |
| `Image.from_PIL(pil_image)` | `Image(pil_image)` | Replace the removed alias |
| `Audio.from_file(path)` | `Audio.from_path(path)` | Replace the removed alias |

Safe in-memory inputs such as data URIs, bytes, PIL images, audio arrays, and structured dictionaries remain supported. The `Image()` constructor's `download` and `verify` keywords were scheduled for removal in 3.4 and are now removed in 3.5. Passing either keyword raises `TypeError`, even with a false or `None` value. Remove both keywords to retain a URL reference, or migrate downloading calls to `Image.from_url(url, verify=...)`. The `verify` option remains supported on both `Image.from_url()` and `Audio.from_url()`.

`Image.from_file()`, `Image.from_PIL()`, and `Audio.from_file()` have been removed after their announced 3.4 removal deadline. Use the replacements in the table above; the old aliases are no longer callable.

`Image.from_url()` and `Audio.from_url()` perform synchronous, caller-initiated HTTP requests and follow redirects. They do not validate destinations against an SSRF allowlist, so applications must validate or allowlist URLs derived from untrusted input before calling them.

### Configuring which adapter to use

- **`dspy.configure(adapter=dspy.JSONAdapter())`:** process-wide default.
- **`with dspy.context(adapter=dspy.XMLAdapter()): ...`:** scoped override.
- **No automatic LM-based adapter selection.** Without an override, DSPy uses `XMLAdapter(use_native_function_calling=True)`. Native tool use depends on LM support, not a change of adapter. Some teleprompts (such as `BootstrapFinetune`) accept an `adapter` dict keyed by LM, so different LMs in a fine-tuning loop can use different adapters.

## Cross-links

- [Signatures in depth](signatures-in-depth.md): what the adapter consumes.
- [Settings and context()](settings-and-context.md): how `configure` and `context` propagate the adapter choice.
- [Tools and MCP](tools.md): `Tool` and `ToolCalls` are adapter-formatted but module-driven.
- [ReAct](react.md): how the structured-history agent loop presents history and tool calls to adapters.
