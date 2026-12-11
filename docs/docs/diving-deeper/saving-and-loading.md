# Saving and loading

## Intent

Saving a DSPy program preserves the replaceable learned state an optimizer produced (rewritten signature instructions, few-shot demos, `Flex` module source, and optional LM config) separately from your stable Python interface and runtime credentials (see [Principles of AI programming](../why-dspy/principles.md)). There are two paths: save state alone and reload it into a freshly instantiated program, or pickle the whole program so the loading side does not need your class definitions.

Read this when you're shipping an optimized program to another team, version-controlling optimizer output, or figuring out why a `.json` save loads directly while a `.pkl` or full-program save requires `allow_pickle=True`.

## Design decisions

### 1. Two paths: state-only and full-program

State-only saves the optimizer's output (demos, signature instructions, `Flex` code, LM config) and assumes the loading side has your class definitions. Full-program saves the whole module via cloudpickle, so the loader does not need to import your code. Use state-only by default; reach for full-program when shipping to a process without your source.

### 2. JSON by default

State-only saves to JSON when the path ends in `.json`. It is human-readable, diff-friendly in version control, and has no code-execution risk on load. The `.pkl` state form exists for state that does not serialize cleanly to JSON (such as custom objects in demos), though JSON is the default choice.

### 3. `save_program=True` exists for the "no class on the loading side" case

When the loader does not have your `class HaikuEnsemble(dspy.Module)` definition available (a different repo, team, or service), full-program mode bundles the class with the state. The loader calls `dspy.load(path, allow_pickle=True)` and gets a usable module back without importing your code. Because cloudpickle executes Python on load, only load files from sources you trust.

### 4. `allow_pickle` is deliberate friction

Loading any pickle (state `.pkl` or full-program directory) requires `allow_pickle=True`. The default is `False` so a caller cannot silently execute code from an untrusted file.

### 5. `allow_unsafe_lm_state` strips endpoints and blocks custom LM/engine classes by default

When loading state, three LM-config keys (`api_base`, `base_url`, and `model_list`) are stripped and custom serialized `BaseLM` or `Engine` subclasses are refused unless you pass `allow_unsafe_lm_state=True`. A saved program may reference an internal endpoint or custom class that the loading side should not call or import blindly.

### 6. API keys are never serialized

`LM.dump_state` excludes `api_key` from saved kwargs, with no flag to opt back in. Configure credentials fresh on the loading side.

### 7. `load_state` is transactional

When you call `Module.load_state(state)`, DSPy runs the load against a deep copy of the module first and only commits the change if the trial succeeds. If a state file is corrupt or incompatible, the live module stays untouched.

### 8. Callbacks and history are excluded from saved state

Both are runtime-only: callbacks are per-process hooks and history is a growing log of LM calls. They are dropped in `__getstate__` so they do not bloat saved files. Re-register callbacks after loading; history starts fresh.

### 9. Metadata sits in a separate file

When you save a full program, the directory contains `program.pkl` and `metadata.json`. The metadata file holds dependency versions (Python, DSPy, cloudpickle) so you can inspect them without unpickling. State-only JSON saves embed the same metadata under a `"metadata"` key.

### 10. Version mismatches warn, don't block

Loading a program saved under an older DSPy logs a warning with the version delta and proceeds. Treat the warning as a prompt to check release notes and re-evaluate on your held-out test set.

### 11. `modules_to_serialize` embeds user-defined classes by value

By default, cloudpickle serializes user classes by import path (`mymodule.MyClass`). If the loading side cannot import `mymodule`, loading fails. Passing `modules_to_serialize=[MyClass.__module__]` (or the module object) registers it with `cloudpickle.register_pickle_by_value`, embedding the class code in the pickle.

## API walkthrough

Grouped by what you're trying to do.

### Saving

Three call shapes; the path's suffix (or lack of one) chooses the mode.

**`Module.save("path.json")`**  
State-only JSON. Writes `Module.dump_state(json_mode=True)` plus a `metadata` block of dependency versions, pretty-printed via `orjson`.

**`Module.save("path.pkl")`**  
State-only PKL. Cloudpickle of the same state dict for objects that do not round-trip through JSON. Logs a warning noting that loading requires `allow_pickle=True`.

**`Module.save("path/", save_program=True)`**  
Full program. Writes `program.pkl` (cloudpickle of `self`) and `metadata.json` (dependency versions) into the directory. Passing a path with a file suffix raises `ValueError`. Creates the directory if it does not exist.

**`modules_to_serialize=[...]` (full-program mode only)**  
Registers each entry with `cloudpickle.register_pickle_by_value` before pickling. Pass the modules that define your custom `Module` subclasses when the loader cannot import them.

### Loading

Two entry points, matching the two save modes.

**`Module.load(path, allow_pickle=False, allow_unsafe_lm_state=False)`**  
Loads state into an existing module instance. Instantiate the program the same way you built it, then call `.load()`. JSON paths load directly; `.pkl` paths require `allow_pickle=True`. `allow_unsafe_lm_state=True` preserves `api_base`, `base_url`, and `model_list` and permits importing custom LM or engine classes.

```python
program = HaikuEnsemble(n=5)        # same construction as when saved
program.load("haiku_ensemble.json") # state slots in
```

**`dspy.load(path, allow_pickle=False)`**  
Loads a full-program directory and returns the rehydrated module with no prior instantiation. Always requires `allow_pickle=True` in practice because full-program loading unpickles `program.pkl`.

```python
program = dspy.load("haiku_ensemble/", allow_pickle=True)
```

### Underlying state surface

`Module.save` / `Module.load` are the user-facing pair; these methods define what round-trips underneath.

**`Module.dump_state(json_mode=True)` → `dict`**  
Returns `{name: parameter.dump_state(...)}` for every named parameter in the tree. `json_mode=True` forces JSON-serializable shapes; `False` allows pickle-only objects through.

**`Module.load_state(state, *, allow_unsafe_lm_state=False)`**  
Applies a state dict transactionally by running a trial load on a deep copy first. Failure leaves the live module unchanged.

**`Predict.dump_state(json_mode=True)`**  
A single predictor's state: `{"traces": [...], "train": [...], "demos": [...], "signature": {...}, "lm": {...}}`. Demos are serialized recursively to plain dicts.

**`Signature.dump_state()`**  
`{"instructions": str, "fields": [{"prefix": str, "description": str}, ...]}`. Field names and types stay on the live Signature class and are preserved on load.

**`LM.dump_state()`**  
Model name, `model_type`, cache flag, retry count, kwargs (minus `api_key`), and fine-tuning fields. `api_key` is always omitted.

### Security flags

Two flags, two different concerns.

**`allow_pickle=False` (default)**  
Refuses to load any `.pkl` file or full-program directory because unpickling can execute arbitrary code. Applies to both `Module.load` and `dspy.load`.

**`allow_unsafe_lm_state=False` (default)**  
Drops `api_base`, `base_url`, and `model_list` from loaded LM config and refuses to import custom serialized `BaseLM` or `Engine` classes. Pass `True` only for trusted state files when you want original endpoints or custom classes restored.

API keys are never restored by either flag. Configure credentials fresh on the loading side.

### Metadata and versioning

Every save records dependency versions (Python, DSPy, cloudpickle). Full-program saves write them to `metadata.json` next to `program.pkl`; state-only saves embed them under `"metadata"`. On load, a version mismatch logs a warning and proceeds.

## Cross-links

- [Modules: composing your own](modules.md): `Module.save` and `Module.load` inherit from `BaseModule` and use the same tree-walk optimizers use.
- [Signatures in depth](signatures-in-depth.md): `Signature.dump_state` and `Signature.load_state` carry rewritten instructions across saves.
- [Settings and `context()`](settings-and-context.md): `dspy.settings.save` and `dspy.load_settings` provide the parallel surface for settings.
