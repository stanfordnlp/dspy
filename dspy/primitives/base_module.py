import copy
import json
import logging
from collections import deque
from collections.abc import Generator
from pathlib import Path

import cloudpickle

from dspy.utils.json_utils import dumps
from dspy.utils.pickle_by_value import serialize_by_value
from dspy.utils.saving import get_dependency_versions

# NOTE: Note: It's important (temporary decision) to maintain named_parameters that's different in behavior from
# named_sub_modules for the time being.


logger = logging.getLogger(__name__)


def _with_copied_modules(value, memo):
    if isinstance(value, BaseModule) or id(value) in memo:
        return memo.get(id(value), value)
    if type(value) is list:
        copied = memo[id(value)] = []
        copied.extend(_with_copied_modules(item, memo) for item in value)
        return copied
    if type(value) is dict:
        copied = memo[id(value)] = {}
        copied.update((key, _with_copied_modules(item, memo)) for key, item in value.items())
        return copied
    if type(value) is tuple:
        return tuple(_with_copied_modules(item, memo) for item in value)
    return value


class BaseModule:
    _frozen = None  # Legacy programs used _compiled to protect nested modules.

    def __init__(self):
        pass

    def named_parameters(self):
        """Return parameters available to optimizers, skipping precompiled submodules."""
        return self._named_parameters(skip=lambda m: m._compiled and m._frozen is None)

    def _named_parameters(self, *, skip):
        import dspy
        from dspy.predict.parameter import Parameter

        visited = set()
        named_parameters = []

        def add_parameter(param_name, param_value):
            if isinstance(param_value, Parameter):
                if id(param_value) not in visited:
                    visited.add(id(param_value))
                    named_parameters.append((param_name, param_value))

            elif isinstance(param_value, dspy.Module):
                if skip and skip(param_value):
                    return
                for sub_name, param in param_value._state_parameters(skip=skip):
                    add_parameter(f"{param_name}.{sub_name}", param)

        if isinstance(self, Parameter):
            add_parameter("self", self)

        for name, value in self.__dict__.items():
            if isinstance(value, (Parameter, dspy.Module)):
                add_parameter(name, value)

            elif isinstance(value, (list, tuple)):
                for idx, item in enumerate(value):
                    add_parameter(f"{name}[{idx}]", item)

            elif isinstance(value, dict):
                for key, item in value.items():
                    add_parameter(f"{name}['{key}']", item)

        return named_parameters

    def named_sub_modules(self, type_=None, skip_compiled=False) -> Generator[tuple[str, "BaseModule"], None, None]:
        """Find all sub-modules in the module, as well as their names.

        Say `self.children[4]['key'].sub_module` is a sub-module. Then the name will be
        `children[4]['key'].sub_module`. But if the sub-module is accessible at different
        paths, only one of the paths will be returned.
        """
        if type_ is None:
            type_ = BaseModule

        queue = deque([("self", self)])
        seen = {id(self)}

        def add_to_queue(name, item):
            if id(item) not in seen:
                seen.add(id(item))
                queue.append((name, item))

        while queue:
            name, item = queue.popleft()

            if isinstance(item, type_):
                yield name, item

            if isinstance(item, BaseModule):
                if skip_compiled and getattr(item, "_compiled", False):
                    continue
                for sub_name, sub_item in item.__dict__.items():
                    add_to_queue(f"{name}.{sub_name}", sub_item)

            elif isinstance(item, (list, tuple)):
                for i, sub_item in enumerate(item):
                    add_to_queue(f"{name}[{i}]", sub_item)

            elif isinstance(item, dict):
                for key, sub_item in item.items():
                    add_to_queue(f"{name}[{key}]", sub_item)

    def parameters(self):
        return [param for _, param in self.named_parameters()]

    def deepcopy(self):
        """Deep copy the module.

        This is a tweak to the default python deepcopy that only deep copies `self.parameters()`, and for other
        attributes, we just do the shallow copy.
        """
        return self._deepcopy({})

    def _deepcopy(self, memo):
        if id(self) in memo:
            return memo[id(self)]
        try:
            # A failed deepcopy leaves partial objects in its memo.
            local = memo.copy()
            result = copy.deepcopy(self, local)
            memo.update(local)
            return result
        except Exception:
            pass

        # Create an empty instance.
        new_instance = self.__class__.__new__(self.__class__)
        memo[id(self)] = new_instance
        # Copy modules inside containers before a shallow fallback can split aliases.
        for _, child in self.named_sub_modules():
            child._deepcopy(memo)
        for attr, value in self.__dict__.items():
            if isinstance(value, BaseModule):
                setattr(new_instance, attr, value._deepcopy(memo))
            else:
                try:
                    local = memo.copy()
                    setattr(new_instance, attr, copy.deepcopy(value, local))
                    memo.update(local)
                except Exception:
                    logging.warning(
                        f"Failed to deep copy attribute '{attr}' of {self.__class__.__name__}, "
                        "falling back to shallow copy or reference copy."
                    )
                    if type(value) in (list, tuple, dict):
                        # Rebuild containers so they hold the module copies made above.
                        setattr(new_instance, attr, _with_copied_modules(value, memo))
                        continue
                    try:
                        # Fallback to shallow copy if deep copy fails
                        setattr(new_instance, attr, copy.copy(value))
                    except Exception:
                        # If even the shallow copy fails, we just copy over the reference.
                        setattr(new_instance, attr, value)

        return new_instance

    def reset_copy(self):
        """Deep copy the module and reset all parameters."""
        new_instance = self.deepcopy()

        for param in new_instance.parameters():
            param.reset()

        return new_instance

    def _state_parameters(self, *, skip=None):
        # Custom modules own their parameter names and selection.
        if type(self).named_parameters is not BaseModule.named_parameters:
            return self.named_parameters()
        return self._named_parameters(skip=skip)

    def dump_state(self, json_mode=True):
        return {name: param.dump_state(json_mode=json_mode) for name, param in self._state_parameters()}

    def load_state(self, state, *, allow_unsafe_lm_state=False):
        from dspy import Module

        trial = self.deepcopy()
        parameters = dict(self._state_parameters())
        trial_parameters = dict(trial._state_parameters())
        if parameters.keys() - state.keys():
            # Older checkpoints omitted precompiled children. Require the exact legacy layout.
            legacy = dict(self._state_parameters(skip=lambda m: m._compiled))
            if legacy.keys() == state.keys() - {"metadata"}:
                parameters = legacy
                trial_parameters = dict(trial._state_parameters(skip=lambda m: m._compiled))

        def _apply(targets):
            for name in parameters:
                param = targets[name]
                if isinstance(param, Module):
                    param.load_state(state[name], allow_unsafe_lm_state=allow_unsafe_lm_state)
                else:
                    param.load_state(state[name])

        # Validate the same paths even when deepcopy's fallback splits shared parameters.
        _apply(trial_parameters)
        _apply(parameters)

    def save(self, path, save_program=False, modules_to_serialize=None):
        """Save the module.

        Save the module to a directory or a file. There are two modes:
        - `save_program=False`: Save only the state of the module to a json or pickle file, based on the value of
            the file extension.
        - `save_program=True`: Save the whole module to a directory via cloudpickle, which contains both the state and
            architecture of the model.

        If `save_program=True` and `modules_to_serialize` are provided, it will register those modules for serialization
        with cloudpickle's `register_pickle_by_value`. This causes cloudpickle to serialize the module by value rather
        than by reference, ensuring the module is fully preserved along with the saved program. This is useful
        when you have custom modules that need to be serialized alongside your program. If None, then no modules
        will be registered for serialization.

        We also save the dependency versions, so that the loaded model can check if there is a version mismatch on
        critical dependencies or DSPy version.

        Args:
            path (str): Path to the saved state file, which should be a .json or .pkl file when `save_program=False`,
                and a directory when `save_program=True`.
            save_program (bool): If True, save the whole module to a directory via cloudpickle, otherwise only save
                the state.
            modules_to_serialize (list): A list of modules to serialize with cloudpickle's `register_pickle_by_value`.
                If None, then no modules will be registered for serialization.

        """
        metadata = {}
        metadata["dependency_versions"] = get_dependency_versions()
        path = Path(path)

        if save_program:
            if path.suffix:
                raise ValueError(
                    f"`path` must point to a directory without a suffix when `save_program=True`, but received: {path}"
                )
            if path.exists() and not path.is_dir():
                raise NotADirectoryError(f"The path '{path}' exists but is not a directory.")

            if not path.exists():
                # Create the directory (and any parent directories)
                path.mkdir(parents=True)
            logger.warning("Loading untrusted .pkl files can run arbitrary code, which may be dangerous. To avoid "
                          'this, prefer saving using json format using module.save("module.json").')
            try:
                with serialize_by_value(modules_to_serialize), open(path / "program.pkl", "wb") as f:
                    cloudpickle.dump(self, f)
            except Exception as e:
                raise RuntimeError(
                    f"Saving failed with error: {e}. Please remove the non-picklable attributes from your DSPy program, "
                    "or consider using state-only saving by setting `save_program=False`."
                )
            with open(path / "metadata.json", "wb") as f:
                f.write((dumps(metadata, indent=2) + "\n").encode())

            return

        if path.suffix == ".json":
            state = self.dump_state()
            state["metadata"] = metadata
            try:
                with open(path, "wb") as f:
                    f.write((dumps(state, indent=2) + "\n").encode())
            except Exception as e:
                raise RuntimeError(
                    f"Failed to save state to {path} with error: {e}. Your DSPy program may contain non "
                    "json-serializable objects, please consider saving the state in .pkl by using `path` ending "
                    "with `.pkl`, or saving the whole program by setting `save_program=True`."
                )
        elif path.suffix == ".pkl":
            logger.warning("Loading untrusted .pkl files can run arbitrary code, which may be dangerous. To avoid "
                          'this, prefer saving using json format using module.save("module.json").')
            state = self.dump_state(json_mode=False)
            state["metadata"] = metadata
            with open(path, "wb") as f:
                cloudpickle.dump(state, f)
        else:
            raise ValueError(f"`path` must end with `.json` or `.pkl` when `save_program=False`, but received: {path}")

    def load(self, path, allow_pickle=False, allow_unsafe_lm_state=False):
        """Load the saved module. You may also want to check out dspy.load, if you want to
        load an entire program, not just the state for an existing program.

        Args:
            path (str): Path to the saved state file, which should be a .json or a .pkl file
            allow_pickle (bool): If True, allow loading .pkl files, which can run arbitrary code.
                This is dangerous and should only be used if you are sure about the source of the file and in a trusted environment.
            allow_unsafe_lm_state (bool): If True, preserves unsafe LM endpoint keys (e.g.,
                `api_base`, `base_url`, and `model_list`) from loaded state and allows importing custom LM classes.
                Enable only for trusted files.
        """
        path = Path(path)

        if path.suffix == ".json":
            with open(path, "rb") as f:
                state = json.loads(f.read())
        elif path.suffix == ".pkl":
            if not allow_pickle:
                raise ValueError("Loading .pkl files can run arbitrary code, which may be dangerous. Prefer "
                                 "saving with .json files if possible. Set `allow_pickle=True` "
                                 "if you are sure about the source of the file and in a trusted environment.")
            with open(path, "rb") as f:
                state = cloudpickle.load(f)
        else:
            raise ValueError(f"`path` must end with `.json` or `.pkl`, but received: {path}")

        dependency_versions = get_dependency_versions()
        saved_dependency_versions = state["metadata"]["dependency_versions"]
        for key, saved_version in saved_dependency_versions.items():
            if dependency_versions[key] != saved_version:
                logger.warning(
                    f"There is a mismatch of {key} version between saved model and current environment. "
                    f"You saved with `{key}=={saved_version}`, but now you have "
                    f"`{key}=={dependency_versions[key]}`. This might cause errors or performance downgrade "
                    "on the loaded model, please consider loading the model in the same environment as the "
                    "saving environment."
                )
        self.load_state(state, allow_unsafe_lm_state=allow_unsafe_lm_state)
