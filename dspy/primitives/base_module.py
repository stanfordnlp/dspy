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


# Where a module's state has the libraries it declares, by attribute path: a name no parameter has.
_LIBRARIES = "__libraries__"


class BaseModule:
    def __init__(self):
        pass

    def named_parameters(self):
        """
        Unlike PyTorch, handles (non-recursive) lists of parameters too.
        """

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
                # When a sub-module is pre-compiled, keep it frozen.
                if not getattr(param_value, "_compiled", False):
                    for sub_name, param in param_value.named_parameters():
                        add_parameter(f"{param_name}.{sub_name}", param)

        if isinstance(self, Parameter):
            add_parameter("self", self)

        for name, value in self.__dict__.items():
            if isinstance(value, Parameter):
                add_parameter(name, value)

            elif isinstance(value, dspy.Module):
                # When a sub-module is pre-compiled, keep it frozen.
                if not getattr(value, "_compiled", False):
                    for sub_name, param in value.named_parameters():
                        add_parameter(f"{name}.{sub_name}", param)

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
        try:
            # If the instance itself is copyable, we can just deep copy it.
            # Otherwise we will have to create a new instance and copy over the attributes one by one.
            return copy.deepcopy(self)
        except Exception:
            pass

        # Create an empty instance.
        new_instance = self.__class__.__new__(self.__class__)
        # Set attribuetes of the copied instance.
        for attr, value in self.__dict__.items():
            if isinstance(value, BaseModule):
                setattr(new_instance, attr, value.deepcopy())
            else:
                try:
                    # Try to deep copy the attribute
                    setattr(new_instance, attr, copy.deepcopy(value))
                except Exception:
                    logging.warning(
                        f"Failed to deep copy attribute '{attr}' of {self.__class__.__name__}, "
                        "falling back to shallow copy or reference copy."
                    )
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

    def named_libraries(self, skip_compiled=True):
        """The ``dspy.Libraries`` attributes of this module and its sub-modules, by attribute path.

        They are saved with the module's state and checked when it is loaded. A ``dspy.Flex`` inside this module saves
        its own, so they are not listed here. Neither are those of pre-compiled sub-modules, which a state leaves out,
        unless ``skip_compiled`` is false."""
        from dspy.primitives.libraries import Libraries

        return [
            (f"{prefix}{name}", value)
            for prefix, module in self._library_owners(skip_compiled)
            for name, value in module.__dict__.items()
            if isinstance(value, Libraries)
        ]

    def _library_owners(self, skip_compiled=True):
        """This module and the sub-modules whose libraries its state holds, by path prefix (``""``, ``"quote."``,
        ``"steps[0]."``), walked as ``named_parameters`` walks them: not inside a leaf module, which saves its own, or,
        with ``skip_compiled``, a pre-compiled one, which is kept frozen."""
        import dspy
        from dspy.predict.parameter import Parameter

        if isinstance(self, Parameter):
            return []
        owners = [("", self)]

        def add(name, value):
            if isinstance(value, dspy.Module) and not isinstance(value, Parameter):
                # When a sub-module is pre-compiled, keep it frozen.
                if not (skip_compiled and getattr(value, "_compiled", False)):
                    owners.extend((f"{name}.{prefix}", module) for prefix, module in value._library_owners(skip_compiled))

        for name, value in self.__dict__.items():
            if isinstance(value, (list, tuple)):
                for idx, item in enumerate(value):
                    add(f"{name}[{idx}]", item)
            elif isinstance(value, dict):
                for key, item in value.items():
                    add(f"{name}['{key}']", item)
            else:
                add(name, value)

        return owners

    def dump_state(self, json_mode=True):
        state = {name: param.dump_state(json_mode=json_mode) for name, param in self.named_parameters()}
        if declared := {name: libraries.declaration() for name, libraries in self.named_libraries() if libraries}:
            state[_LIBRARIES] = declared
        return state

    def _check_libraries(self, state):
        """Refuse a saved ``state`` whose modules were written against other libraries than they declare, including a
        module that no longer has the attribute its libraries were saved under."""
        from dspy.primitives.libraries import Libraries

        recorded = state.get(_LIBRARIES) or {}
        for prefix, module in self._library_owners():
            declared = {
                f"{prefix}{name}": value.declaration() for name, value in vars(module).items() if isinstance(value, Libraries)
            }
            dropped = [key for key in recorded if key.startswith(prefix) and key[len(prefix) :].isidentifier()]
            for key in dict.fromkeys([*declared, *dropped]):
                saved, now = recorded.get(key, []), declared.get(key, [])
                if sorted(saved) != sorted(now):
                    raise ValueError(
                        f"{key}: this program was saved with the libraries {saved or 'none'}, and the module declares "
                        f"{now or 'none'}. Libraries are part of the task: declare the same, or optimize the module "
                        "again."
                    )

    def _library_records(self, skip_compiled=True):
        """For each module that declares libraries, what they are in this environment: the Python version, the
        versions of the packages they reach, hashes of the project's own files they reach (``libraries.describe``),
        and hashes of their wheels. Saved with a program, so that loading it can tell what changed since. A program
        saved whole holds its pre-compiled sub-modules too, a state does not."""
        from dspy.primitives import libraries

        records = {}
        for name, declared in self.named_libraries(skip_compiled):
            if not declared:
                continue
            try:
                contents = [libraries.wheel_contents(wheel) for wheel in declared.wheels]
                from_wheels = {top for _, tops, _ in contents for top in tops}
                specs = [spec for spec in declared.specs if libraries.module_of(spec).split(".")[0] not in from_wheels]
                record = json.loads(libraries.describe(specs, [need for _, _, needs in contents for need in needs]))
                record["wheels"] = {wheel.name: libraries.wheel_digest(wheel) for wheel in declared.wheels}
            except Exception:  # what this environment cannot describe, a load cannot compare
                logger.debug("%s: could not record its libraries", name, exc_info=True)
                continue
            records[name] = record
        return records

    def _warn_of_library_changes(self, records, skip_compiled=True):
        """Warn of what changed in the libraries of each module that ``records`` (``_library_records``) lists."""
        from dspy.primitives import libraries

        declared = dict(self.named_libraries(skip_compiled))
        for name, record in (records or {}).items():
            if name not in declared:
                continue
            try:
                found = json.loads(libraries.verify(record))
                changes = libraries.differences(record, found["python"], found["versions"], found["hashes"])
                changes += libraries.wheel_changes(record.get("wheels") or {}, declared[name].wheels)
            except Exception:  # a record that cannot be read: nothing to tell
                logger.debug("%s: could not compare its libraries", name, exc_info=True)
                continue
            if changes:
                logger.warning(
                    "%s: this program was saved with other versions of its libraries (%s). It may behave differently: "
                    "run your evaluation again, or optimize it again.",
                    name,
                    "; ".join(changes),
                )

    def load_state(self, state, *, allow_unsafe_lm_state=False):
        from dspy import Module

        self._check_libraries(state)  # before anything is loaded

        def _apply(module):
            for name, param in module.named_parameters():
                if isinstance(param, Module):
                    param.load_state(state[name], allow_unsafe_lm_state=allow_unsafe_lm_state)
                else:
                    param.load_state(state[name])

        _apply(self.deepcopy())  # trial run raises before self is touched
        _apply(self)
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
        if records := self._library_records(skip_compiled=not save_program):
            metadata["libraries"] = records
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
        self._warn_of_library_changes(state["metadata"].get("libraries"))
