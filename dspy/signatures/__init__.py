from typing import TYPE_CHECKING

from dspy._lazy import exports

if TYPE_CHECKING:
    from dspy.signatures.field import InputField, OldField, OldInputField, OldOutputField, OutputField
    from dspy.signatures.signature import Signature, SignatureMeta, ensure_signature, infer_prefix, make_signature

__all__, __getattr__, __dir__ = exports(
    globals(),
    {
        "dspy.signatures.field": "InputField OutputField OldField OldInputField OldOutputField",
        "dspy.signatures.signature": "SignatureMeta Signature infer_prefix ensure_signature make_signature",
    },
    submodules="field signature utils",
)
