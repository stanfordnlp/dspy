import io
import re
import tokenize
from typing import Any, ClassVar

import pydantic
from pydantic import create_model

from dspy.adapters.types.base_type import Type


class Code(Type):
    """Code type in DSPy.

    This type is useful for code generation and code analysis.

    Example 1: dspy.Code as output type in code generation:

    ```python
    import dspy

    dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))


    class CodeGeneration(dspy.Signature):
        '''Generate python code to answer the question.'''

        question: str = dspy.InputField(description="The question to answer")
        code: dspy.Code["java"] = dspy.OutputField(description="The code to execute")


    predict = dspy.Predict(CodeGeneration)

    result = predict(question="Given an array, find if any of the two numbers sum up to 10")
    print(result.code)
    ```

    Example 2: dspy.Code as input type in code analysis:

    ```python
    import dspy
    import inspect

    dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))

    class CodeAnalysis(dspy.Signature):
        '''Analyze the time complexity of the function.'''

        code: dspy.Code["python"] = dspy.InputField(description="The function to analyze")
        result: str = dspy.OutputField(description="The time complexity of the function")


    predict = dspy.Predict(CodeAnalysis)


    def sleepsort(x):
        import time

        for i in x:
            time.sleep(i)
            print(i)

    result = predict(code=inspect.getsource(sleepsort))
    print(result.result)
    ```
    """

    code: str

    language: ClassVar[str] = "python"

    def format(self):
        return f"{self.code}"

    @pydantic.model_serializer()
    def serialize_model(self):
        """Override to bypass the <<CUSTOM-TYPE-START-IDENTIFIER>> and <<CUSTOM-TYPE-END-IDENTIFIER>> tags."""
        return self.format()

    @classmethod
    def description(cls) -> str:
        return (
            "Code represented in a string, specified in the `code` field. If this is an output field, the code "
            f"field should follow the markdown code block format, e.g. \n```{cls.language.lower()}\n{{code}}\n```"
            f"\nProgramming language: {cls.language}"
        )

    @pydantic.model_validator(mode="before")
    @classmethod
    def validate_input(cls, data: Any):
        if isinstance(data, cls):
            return data

        if isinstance(data, str):
            return {"code": _filter_code(data, cls.language)}

        if isinstance(data, dict):
            if "code" not in data:
                raise ValueError("`code` field is required for `dspy.Code`")
            if not isinstance(data["code"], str):
                raise ValueError(f"`code` field must be a string, but received type: {type(data['code'])}")
            return {"code": _filter_code(data["code"], cls.language)}

        raise ValueError(f"Received invalid value for `dspy.Code`: {data}")


def _filter_code(code: str, language: str = "python") -> str:
    """Extract code from markdown code blocks, stripping any language identifier."""
    # Protect quoted text before selecting a fence. Only Python uses inline
    # candidates; other languages retain line-delimited closing boundaries.
    opening = re.search(r"```([^\n]*)\n", code)
    if opening:
        content = code[opening.end() :]
        label = opening.group(1).strip().split()
        block_language = (label[0] if label else language).lower()
        is_python = block_language in {"python", "python3", "py"}
        literal_spans = []
        comment_spans = []
        # Quotes inside JavaScript regexes are not Python string delimiters.
        if block_language in {"javascript", "js", "jsx", "typescript", "ts", "tsx"}:
            comment_spans = _javascript_comment_spans(content)
        else:
            try:
                # Spaces preserve token positions without making the fences invalid Python tokens.
                masked = content.replace("```", "   ")
                for token in tokenize.generate_tokens(io.StringIO(masked).readline):
                    if tokenize.tok_name[token.type] in {"STRING", "COMMENT", "FSTRING_MIDDLE"}:
                        literal_spans.append((token.start, token.end))
            except (tokenize.TokenError, IndentationError):
                pass
        for fence in re.finditer("```", content):
            offset = fence.start()
            if any(start <= offset < end for start, end in comment_spans):
                continue
            line_start = content.rfind("\n", 0, offset) + 1
            position = (content.count("\n", 0, offset) + 1, offset - line_start)
            if any(start <= position < end for start, end in literal_spans):
                continue
            if not is_python:
                line_end = content.find("\n", offset)
                line_end = len(content) if line_end == -1 else line_end
                if content[line_start:offset].strip() or content[offset + 3 : line_end].strip():
                    continue
            return content[:offset].strip()

    # Retain permissive parsing for inline fences and same-line closing fences.
    # Case 1: format like:
    # ```python
    # {code_block}
    # ```
    regex_pattern = r"```(?:[^\n]*)\n(.*?)```"
    match = re.search(regex_pattern, code, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Case 2: ```<code>``` (no language, single-line)
    regex_pattern_simple = r"```(.*?)```"
    match = re.search(regex_pattern_simple, code, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback case
    return code


def _javascript_comment_spans(code: str) -> list[tuple[int, int]]:
    """Locate block comments while skipping quoted text and regex literals."""
    tokens = re.compile(
        r"(?P<comment>/\*.*?(?:\*/|\Z))|(?P<line>//[^\r\n]*)"
        r'|(?P<literal>"(?:\\[\s\S]|[^"\\\r\n])*"|\'(?:\\[\s\S]|[^\'\\\r\n])*\'|`(?:\\[\s\S]|[^`\\])*`)'
        r"|(?P<regex>/(?![/*])(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\[\r\n])+/[a-z]*)"
        r"|(?P<word>[\w$]+)|(?P<other>\S)",
        re.DOTALL,
    )
    spans = []
    offset = 0
    expression_start = True
    previous_word = ""
    control_parentheses = []
    while match := tokens.search(code, offset):
        offset = match.end()
        kind = match.lastgroup
        value = match.group()
        if kind == "comment":
            spans.append(match.span())
            continue
        if kind == "line":
            continue
        if kind == "regex" and not expression_start:
            # A division operator must not consume the slash opening a later comment.
            offset = match.start() + 1
            expression_start = True
        elif kind == "word":
            expression_start = value in {
                "return",
                "throw",
                "case",
                "yield",
                "await",
                "typeof",
                "void",
                "delete",
                "in",
                "of",
                "else",
                "do",
            }
            previous_word = value
            continue
        elif kind == "other":
            if value == "(":
                control_parentheses.append(previous_word in {"if", "while", "for", "with", "switch", "catch"})
                expression_start = True
            elif value == ")":
                expression_start = control_parentheses.pop() if control_parentheses else False
            else:
                expression_start = value != "]"
        else:
            expression_start = False
        previous_word = ""
    return spans


# Patch __class_getitem__ directly on the class to support dspy.Code["python"] syntax
def _code_class_getitem(cls, language):
    code_with_language_cls = create_model(f"{cls.__name__}_{language}", __base__=cls)
    code_with_language_cls.language = language
    return code_with_language_cls


Code.__class_getitem__ = classmethod(_code_class_getitem)
