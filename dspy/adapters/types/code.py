import io
import re
import tokenize
from typing import Any, ClassVar

import pydantic
import regex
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
        protected_spans = []
        # Quotes inside JavaScript regexes are not Python string delimiters.
        if block_language in {"javascript", "js", "jsx", "typescript", "ts", "tsx"}:
            protected_spans = _javascript_protected_spans(
                content, jsx=block_language in {"jsx", "tsx"}, tsx=block_language == "tsx"
            )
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
            if any(start <= offset < end for start, end in protected_spans):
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


def _javascript_protected_spans(code: str, jsx: bool = False, tsx: bool = False) -> list[tuple[int, int]]:
    """Locate block comments and JSX text, skipping quoted text and regex literals."""
    tokens = re.compile(
        r"(?P<comment>/\*.*?(?:\*/|\Z))|(?P<line>//[^\r\n]*)"
        r'|(?P<literal>"(?:\\[\s\S]|[^"\\\r\n])*"|\'(?:\\[\s\S]|[^\'\\\r\n])*\'|`(?:\\[\s\S]|[^`\\])*`)'
        r"|(?P<regex>/(?![/*])(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\[\r\n])+/[a-z]*)"
        r"|(?P<word>[\w$]+)|(?P<other>\S)",
        re.DOTALL,
    )
    identifier_start = r"[$_\p{ID_Start}]"
    identifier_part = r"[$_\u200c\u200d\p{ID_Continue}]"
    unicode_escape = r"\\u(?:[0-9a-fA-F]{4}|\{[0-9a-fA-F]{1,6}\})"
    identifier = rf"(?:{identifier_start}|{unicode_escape})(?:{identifier_part}|{unicode_escape})*"
    identifier_end = rf"(?!{identifier_part}|\\u)"
    tag_name = rf"{identifier_start}(?:{identifier_part}|[.:-])*"
    jsx_open = regex.compile(rf"<(?:{tag_name}(?=[\s/>])|(?=>))")
    jsx_close = regex.compile(rf"</(?:{tag_name})?\s*>")
    trivia = r"(?:\s|/\*[\s\S]*?\*/|//[^\r\n]*(?:\r?\n|$))"
    generic_prefix = regex.compile(
        rf"<(?:const{trivia}+{identifier}{identifier_end}|{identifier}{identifier_end}{trivia}*(?:[,=]|extends{identifier_end}))"
    )
    # TSX generic arrows and JSX tags share the same opening angle bracket.
    # Balanced headers distinguish nested type arguments and default expressions.
    generic_arrow = regex.compile(
        r'(?P<types><(?:(?&quoted)|(?&types)|=>|[^<>"\'`/]|/(?![/*]))*+>)\s*'
        r'(?P<params>\((?:(?&quoted)|(?&params)|[^()"\'`/]|/(?![/*]))*+\))'
        r"(?:\s*:\s*(?:(?&quoted)|(?&params)|(?&braces)|(?&brackets)|(?&types)"
        r'|(?!(?:=>|\r?\n[ \t]*`{3,}))[^(){}\[\]<>"\'`/]|/(?![/*]))*+)?\s*=>'
        r'(?(DEFINE)(?P<quoted>"(?:\\[\s\S]|[^"\\])*"|\'(?:\\[\s\S]|[^\'\\])*\'|`(?:\\[\s\S]|[^`\\])*`'
        r"|/\*.*?\*/|//[^\r\n]*|/(?![/*])(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\[\r\n])+/[a-z]*))"
        r'(?(DEFINE)(?P<braces>\{(?:(?&quoted)|(?&braces)|[^{}"\'`/]|/(?![/*]))*+\})'
        r'(?P<brackets>\[(?:(?&quoted)|(?&brackets)|[^\[\]"\'`/]|/(?![/*]))*+\]))',
        regex.DOTALL,
    )
    spans = []
    offset = 0
    expression_start = True
    previous_word = ""
    control_parentheses = []
    # JSX text and embedded JavaScript expressions have separate delimiter rules.
    contexts: list[tuple[str, int]] = [("js", 0)]
    while offset < len(code):
        context, depth = contexts[-1]
        if context == "tag":
            start = offset
            if code[offset] in {"'", '"'}:
                end = code.find(code[offset], offset + 1)
                offset = end + 1 if end != -1 else len(code)
            elif code[offset] == "{":
                offset += 1
                contexts.append(("js", 1))
                expression_start = True
                previous_word = ""
            elif code.startswith("/>", offset):
                offset += 2
                contexts.pop()
                expression_start = False
            elif code[offset] == ">":
                offset += 1
                contexts[-1] = ("jsx", 0)
            else:
                offset += 1
            spans.append((start, offset))
            continue
        if context == "jsx":
            marker = re.search(r"[<{]", code[offset:])
            end = offset + marker.start() if marker else len(code)
            spans.append((offset, end))
            if marker is None:
                break
            offset = end
            opening_tag = jsx_open.match(code, offset)
            closing_tag = jsx_close.match(code, offset)
            if opening_tag:
                spans.append(opening_tag.span())
                offset = opening_tag.end()
                contexts.append(("tag", 0))
            elif closing_tag:
                spans.append(closing_tag.span())
                offset = closing_tag.end()
                contexts.pop()
                expression_start = False
            elif code[offset] == "{":
                offset += 1
                contexts.append(("js", 1))
                expression_start = True
                previous_word = ""
            else:
                offset += 1
            continue
        match = tokens.search(code, offset)
        if match is None:
            break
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
            previous_word = "for" if value == "await" and previous_word == "for" else value
            continue
        elif kind == "other":
            if jsx and value == "<" and expression_start:
                tag = jsx_open.match(code, match.start())
                is_generic_arrow = (
                    tsx and generic_prefix.match(code, match.start()) and generic_arrow.match(code, match.start())
                )
                if tag and not is_generic_arrow:
                    spans.append(tag.span())
                    offset = tag.end()
                    contexts.append(("tag", 0))
                    expression_start = False
                    previous_word = ""
                    continue
            if depth and value in {"{", "}"}:
                depth += 1 if value == "{" else -1
                contexts[-1] = ("js", depth)
                if depth == 0:
                    contexts.pop()
                    expression_start = False
                    previous_word = ""
                    continue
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
