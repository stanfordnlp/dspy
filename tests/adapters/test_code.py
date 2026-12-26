import inspect

import pydantic
import pytest

import dspy


def test_code_validate_input():
    # Create a `dspy.Code` instance with valid code.
    code = dspy.Code["python"](code="print('Hello, world!')")
    assert code.code == "print('Hello, world!')"

    with pytest.raises(ValueError):
        # Try to create a `dspy.Code` instance with invalid type.
        dspy.Code["python"](code=123)

    def foo(x):
        return x + 1

    code_source = inspect.getsource(foo)
    code = dspy.Code["python"](code=code_source)

    assert code.code == code_source


def test_code_in_nested_type():
    class Wrapper(pydantic.BaseModel):
        code: dspy.Code

    code = dspy.Code(code="print('Hello, world!')")
    wrapper = Wrapper(code=code)
    assert wrapper.code.code == "print('Hello, world!')"


def test_code_with_language():
    java_code = dspy.Code["java"](code="System.out.println('Hello, world!');")
    assert java_code.code == "System.out.println('Hello, world!');"
    assert java_code.language == "java"
    assert "Programming language: java" in java_code.description()

    cpp_code = dspy.Code["cpp"](code="std::cout << 'Hello, world!' << std::endl;")
    assert cpp_code.code == "std::cout << 'Hello, world!' << std::endl;"
    assert cpp_code.language == "cpp"
    assert "Programming language: cpp" in cpp_code.description()


def test_code_parses_from_dirty_code():
    dirty_code = "```python\nprint('Hello, world!')```"
    code = dspy.Code(code=dirty_code)
    assert code.code == "print('Hello, world!')"

    dirty_code_with_reasoning = """
The generated code is:
```python
print('Hello, world!')
```

The reasoning is:
The code is a simple print statement.
"""
    code = dspy.Code(code=dirty_code_with_reasoning)
    assert code.code == "print('Hello, world!')"


@pytest.mark.parametrize("language", ["python", ""])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "body",
    [
        'print("```")\nprint("after")',
        'print("``` and ```")\nprint("after")',
        'print("before")  # ```\nprint("after")',
        'text = """\n```example\n"""\nprint(text)',
        'text = """\n```\n"""\nprint(text)',
        'print(f"``` {1 + 1}")\nprint("after")',
    ],
)
def test_code_preserves_backticks_inside_fenced_code(language, newline, body):
    body = body.replace("\n", newline)
    source = f"```{language}{newline}{body}{newline}```"

    parsed = dspy.Code(code=source)

    assert parsed.code == body
    compile(parsed.code, "<generated-code>", "exec")


@pytest.mark.parametrize("inline_closing", [False, True])
@pytest.mark.parametrize("second_language", ["python", ""])
def test_code_extracts_first_block(inline_closing, second_language):
    body = 'print("first")' if inline_closing else 'print("```")'
    closing = "```" if inline_closing else "\n```"
    source = f"First block:\n```python\n{body}{closing}\n\nSecond block:\n```{second_language}\nprint('second')\n```"

    assert dspy.Code(code=source).code == body


def test_code_preserves_backticks_with_indented_closing_fence():
    body = 'print("```")'
    source = f"Here is the code:\n```python\n{body}\n  ``` \t\nExplanation."

    assert dspy.Code.model_validate(source).code == body


def test_code_preserves_backticks_in_nested_model():
    code_type = dspy.Code["python"]

    class Wrapper(pydantic.BaseModel):
        code: code_type

    body = 'print("```")'
    parsed = Wrapper.model_validate({"code": f"```python\n{body}\n```"})

    assert parsed.code.code == body


def test_code_preserves_backticks_from_predict():
    from dspy.utils import DummyLM

    class GenerateCode(dspy.Signature):
        question: str = dspy.InputField()
        code: dspy.Code = dspy.OutputField()

    body = 'print("```")\nprint("after")'
    lm = DummyLM([{"code": f"```python\n{body}\n```"}])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        prediction = dspy.Predict(GenerateCode)(question="Print a Markdown fence, then after.")

    assert prediction.code.code == body


@pytest.mark.parametrize(
    ("language", "body"),
    [
        ("java", 'System.out.println("```");'),
        ("cpp", 'std::cout << "```" << std::endl;'),
    ],
)
def test_code_preserves_backticks_in_other_languages(language, body):
    assert dspy.Code[language](code=f"```{language}\n{body}\n```").code == body


@pytest.mark.parametrize("language", ["javascript", "js"])
@pytest.mark.parametrize("label", ["javascript", ""])
def test_code_preserves_javascript_regex(language, label):
    body = "const fence = /" + "`" * 3 + "/;"
    assert dspy.Code[language](code=f"```{label}\n{body}\n```").code == body


def test_code_uses_explicit_fence_language():
    body = "const fence = /" + "`" * 3 + "/;"
    assert dspy.Code(code=f"```javascript\n{body}\n```").code == body


@pytest.mark.parametrize("label", ["java", ""])
def test_code_preserves_java_text_block(label):
    body = 'String text = """\n' + "`" * 3 + '\n""";'
    assert dspy.Code["java"](code=f"```{label}\n{body}\n```").code == body


@pytest.mark.parametrize("language", ["javascript", "js", "jsx", "typescript", "ts", "tsx"])
@pytest.mark.parametrize("second_label", ["javascript", ""])
@pytest.mark.parametrize("explicit_label", [False, True])
def test_code_does_not_join_javascript_regex_blocks(language, second_label, explicit_label):
    body = 'const quotes = /"""/;'
    label = language if explicit_label else ""
    source = f"```{label}\n{body}\n```\n\nSecond block:\n```{second_label}\n{body}\n```"

    assert dspy.Code[language](code=source).code == body


def test_code_uses_explicit_javascript_label_with_regex_quotes():
    body = 'const quotes = /"""/;'
    source = f"```javascript\n{body}\n```\n\nSecond block:\n```javascript\n{body}\n```"

    assert dspy.Code(code=source).code == body


@pytest.mark.parametrize("language", ["javascript", "js", "jsx", "typescript", "ts", "tsx"])
@pytest.mark.parametrize("label", ["javascript", ""])
@pytest.mark.parametrize("quotes", ['"""', ""])
def test_code_preserves_fences_in_javascript_block_comments(language, label, quotes):
    body = f"/* {quotes}\n```\n{quotes} */\nconst value = 1;"

    assert dspy.Code[language](code=f"```{label}\n{body}\n```").code == body


@pytest.mark.parametrize(
    "first",
    [
        'const text = "/*";',
        "const text = '/*';",
        "const text = `/*`;",
        "const pattern = /[/*]/;",
        "const pattern = /[/*]/*2;",
        "if (ready) /[/*]/.test(value);",
        "if (ready) {} else /[/*]/.test(value);",
        "do /[/*]/.test(value); while (false);",
        "// /*",
        "const value = numerator / denominator;",
    ],
)
def test_code_does_not_treat_javascript_literals_as_comments(first):
    source = f"```javascript\n{first}\n```\n\nSecond block:\n```javascript\n/* comment */\n```"

    assert dspy.Code["javascript"](code=source).code == first


@pytest.mark.parametrize("prefix", ["", "const value = numerator / denominator; "])
def test_code_preserves_inline_javascript_block_comments(prefix):
    body = f"{prefix}/* comment\n```\n*/\nconst after = 1;"

    assert dspy.Code["javascript"](code=f"```javascript\n{body}\n```").code == body


@pytest.mark.parametrize("language", ["jsx", "tsx"])
@pytest.mark.parametrize(
    "body",
    [
        "const view = <span>/*</span>;",
        "const view = <div><span>/*</span></div>;",
        "const view = <>/*</>;",
        'const view = <span title="/*">text</span>;',
        "const view = <span>{ready ? <i>/*</i> : null}</span>;",
        "const view = <span child={<i>/*</i>}>/*</span>;",
        "const view = <span>{/* comment\n```\n*/ value}</span>;",
        "const view = <span>text\n```\nafter</span>;",
        'const view = <span title="text\n```\nafter">/*</span>;',
    ],
)
def test_code_does_not_treat_jsx_text_as_comments(language, body):
    source = f"```{language}\n{body}\n```\n\nSecond block:\n```{language}\n/* comment */\nconst after = 1;\n```"

    assert dspy.Code[language](code=source).code == body


@pytest.mark.parametrize("language", ["javascript", "js", "typescript", "ts", "jsx", "tsx"])
def test_code_keeps_regex_after_for_await(language):
    body = "async function run(items) { for await (const item of items) /[/*]/.test(item); }"
    source = f"```{language}\n{body}\n```\n\nSecond block:\n```{language}\n/* comment */\nconst after = 1;\n```"

    assert dspy.Code[language](code=source).code == body


@pytest.mark.parametrize(
    "header",
    [
        "<T extends unknown>(value: T)",
        "<T extends Record<string, unknown>>(value: T)",
        "<T extends unknown>(value: T = (() => ({} as T))())",
        "<T extends unknown>(value: T): T",
        "<T extends unknown>(value: T): { transform: (arg: T) => T }",
        "<T extends unknown>(value: T): [T, (arg: T) => T]",
        "<T = unknown>(value: T)",
        "<T,>(value: T)",
        "<const T>(value: T)",
        "<const T extends unknown>(value: T)",
        "<T /* type */ extends unknown>(value: T)",
        "<T // type\n extends unknown>(value: T)",
        "<const /* type */ T>(value: T)",
        "<const Élément>(value: Élément)",
        "<const $>(value: $)",
        "<const _>(value: _)",
        "<const \U0001d4af>(value: \U0001d4af)",
        "<Élément extends unknown>(value: Élément)",
        r"<const \u0041>(value: A)",
        "<const \\u{1D4AF}>(value: \U0001d4af)",
        "<const A\u200d>(value: A\u200d)",
    ],
)
def test_code_preserves_comments_in_tsx_generic_arrows(header):
    body = f"const identity = {header} => {{ /* comment\n```\n*/ return value; }};"
    source = f"```tsx\n{body}\n```\n\nSecond block:\n```tsx\nconst after = 1;\n```"

    assert dspy.Code["tsx"](code=source).code == body


@pytest.mark.parametrize("language", ["jsx", "tsx"])
def test_code_handles_jsx_with_many_quoted_attributes(language):
    attributes = " ".join(f'data-item-{i}="value"' for i in range(80))
    body = f"const view = <span {attributes}>/*</span>;"
    source = f"```{language}\n{body}\n```\n\nSecond block:\n```{language}\n/* comment */\nconst after = 1;\n```"

    assert dspy.Code[language](code=source).code == body


@pytest.mark.parametrize("language", ["jsx", "tsx"])
@pytest.mark.parametrize("expression", ["{items.map(x => x)}", "items.map(x => x)"])
def test_code_does_not_treat_jsx_callbacks_as_generic_arrows(language, expression):
    body = f"const view = <div>(x): {expression}\n```\nafter</div>;"
    source = f"```{language}\n{body}\n```"

    assert dspy.Code[language](code=source).code == body


@pytest.mark.parametrize("language", ["jsx", "tsx"])
def test_code_does_not_treat_plain_jsx_tags_as_generic_declarations(language):
    body = "const view = <div>(x): unknown => text\n```\nafter</div>;"

    assert dspy.Code[language](code=f"```{language}\n{body}\n```").code == body


@pytest.mark.parametrize("name", ["Textends", "TextendsX", "$extends", "\u00c9extends"])
def test_code_keeps_tsx_tag_names_containing_extends(name):
    body = f"const view = <{name} unknown>(x) => text\n```\nafter</{name}>;"

    assert dspy.Code["tsx"](code=f"```tsx\n{body}\n```").code == body


def test_code_keeps_jsx_tags_that_resemble_typescript_type_parameters():
    body = "const view = <T extends unknown>(value: T) => text\n```\nafter</T>;"

    assert dspy.Code["jsx"](code=f"```jsx\n{body}\n```").code == body


@pytest.mark.parametrize("language", ["jsx", "tsx"])
@pytest.mark.parametrize("name", ["Élément", "$", "A\u200d"])
def test_code_handles_unicode_and_dollar_jsx_names(language, name):
    body = f"const view = <{name}>/*</{name}>;"
    source = f"```{language}\n{body}\n```\n\nSecond block:\n```{language}\n/* comment */\nconst after = 1;\n```"

    assert dspy.Code[language](code=source).code == body
