"""Cache keys and saving and loading programs."""

import pytest

import dspy
from dspy.clients.cache import Cache


def request(turns, chars):
    messages = [{"role": "system", "content": "You are a helpful assistant. " * 20}]
    messages += [{"role": "user" if i % 2 == 0 else "assistant", "content": "lorem ipsum dolor é " * (chars // 20)} for i in range(turns)]
    return {"model": "openai/gpt-4o-mini", "temperature": 0.7, "max_tokens": 4000, "messages": messages}


@pytest.mark.parametrize("req", [request(2, 800), request(40, 1500)], ids=["2KB", "60KB"])
def test_cache_key(benchmark, req):
    cache = Cache(enable_disk_cache=False, enable_memory_cache=True, disk_cache_dir="")
    assert len(benchmark(cache.cache_key, req)) == 64


def program_with_demos(n):
    program = dspy.ChainOfThought("question -> answer")
    program.predict.demos = [
        dspy.Example(question=f"Question {i}? " * 5, reasoning="Because. " * 30, answer=f"Answer {i}.")
        for i in range(n)
    ]
    return program


@pytest.mark.parametrize("n_demos", [16, 500])
def test_save_json(benchmark, tmp_path, n_demos):
    program = program_with_demos(n_demos)
    benchmark(program.save, tmp_path / "program.json")


@pytest.mark.parametrize("n_demos", [16, 500])
def test_load_json(benchmark, tmp_path, n_demos):
    path = tmp_path / "program.json"
    program_with_demos(n_demos).save(path)
    loaded = dspy.ChainOfThought("question -> answer")
    benchmark(loaded.load, path)
    assert len(loaded.predict.demos) == n_demos


def test_dump_state(benchmark):
    program = program_with_demos(500)
    assert len(benchmark(program.dump_state)["predict"]["demos"]) == 500


def test_save_and_load_whole_program(benchmark, tmp_path):
    # save_program=True pickles the program itself with cloudpickle, and dspy.load unpickles it.
    program = program_with_demos(16)

    def round_trip():
        program.save(tmp_path / "program", save_program=True)
        return dspy.load(tmp_path / "program", allow_pickle=True)

    assert len(benchmark(round_trip).predict.demos) == 16
