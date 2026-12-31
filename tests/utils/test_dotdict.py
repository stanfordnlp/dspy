from copy import deepcopy

from dspy.dsp.utils import dotdict


def test_dotdict_deepcopy_direct_self_reference():
    state = dotdict()
    state.parent = state

    cloned = deepcopy(state)

    assert isinstance(cloned, dotdict)
    assert cloned is not state
    assert cloned.parent is cloned


def test_dotdict_deepcopy_list_self_reference():
    state = dotdict(history=[])
    state.history.append(state)

    cloned = deepcopy(state)

    assert isinstance(cloned, dotdict)
    assert cloned is not state
    assert cloned.history is not state.history
    assert cloned.history[0] is cloned


def test_dotdict_deepcopy_nested_values():
    state = dotdict(nested=dotdict(entries=[1, 2]))

    cloned = deepcopy(state)

    assert isinstance(cloned.nested, dotdict)
    assert cloned.nested is not state.nested
    assert cloned.nested.entries is not state.nested.entries
    assert cloned.nested["entries"] is not state.nested["entries"]
    assert cloned == state
