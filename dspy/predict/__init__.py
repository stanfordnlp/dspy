from typing import TYPE_CHECKING

from dspy._lazy import exports

if TYPE_CHECKING:
    from dspy.predict.aggregation import majority
    from dspy.predict.best_of_n import BestOfN
    from dspy.predict.chain_of_thought import ChainOfThought
    from dspy.predict.knn import KNN
    from dspy.predict.multi_chain_comparison import MultiChainComparison
    from dspy.predict.parallel import Parallel
    from dspy.predict.predict import Predict
    from dspy.predict.react import ReAct, Tool
    from dspy.predict.react_v2 import ReActV2
    from dspy.predict.refine import Refine
    from dspy.predict.rlm import RLM

__all__, __getattr__, __dir__ = exports(
    globals(),
    {
        "dspy.predict.aggregation": "majority",
        "dspy.predict.best_of_n": "BestOfN",
        "dspy.predict.chain_of_thought": "ChainOfThought",
        "dspy.predict.knn": "KNN",
        "dspy.predict.multi_chain_comparison": "MultiChainComparison",
        "dspy.predict.parallel": "Parallel",
        "dspy.predict.predict": "Predict",
        "dspy.predict.react": "ReAct Tool",
        "dspy.predict.react_v2": "ReActV2",
        "dspy.predict.refine": "Refine",
        "dspy.predict.rlm": "RLM",
    },
    submodules="aggregation avatar best_of_n chain_of_thought flex knn multi_chain_comparison parallel parameter "
    "predict react react_v2 refine rlm",
)
