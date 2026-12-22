"""The context request of the Decider: one numbered state with every passage, one yes-or-no question per passage.

Three routes send this request: the self-hosted Decider server (``skinnyrag serve-decider``) builds it from a
``/score`` call, and the client sends it to OpenRouter and to a Nemotron 3.5 Decision server. Its texts are
byte-identical to the benchmark server: changing one character changes every score.
"""

from collections.abc import Sequence

__all__ = ["context_decision_request"]


def context_decision_request(question: str, passages: Sequence[str]) -> dict[str, object]:
    """Build the context request of the benchmark Decider server: one numbered state, one question per passage.

    The state lists the question and the numbered passages; each passage gets one yes-or-no (``noul``)
    question, keyed ``p1`` to ``pN`` in passage order. The texts are byte-identical to the benchmark server: they
    decide every score. The OpenRouter route and ``skinnyrag serve-decider`` both send this request.

    :param question: Question text.
    :param passages: Passage texts in pool order.
    :return: The request, with ``state`` and ``questions``.
    """
    # The three templates of the benchmark server, copied exactly.
    passage_template = "[{number}] {passage}"
    state_template = "Question: {question}\n\nPassages:\n{passages}"
    instruction_template = "Is passage [{number}] relevant to the question?"

    # Number the passages from 1 in pool order, in one state.
    numbered = "\n\n".join(
        passage_template.format(number=number, passage=passage) for number, passage in enumerate(passages, 1)
    )

    # Ask one yes-or-no question per passage.
    questions = {
        f"p{number}": {"type": "noul", "instructions": instruction_template.format(number=number)}
        for number in range(1, len(passages) + 1)
    }
    return {"state": state_template.format(question=question, passages=numbered), "questions": questions}
