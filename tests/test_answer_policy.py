import pytest

from duetmem.memory.answer_policy import direct_answer_messages


@pytest.fixture
def messages():
    return [{"role": "system", "content": "Return grounded JSON."},
            {"role": "user", "content": "Question and unchanged evidence"}]


@pytest.mark.parametrize(("question", "mode"), [
    ("What workshop did Dave attend on 11 August, 2023?", "recall"),
    ("When did Jo go to the fair?", "temporal"),
    ("Who attended the meeting?", "recall"),
    ("Where did they meet?", "time_lookup"),
])
def test_direct_questions_get_concise_grounded_output_instruction(messages, question, mode):
    updated = direct_answer_messages(messages, question, mode=mode)

    assert updated[0]["content"].startswith(messages[0]["content"] + "\n\n")
    assert "shortest complete form" in updated[0]["content"]
    for protection in ("every requested item", "qualifications", "units", "uncertainty", "abstention"):
        assert protection in updated[0]["content"]
    assert updated[1:] == messages[1:]
    assert messages[0]["content"] == "Return grounded JSON."


@pytest.mark.parametrize(("question", "mode"), [
    ("How many servings were there?", "integrate"),
    ("How many servings were there in total?", "recall"),
    ("How much was it per cup?", "recall"),
    ("What would you recommend for me?", "personalize"),
    ("What is a good plan for Friday?", "personalize"),
    ("What is Jo's current record?", "recall"),
    ("Where did Jo go and what did she do?", "recall"),
    ("What is the order of the six visits, earliest to latest?", "temporal"),
    ("What caused the decision?", "recall"),
    ("When did Jo arrive?", "temporal_compute"),
    ("When did Jo arrive? With whom?", "recall"),
    ("Why did she pick the blue guitar?", "recall"),
])
def test_complex_and_personalized_paths_keep_the_original_prompt(messages, question, mode):
    assert direct_answer_messages(messages, question, mode=mode) is messages
