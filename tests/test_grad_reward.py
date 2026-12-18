from grad.reward_function.accuracy_reward import compute_score


def test_binary_reward_uses_the_final_box():
    for response, expected in [
        (r"\boxed{A} then \boxed{B}", 1.0),
        (r"\boxed{B} then \boxed{A}", 0.0),
        ("B", 0.0),
        (r"\boxed{B", 0.0),
    ]:
        score = compute_score({"response": response, "ground_truth": "B"})
        assert score == {"overall": expected, "accuracy": expected}
