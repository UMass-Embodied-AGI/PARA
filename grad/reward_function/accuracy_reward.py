from mathruler.grader import grade_answer

from para.scoring import final_answer


REWARD_NAME = "accuracy"
REWARD_TYPE = "sequential"


def compute_score(reward_input):
    answer = final_answer(reward_input["response"]).strip()
    score = float(bool(answer) and grade_answer(answer, str(reward_input["ground_truth"])))
    return {"overall": score, "accuracy": score}
