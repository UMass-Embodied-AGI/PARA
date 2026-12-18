MC_INSTRUCTION = (
    "You FIRST think about the reasoning process as an internal monologue and then provide the final "
    "answer. The reasoning process MUST BE enclosed within <think> </think> tags. The final answer "
    "MUST BE put in \\boxed{}. For multiple-choice questions, put the letter of the correct option "
    "in \\boxed{}, e.g., \\boxed{A}."
)
PLAIN_INSTRUCTION = "Answer the question. Put the final answer in \\boxed{}."

DESCRIBE_INSTRUCTION = (
    "Describe this image in exhaustive detail for someone who cannot see it. "
    "Report every object, text, number, axis label, chart value, spatial relationship, "
    "color, and fine visual detail you can discern. Do NOT answer any question or guess "
    "what is being asked—only describe what is literally visible."
)


def instruction(item, mode="auto"):
    if mode == "mc" or (mode == "auto" and item.get("multiple_choice")):
        return MC_INSTRUCTION
    return PLAIN_INSTRUCTION


def answer_prompt(question, instr):
    return f"{question}\n{instr}"


def described_answer_prompt(description, question, instr):
    return f"Visual description: {description}\nQuestion: {question}\n{instr}"
