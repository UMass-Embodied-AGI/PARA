"""PARA prompts (paper Appendix, Table 5). Identical to the strings behind the reported numbers."""

# Question-answering instruction for the natively multiple-choice benchmarks (also what the evaluation sends).
MC_INSTRUCTION = (
    "You FIRST think about the reasoning process as an internal monologue and then provide the final "
    "answer. The reasoning process MUST BE enclosed within <think> </think> tags. The final answer "
    "MUST BE put in \\boxed{}. For multiple choice questions, put the letter of the correct option "
    "in \\boxed{}, e.g., \\boxed{A}."
)
# Question-answering instruction for free-form benchmarks.
PLAIN_INSTRUCTION = "Answer the question. Put the final answer in \\boxed{}."

# Question-blind description, used both for the oracle's description and for the target's own description.
DESCRIBE_INSTRUCTION = (
    "Describe this image in exhaustive detail for someone who cannot see it. "
    "Report every object, text, number, axis label, chart value, spatial relationship, "
    "color, and fine visual detail you can discern. Do NOT answer any question or guess "
    "what is being asked — only describe what is literally visible."
)


def instruction(item, mode="auto"):
    """mode: auto (MC instruction iff the item is multiple-choice) | mc | plain."""
    if mode == "mc" or (mode == "auto" and item.get("multiple_choice")):
        return MC_INSTRUCTION
    return PLAIN_INSTRUCTION


def answer_prompt(question, instr):
    return f"{question}\n{instr}"


def described_answer_prompt(description, question, instr):
    return f"Visual description:\n{description}\n\nQuestion: {question}\n{instr}"
