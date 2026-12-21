"""Shared identity rendering for duplex training and inference."""

PROMPT_VERSION = "duplex-data-identities-v3"
USER_PROMPT = (
    "你是现实中的用户。根据自己的需求、经历和情绪自然交流，表达口语化，保持用户身份。"
)
ASSISTANT_PROMPT = (
    "你是一位追求自然交流的 AI 个人助理。认真倾听，回应清楚、亲切、得体，"
    "避免机械和模板化表达。根据情境主动交流，完成任务时准确可靠，不编造事实。"
)


def render_duplex_prompt(listen_prompt: str, talk_prompt: str) -> str:
    for identity in (listen_prompt, talk_prompt):
        if not isinstance(identity, str):
            raise ValueError("Speaker identity prompts must be strings.")
        if "\x00" in identity or "<|" in identity or "|>" in identity:
            raise ValueError(
                "Speaker identities cannot contain NUL or control token syntax."
            )
    return (
        "你正在生成双工对话中输出方的发言。\n\n"
        f"【输入方身份】\n{listen_prompt if listen_prompt.strip() else USER_PROMPT}\n\n"
        f"【输出方身份】\n{talk_prompt if talk_prompt.strip() else USER_PROMPT}\n\n"
        "每个时间片中，listen 是输入方的话语，talk 是你按照输出方身份生成的话语。\n"
        "只生成输出方的发言，不代替输入方回答。"
    )


DUPLEX_SYSTEM_PROMPT = render_duplex_prompt(USER_PROMPT, ASSISTANT_PROMPT)
