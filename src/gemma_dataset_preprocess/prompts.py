"""Prompt templates and style definitions for translation + style transfer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from gemma_dataset_preprocess.models import SourceRecord

PROMPT_VERSION = "v1"


class StylePreset(BaseModel):
    """Configurable translation and writing-style preset."""

    name: str
    description: str
    version: str = PROMPT_VERSION
    input_style_guide: str
    output_style_guide: str
    extra_rules: list[str] = Field(default_factory=list)


BUILTIN_STYLES: dict[str, StylePreset] = {
    "casual_ja": StylePreset(
        name="casual_ja",
        description=(
            "質問・指示文は自然で丁寧な日本語に翻訳し、回答・解説文は親しみやすい"
            "カジュアルな会話調（タメ口）に整えるスタイル（style_example.md 準拠）。"
        ),
        input_style_guide=(
            "質問文・指示文・前提文は、元の意味を正確に保った自然で丁寧な日本語（です・ます調）に翻訳する。"
        ),
        output_style_guide=(
            "回答文・解説文は、親しい相手にやさしく語りかけるような明るく親しみやすいカジュアルな会話調（タメ口）で書く。"
            "例: 「えっと、〜んだよね。」「ということは、〜だから、〜わけだね！」「〜だよ！」「〜なんだ。」"
            "ただし不自然に砕けすぎず、論理や説明のわかりやすさを保つ。"
        ),
        extra_rules=[
            "元の数値・固有名詞・事実関係・計算結果・コード片は省略・改変せず正確に保持すること。",
            "日本語（ひらがな・カタカナ・漢字）と必要な英数字・記号のみを使い、関係のない他言語文字を混入させないこと。",
            "翻訳・文体調整以外の余計な前置きやメタ説明（「以下が翻訳です」など）は一切出力しないこと。",
        ],
    ),
    "polite_ja": StylePreset(
        name="polite_ja",
        description="質問文・回答文ともに自然で丁寧な日本語（です・ます調）に翻訳するスタイル。",
        input_style_guide=(
            "質問文・指示文・前提文は、自然でわかりやすい丁寧な日本語（です・ます調）に翻訳する。"
        ),
        output_style_guide=(
            "回答文・解説文も、正確で読みやすい丁寧な日本語（です・ます調）で説明する。"
        ),
        extra_rules=[
            "元の数値・固有名詞・事実関係・計算結果・コード片は省略・改変せず正確に保持すること。",
            "日本語（ひらがな・カタカナ・漢字）と必要な英数字・記号のみを使い、関係のない他言語文字を混入させないこと。",
            "翻訳・文体調整以外の余計な前置きやメタ説明は一切出力しないこと。",
        ],
    ),
}


def load_style_preset(style: str) -> StylePreset:
    """Load a built-in style preset by name or from a YAML file path."""
    if style in BUILTIN_STYLES:
        return BUILTIN_STYLES[style]
    path = Path(style)
    if path.is_file():
        data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        return StylePreset.model_validate(data)
    available = ", ".join(sorted(BUILTIN_STYLES))
    raise ValueError(
        f"Unknown style '{style}'. Choose one of [{available}] or pass a YAML file path."
    )


# 1-shot reference directly grounded in style_example.md (with clean #### 72 marker)
_GSM8K_EXAMPLE_INPUT = """<input_question>
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
</input_question>
<input_answer>
Natalia sold 48/2 = <<48/2=24>>24 clips in May.
Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.
#### 72
</input_answer>"""

_GSM8K_EXAMPLE_OUTPUT_CASUAL = """<question>
ナタリアは4月に48個のクリップを友人に販売し、5月にはその半分の数のクリップを販売しました。ナタリアが4月と5月を合わせて販売したクリップの数はいくつでしょうか？
</question>
<answer>
えっと、ナタリアは5月に 48 ÷ 2 = 24 個のクリップを販売したんだよね。
ということは、ナタリアは4月と5月で、合わせて 48 + 24 = 72 だから、72個のクリップを販売したわけだね！
#### 72
</answer>"""

_GSM8K_EXAMPLE_OUTPUT_POLITE = """<question>
ナタリアは4月に48個のクリップを友人に販売し、5月にはその半分の数のクリップを販売しました。ナタリアが4月と5月を合わせて販売したクリップの数はいくつでしょうか？
</question>
<answer>
ナタリアは5月に 48 ÷ 2 = 24 個のクリップを販売しました。
したがって、4月と5月を合わせて 48 + 24 = 72 個のクリップを販売したことになります。
#### 72
</answer>"""

_DOLLY_NO_CTX_EXAMPLE_INPUT = """<input_instruction>
Why is the sky blue?
</input_instruction>
<input_response>
The sky appears blue because of a phenomenon called Rayleigh scattering. Sunlight contains all colors of the visible spectrum, and when it enters Earth's atmosphere, shorter blue wavelengths scatter much more than longer red wavelengths.
</input_response>"""

_DOLLY_NO_CTX_EXAMPLE_OUTPUT_CASUAL = """<instruction>
空はなぜ青いのでしょうか？
</instruction>
<response>
空が青く見えるのはね、「レイリー散乱」っていう現象のおかげなんだよ。太陽の光にはいろんな色の光が混ざっているんだけど、地球の大気を通るときに、波長の長い赤い光よりも波長の短い青い光のほうがずっと強く散らばるんだよね。だから空が青く見えるってわけ！
</response>"""

_DOLLY_WITH_CTX_EXAMPLE_INPUT = """<input_instruction>
Based on the text, when was the Eiffel Tower completed?
</input_instruction>
<input_context>
The Eiffel Tower is a wrought-iron lattice tower in Paris, France. Constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair, it has become a global cultural icon of France.
</input_context>
<input_response>
According to the text, the Eiffel Tower was completed in 1889.
</input_response>"""

_DOLLY_WITH_CTX_EXAMPLE_OUTPUT_CASUAL = """<instruction>
文章をもとに、エッフェル塔がいつ完成したのか教えてください。
</instruction>
<context>
エッフェル塔はフランスのパリにある錬鉄製の格子塔です。1889年の万国博覧会の目玉として1887年から1889年にかけて建設され、フランスの世界的な文化的象徴となっています。
</context>
<response>
文章によるとね、エッフェル塔が完成したのは1889年なんだよ！
</response>"""


def build_messages(record: SourceRecord, style: StylePreset) -> list[dict[str, str]]:
    """Build chat messages (system + 1-shot example + target user input) for a record."""
    if record.dataset == "openai/gsm8k":
        return _build_gsm8k_messages(record, style)
    if record.dataset == "databricks/databricks-dolly-15k":
        return _build_dolly_messages(record, style)
    raise ValueError(f"No prompt template defined for dataset '{record.dataset}'.")


def _build_gsm8k_messages(record: SourceRecord, style: StylePreset) -> list[dict[str, str]]:
    extra = "\n".join(f"- {rule}" for rule in style.extra_rules)
    expected_answer = record.metadata.get("expected_answer")
    final_line_rule = (
        f"- <answer> の最終行は必ず `#### {expected_answer}` のみにすること（単位や記号・括弧を付けない）。"
        if expected_answer is not None
        else "- <answer> の最終行は元の `#### <数値>` をそのまま正確に維持すること。"
    )

    system_prompt = (
        "あなたは英語の算数問題データセット（GSM8K）を日本語へ翻訳し、指定された文体に調整する専門家です。\n"
        "入力された <input_question> と <input_answer> を翻訳・文体調整し、必ず <question>...</question> と <answer>...</answer> のXMLタグ形式で出力してください。\n\n"
        "【文体ルール】\n"
        f"- <question>: {style.input_style_guide}\n"
        f"- <answer>: {style.output_style_guide}\n"
        "- <answer> 内の `<<48/2=24>>` のような計算アノテーションタグは削除し、`48 ÷ 2 = 24` のような自然な数式表現に整えること。\n"
        f"{final_line_rule}\n"
        f"{extra}\n\n"
        "出力は <question> と <answer> のタグブロックのみとし、前後に説明文やコードブロック（```）を付けないでください。"
    )

    example_output = (
        _GSM8K_EXAMPLE_OUTPUT_POLITE
        if style.name == "polite_ja"
        else _GSM8K_EXAMPLE_OUTPUT_CASUAL
    )

    user_input = (
        f"<input_question>\n{record.fields['question']}\n</input_question>\n"
        f"<input_answer>\n{record.fields['answer']}\n</input_answer>"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _GSM8K_EXAMPLE_INPUT},
        {"role": "assistant", "content": example_output},
        {"role": "user", "content": user_input},
    ]


def _build_dolly_messages(record: SourceRecord, style: StylePreset) -> list[dict[str, str]]:
    extra = "\n".join(f"- {rule}" for rule in style.extra_rules)
    has_context = bool(record.fields.get("context", "").strip())

    if has_context:
        tag_spec = (
            "<instruction>...</instruction>、<context>...</context>、<response>...</response>"
        )
        input_tags = "<input_instruction>、<input_context>、<input_response>"
        example_in = _DOLLY_WITH_CTX_EXAMPLE_INPUT
        example_out = _DOLLY_WITH_CTX_EXAMPLE_OUTPUT_CASUAL
        user_input = (
            f"<input_instruction>\n{record.fields['instruction']}\n</input_instruction>\n"
            f"<input_context>\n{record.fields['context']}\n</input_context>\n"
            f"<input_response>\n{record.fields['response']}\n</input_response>"
        )
    else:
        tag_spec = "<instruction>...</instruction>、<response>...</response>"
        input_tags = "<input_instruction>、<input_response>"
        example_in = _DOLLY_NO_CTX_EXAMPLE_INPUT
        example_out = _DOLLY_NO_CTX_EXAMPLE_OUTPUT_CASUAL
        user_input = (
            f"<input_instruction>\n{record.fields['instruction']}\n</input_instruction>\n"
            f"<input_response>\n{record.fields['response']}\n</input_response>"
        )

    system_prompt = (
        "あなたは英語の指示応答データセット（Dolly-15k）を日本語へ翻訳し、指定された文体に調整する専門家です。\n"
        f"入力された {input_tags} を翻訳・文体調整し、必ず {tag_spec} のXMLタグ形式で出力してください。\n\n"
        "【文体ルール】\n"
        f"- <instruction>{' と <context>' if has_context else ''}: {style.input_style_guide}\n"
        f"- <response>: {style.output_style_guide}\n"
        f"{extra}\n\n"
        f"出力は {tag_spec} のタグブロックのみとし、前後に説明文やコードブロック（```）を付けないでください。"
    )

    messages = [{"role": "system", "content": system_prompt}]
    if style.name != "polite_ja":
        messages.append({"role": "user", "content": example_in})
        messages.append({"role": "assistant", "content": example_out})
    messages.append({"role": "user", "content": user_input})
    return messages
