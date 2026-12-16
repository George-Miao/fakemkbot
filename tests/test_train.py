from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from fakemkbot_train.train import collate_batch, encode_messages


def test_batch_padding_preserves_assistant_tokens() -> None:
    vocab = {"prompt": 0, "a": 1, "b": 2, "<end>": 3}
    backend = Tokenizer(models.WordLevel(vocab))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<end>",
        eos_token="<end>",
        chat_template="{% for message in messages %}{{ message.content }} {% endfor %}",
    )
    prompt = {"role": "user", "content": "prompt"}
    messages = [prompt, {"role": "assistant", "content": "a <end>"}]
    short = encode_messages(messages, tokenizer, max_length=8)
    long = encode_messages(
        [prompt, {"role": "assistant", "content": "a b a b <end>"}], tokenizer, max_length=5
    )
    assert short is not None and long is not None
    assert encode_messages(messages, tokenizer, max_length=1) is None

    batch = collate_batch([short, long], pad_token_id=tokenizer.pad_token_id)
    assert batch["input_ids"].tolist() == [[0, 1, 3, 3, 3], [0, 1, 2, 1, 2]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert batch["labels"].tolist() == [[-100, 1, 3, -100, -100], [-100, 1, 2, 1, 2]]

    single = collate_batch([short], pad_token_id=tokenizer.pad_token_id)
    assert single["input_ids"].tolist() == [[0, 1, 3]]
    assert single["attention_mask"].tolist() == [[1, 1, 1]]
    assert single["labels"].tolist() == [[-100, 1, 3]]
