"""ByteBPE 分词器单元测试（对应测试计划 PY-T01 ~ PY-T03）。"""

import pytest

from llm_infra.tokenizer import BASE_VOCAB_SIZE, ByteBPE


def test_roundtrip_ascii_chinese_emoji():
    tok = ByteBPE.train("你好，世界！hello world 你好 世界 " * 5, vocab_size=280)
    text = "hello llm infra 你好，世界！🚀"
    ids = tok.encode(text)
    assert ids, "非空文本应编码出至少一个 token"
    assert all(isinstance(i, int) and 0 <= i < tok.vocab_size for i in ids)
    assert tok.decode(ids) == text


def test_train_reduces_tokens_and_is_deterministic():
    corpus = "the quick brown fox jumps over the lazy dog. " * 20
    tok_a = ByteBPE.train(corpus, vocab_size=300)
    tok_b = ByteBPE.train(corpus, vocab_size=300)
    assert tok_a.merges == tok_b.merges
    assert tok_a.vocab_size > BASE_VOCAB_SIZE
    assert tok_a.vocab_size <= 300
    assert len(tok_a.encode(corpus)) < len(corpus.encode("utf-8"))


def test_train_single_merge():
    tok = ByteBPE.train("aaaa", vocab_size=257)
    assert tok.merges == [(97, 97)]
    assert tok.vocab_size == 257
    assert tok.encode("aaaa") == [256, 256]


def test_train_vocab_size_not_above_base():
    tok = ByteBPE.train("aaaa", vocab_size=BASE_VOCAB_SIZE)
    assert tok.merges == []
    assert tok.vocab_size == BASE_VOCAB_SIZE


def test_serialization_roundtrip():
    tok = ByteBPE.train("abababab banana bandana " * 4, vocab_size=270)
    data = tok.to_dict()
    restored = ByteBPE.from_dict(data)
    assert restored.merges == tok.merges
    assert restored.vocab_size == tok.vocab_size
    assert restored.encode("banana bandana") == tok.encode("banana bandana")
    assert data["vocab_size"] == tok.vocab_size


def test_empty_text():
    tok = ByteBPE()
    assert tok.encode("") == []
    assert tok.decode([]) == ""
    assert tok.vocab_size == BASE_VOCAB_SIZE


def test_decode_invalid_id_raises():
    tok = ByteBPE()
    with pytest.raises(ValueError):
        tok.decode([BASE_VOCAB_SIZE + 1000])
    with pytest.raises(ValueError):
        tok.decode([-1])


def test_decode_invalid_utf8_uses_replacement():
    tok = ByteBPE()
    # 0xFF 不是合法 UTF-8 起始字节
    assert tok.decode([0xFF]) == "\ufffd"


def test_invalid_merges_rejected():
    with pytest.raises(ValueError):
        ByteBPE([(300, 256)])