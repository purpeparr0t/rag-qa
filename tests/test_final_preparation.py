"""Regression checks for portable split IDs and variable-length retrieval.
Synthetic fixtures only; no model loading or held-out records.
"""
import json
from types import SimpleNamespace

import pytest

from ragqa.evaluation import canonical_hash
from ragqa.final_datasets import split_ids_hash
from ragqa.final_evidence import assess_final_evidence
from ragqa.generators.prompts import build_prompt
from ragqa.generators.context import prepare_model_input
from scripts.experiments.g10_final_evaluation.run_final_evaluation import load_passages

QUESTION = 'What is the capital of Fictionland?'


@pytest.mark.parametrize('other,equal', [
    (b'q001\r\nq002\r\nq003\r\n', True),
    (b'q002\r\nq001\r\nq003\r\n', False),
    (b'q001\r\nq002\r\nq004\r\n', False),
])
def test_split_ids_hash(tmp_path, other, equal):
    a, b = tmp_path / 'a.txt', tmp_path / 'b.txt'
    a.write_bytes(b'q001\nq002\nq003\n')
    b.write_bytes(other)
    assert (split_ids_hash(a) == split_ids_hash(b)) == equal


def test_empty_rag_prompt():
    assert build_prompt('RAG_P1', QUESTION, '', allow_empty_context=True) == (
        'Answer the question from the context. Context:  Question: ' + QUESTION
    )


def test_unauthorized_empty_context():
    with pytest.raises(ValueError):
        build_prompt('RAG_P1', QUESTION, '')


def test_closed_book_distinct():
    assert build_prompt('CB_P5', QUESTION) != build_prompt(
        'RAG_P1', QUESTION, '', allow_empty_context=True)


class MockTokenizer:
    def __call__(self, text, **kwargs):
        return {'input_ids': list(range(len(text.split()) + 1))}


@pytest.mark.parametrize('passages', [[], [{'passage_id': 'synthetic-001',
    'text': 'The capital of Fictionland is Nova.', 'score': 1.0}]])
def test_context_preparation(passages):
    prepared = prepare_model_input(question=QUESTION, passages=passages,
        prompt_id='RAG_P1', budget_words=200, tokenizer=MockTokenizer(),
        allow_empty_context=True)
    assert prepared.configured_budget_words == 200
    assert prepared.passage_ids == [p['passage_id'] for p in passages]
    assert not prepared.context_truncated
    if passages:
        assert prepared.actual_context_words > 0
        assert 'Nova' in prepared.prompt
    else:
        assert prepared.actual_context_words == 0
        assert prepared.prompt == build_prompt('RAG_P1', QUESTION, '', allow_empty_context=True)


@pytest.mark.parametrize('retriever,count,accepted', [
    ('BM25-50', 0, True), ('BM25-50', 1, True), ('BM25-50', 5, True),
    ('BM25-50', 9, True), ('BM25-50', 10, True), ('BM25-50', 11, False),
    ('Dense-50', 0, False), ('Dense-50', 9, False), ('Dense-50', 10, True),
    ('RET05', 0, False), ('RET05', 9, False), ('RET05', 10, True),
])
def test_retrieval_cache_lengths(tmp_path, retriever, count, accepted):
    questions = [SimpleNamespace(qid='synthetic-q1')]
    mapping = {'synthetic-q1': [{'passage_id': f'p{i}',
        'text': f'Synthetic passage {i}', 'score': 1.0} for i in range(count)]}
    cache = tmp_path / 'cache.json'
    cache.write_text(json.dumps(mapping), encoding='utf-8')
    system = {'retrieval_configuration': retriever,
        'passages_files': {'test': str(cache)},
        'passages_sha256': {'test': canonical_hash(mapping)}}
    if accepted:
        assert load_passages(system, 'test', questions) == mapping
    else:
        with pytest.raises(ValueError):
            load_passages(system, 'test', questions)


@pytest.mark.parametrize('prediction,abstention', [('Nova', 0), ('Unknown', 1)])
def test_empty_retrieval_evidence(prediction, abstention):
    metadata = {'prediction': prediction, 'generation_mode': 'Contextual',
        'passage_ids': [], 'context_words': 200, 'original_context_words': 0,
        'word_budget_context_words': 0, 'actual_context_words': 0,
        'word_truncated': False, 'token_truncated': False,
        'context_truncated': False, 'input_tokens': 25}
    result = assess_final_evidence(SimpleNamespace(qid='synthetic-q1'),
        [], {}, metadata, prediction, 0)
    assert result['retrieval_coverage'] == 0
    assert result['word_coverage'] == 0
    assert result['evidence_available'] == 0
    assert result['evidence_loss_category'] == 'retrieval_miss'
    assert result['appropriate_abstention_proxy'] == abstention
    assert result['unsupported_answer_proxy'] == 1 - abstention
