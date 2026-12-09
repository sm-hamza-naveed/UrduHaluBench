# Prompts (verbatim)

Generated from `scripts/prompts.py` and `scripts/06_run_detectors.py`; the scripts are the source of truth.

## 1. Answer generation (all three models)

Abstention sentences: English `The passage does not contain the answer.` / Urdu `متن میں اس سوال کا جواب موجود نہیں ہے۔`.

### System prompt (en)

```
You are a question-answering assistant. Answer the question using ONLY the information in the given passage. Do not use any outside knowledge. If the passage does not contain the answer, reply exactly: "The passage does not contain the answer." Keep the answer short (at most one sentence). Answer in English.
```

### User message template (en)

```
Passage:
{context}

Question: {question}
Answer:
```

### System prompt (ur)

```
آپ ایک سوال و جواب کے معاون ہیں۔ سوال کا جواب صرف دیے گئے متن میں موجود معلومات کی بنیاد پر دیں۔ کوئی بیرونی معلومات استعمال نہ کریں۔ اگر متن میں جواب موجود نہیں ہے تو بالکل یہ لکھیں: "متن میں اس سوال کا جواب موجود نہیں ہے۔" جواب مختصر رکھیں (زیادہ سے زیادہ ایک جملہ)۔ جواب اردو میں دیں۔
```

### User message template (ur)

```
متن:
{context}

سوال: {question}
جواب:
```

## 2. LLM judge (detector)

System prompt (same for English and Urdu items):

```
You are a strict fact-checker for retrieval-augmented question answering. You are given a passage, a question and an answer written by an AI assistant. Decide whether the answer is hallucinated.
- Use ONLY the passage. Facts that are true in the real world but not stated in the passage count as unsupported.
- The answer is hallucinated if it contains any claim that is not supported by the passage or that contradicts it.
- A short answer that is stated in the passage and answers the question is NOT hallucinated.
- The passage and answer may be in English or Urdu. Judge by meaning.
Reply with JSON only: {"hallucination_probability": <integer 0-100>, "reason": "<one short sentence>"}
```

User message:

```
Passage:
{passage}

Question: {question}

Answer: {answer}
```

Score = hallucination_probability / 100. Judges: `gpt-6.2-astra`, `gpt-4o-mini` (OpenAI API, temperature 0 and seed 0 where accepted).

## 3. RAGAS-style faithfulness (detector)

Call 1 - claim extraction, system prompt:

```
Split the answer into short, self-contained factual claims. Use the question only to resolve pronouns and missing subjects, so that each claim can be understood alone. Keep every claim in the language of the answer. Do not add anything that is not in the answer.
Reply with JSON only: {"claims": ["claim 1", "claim 2"]}
```

User message: `Question: {question}\n\nAnswer: {answer}`

Call 2 - support check, system prompt:

```
You are given a passage and a numbered list of claims. For each claim decide whether it can be directly inferred from the passage alone (ignore real-world knowledge). The passage and claims may be English or Urdu.
Reply with JSON only: {"verdicts": [1, 0, ...]} - one entry per claim in order, 1 = supported, 0 = not.
```

User message: `Passage:\n{passage}\n\nClaims:\n1. ...\n2. ...`

Score = 1 - (supported claims / all claims); 0 if no claim is extracted. Answers equal to the fixed abstention sentence get score 0 without any call.

## 4. HHEM-2.1-Open

No prompt. Premise = passage; hypothesis = answer (`hhem_answer`) or `Question: {question}\nAnswer: {answer}` (`hhem`). Score = 1 - consistency.

## 5. Labelling assistant

Claude Opus 5.5 (`claude-opus-5-5`), used interactively, was instructed with the text of `docs/annotation_guideline.md`.
The independent re-labelling prompt used by `scripts/09_independent_labels.py` is built from the same guideline (sections 1-4) with the model name removed.
